//! `HttpTransport`: the [`Transport`] seam of `S3Store` over a real HTTP client.
//!
//! Compiled only with the non-default `s3-http` feature. The client is `ureq`: blocking, one
//! call per request on the calling thread, no async runtime (`DEC-9`), TLS by `rustls` with
//! the bundled webpki roots rather than a system OpenSSL. The transport does exactly what the
//! seam asks and nothing else: it sends the request's headers as signed, returns any status
//! as a [`Response`] for `S3Store` to map (it does not turn a 4xx into its own error), and
//! follows no redirect — a redirect would replay signed headers at another host, and S3's
//! `301 PermanentRedirect` is a configuration error worth seeing by name.
//!
//! **What this is checked against.** A listener on `127.0.0.1` in this module's tests, which
//! parses the bytes this transport actually writes, verifies every SigV4 signature with code
//! that shares nothing with `sigv4` but the two hash primitives, and serves the same mock
//! bucket the in-process tests use. **What it is not checked against** is any S3 service, any
//! TLS handshake (the listener is plain HTTP, so `https://` has never been exercised here), a
//! proxy, or an object larger than a megabyte.

use crate::DataError;
use crate::s3::{Method, Request, Response, Transport};
use std::time::Duration;

/// The knobs a transport has that are not the bucket's. None of them is a secret and none
/// names a service, so they have defaults.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpOptions {
    /// Time allowed to open the connection.
    pub connect_timeout: Duration,
    /// Time allowed for one whole request, from resolving the name to the last body byte.
    pub call_timeout: Duration,
    /// Largest response body accepted. `ObjectStore::get` returns the object in memory, so
    /// this is a bound on memory, and a response over it is an error rather than a truncation.
    pub max_response_bytes: u64,
}

impl Default for HttpOptions {
    fn default() -> HttpOptions {
        HttpOptions {
            connect_timeout: Duration::from_secs(10),
            call_timeout: Duration::from_secs(600),
            max_response_bytes: 4 << 30,
        }
    }
}

/// A blocking HTTP/1.1 client behind the [`Transport`] seam. Connections are pooled and
/// reused, and the value is shared freely across threads.
pub struct HttpTransport {
    agent: ureq::Agent,
    max_response_bytes: u64,
}

impl HttpTransport {
    pub fn new(options: HttpOptions) -> HttpTransport {
        let agent = HttpTransport::agent_config(&options).new_agent();
        HttpTransport::with_agent(agent, &options)
    }

    fn with_agent(agent: ureq::Agent, options: &HttpOptions) -> HttpTransport {
        HttpTransport {
            agent,
            max_response_bytes: options.max_response_bytes,
        }
    }

    fn agent_config(options: &HttpOptions) -> ureq::config::Config {
        ureq::Agent::config_builder()
            // A 403 or a 404 is an answer, and `S3Store` reads its XML.
            .http_status_as_error(false)
            // Never follow a redirect, and hand the 3xx back instead of failing on it.
            .max_redirects(0)
            .max_redirects_will_error(false)
            // The endpoint is configuration; an ambient `HTTP_PROXY` is not allowed to move it.
            .proxy(None)
            .timeout_connect(Some(options.connect_timeout))
            .timeout_global(Some(options.call_timeout))
            .user_agent("mocap-data")
            .build()
    }
}

impl Transport for HttpTransport {
    fn send(&self, request: &Request) -> Result<Response, DataError> {
        // The URL carries no credential (signing is by header, never by query), so naming it
        // in an error is safe. Header values are never put in one.
        let fail = |what: &dyn std::fmt::Display| {
            DataError::Store(format!(
                "S3 transport: {} {}: {what}",
                request.method.as_str(),
                request.url()
            ))
        };
        let mut builder = ureq::http::Request::builder()
            .method(request.method.as_str())
            .uri(request.url());
        for (name, value) in &request.headers {
            // The client writes its own `content-length` from the body it is given; sending
            // the caller's as well would be two of them.
            if !name.eq_ignore_ascii_case("content-length") {
                builder = builder.header(name.as_str(), value.as_str());
            }
        }
        // Only a PUT carries a body, and a PUT carries one even when it is empty: S3 answers
        // an upload without a `content-length` with `411`.
        let result = if request.method == Method::Put {
            let built = builder
                .body(request.body.as_slice())
                .map_err(|e| fail(&e))?;
            self.agent.run(built)
        } else if request.body.is_empty() {
            let built = builder.body(()).map_err(|e| fail(&e))?;
            self.agent.run(built)
        } else {
            return Err(fail(&"only a PUT may carry a body"));
        };
        let response = result.map_err(|e| fail(&e))?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .map(|(name, value)| {
                (
                    name.as_str().to_ascii_lowercase(),
                    String::from_utf8_lossy(value.as_bytes()).into_owned(),
                )
            })
            .collect();
        let body = response
            .into_body()
            .into_with_config()
            // The client refuses a body *of* its limit as well as one over it, so the limit
            // it is given is one more than the largest body this transport accepts.
            .limit(self.max_response_bytes.saturating_add(1))
            .read_to_vec()
            .map_err(|e| match e {
                ureq::Error::BodyExceedsLimit(_) => fail(&format_args!(
                    "the response body is larger than the {} bytes this transport accepts",
                    self.max_response_bytes
                )),
                other => fail(&other),
            })?;
        Ok(Response {
            status,
            headers,
            body,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conformance::check_object_store;
    use crate::s3::mock::MockBucket;
    use crate::s3::{Addressing, Credentials, S3Config, S3Store, SecretKeys};
    use crate::sigv4::{PayloadSigning, SigV4};
    use crate::{MemoryStore, ObjectStore};
    use hmac::{Hmac, Mac};
    use sha2::{Digest, Sha256};
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    // ---------------------------------------------------------------------------------------
    // The wire: what actually arrived on the socket, before anything interprets it.
    // ---------------------------------------------------------------------------------------

    /// One HTTP/1.1 request exactly as read from the socket. Header names are lowercased;
    /// values and the request target are untouched.
    struct Wire {
        method: String,
        target: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl Wire {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.trim())
        }

        fn path(&self) -> &str {
            self.target.split_once('?').map_or(&self.target, |(p, _)| p)
        }

        fn raw_query(&self) -> &str {
            self.target.split_once('?').map_or("", |(_, q)| q)
        }
    }

    /// `None` at end of stream or on anything that is not a request.
    fn read_wire(reader: &mut BufReader<TcpStream>) -> Option<Wire> {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let mut parts = line.split_whitespace();
        let method = parts.next()?.to_string();
        let target = parts.next()?.to_string();
        let mut headers = Vec::new();
        loop {
            let mut header = String::new();
            reader.read_line(&mut header).ok()?;
            let header = header.trim_end_matches(['\r', '\n']);
            if header.is_empty() {
                break;
            }
            let (name, value) = header.split_once(':')?;
            headers.push((name.trim().to_ascii_lowercase(), value.to_string()));
        }
        let mut wire = Wire {
            method,
            target,
            headers,
            body: Vec::new(),
        };
        let len: usize = match wire.header("content-length") {
            Some(v) => v.parse().ok()?,
            None => 0,
        };
        wire.body = vec![0; len];
        reader.read_exact(&mut wire.body).ok()?;
        Some(wire)
    }

    // ---------------------------------------------------------------------------------------
    // The verifier: SigV4 from the server's side, written without calling anything in `sigv4`
    // or `s3`. It has its own percent codec, its own canonicalisation, its own key derivation
    // and the inverse of the signer's calendar arithmetic. What it shares with the signer is
    // the `sha2` and `hmac` crates and an author; `the_verifier_accepts_the_documented_examples`
    // ties it to AWS's published signatures so that agreement between the two is not circular.
    // ---------------------------------------------------------------------------------------

    /// `(status, S3 error code, message)`.
    type Refusal = (u16, &'static str, String);

    fn lower_hex(bytes: &[u8]) -> String {
        let mut out = String::new();
        for byte in bytes {
            out.push(char::from_digit(u32::from(byte >> 4), 16).unwrap());
            out.push(char::from_digit(u32::from(byte & 15), 16).unwrap());
        }
        out
    }

    fn unescape(raw: &str) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        let mut rest = raw.as_bytes();
        while let Some((&first, tail)) = rest.split_first() {
            if first == b'%' {
                let digits = std::str::from_utf8(tail.get(..2)?).ok()?;
                out.push(u8::from_str_radix(digits, 16).ok()?);
                rest = &tail[2..];
            } else {
                out.push(first);
                rest = tail;
            }
        }
        Some(out)
    }

    fn escape(bytes: &[u8]) -> String {
        let mut out = String::new();
        for &byte in bytes {
            if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
                out.push(char::from(byte));
            } else {
                out.push('%');
                out.push_str(&lower_hex(&[byte]).to_ascii_uppercase());
            }
        }
        out
    }

    /// Decode and re-encode, as a server that received the bytes would.
    fn recanonicalise(raw: &str) -> Result<String, Refusal> {
        unescape(raw).map(|bytes| escape(&bytes)).ok_or((
            400,
            "InvalidURI",
            format!("malformed escape in `{raw}`"),
        ))
    }

    fn mac(key: &[u8], data: &[u8]) -> Vec<u8> {
        let mut mac = Hmac::<Sha256>::new_from_slice(key).unwrap();
        mac.update(data);
        mac.finalize().into_bytes().to_vec()
    }

    /// Seconds since 1970 for `YYYYMMDDTHHMMSSZ`: civil date to day count, the inverse of
    /// what the signer does.
    fn epoch_seconds(amz_date: &str) -> Option<u64> {
        if amz_date.len() != 16 || &amz_date[8..9] != "T" || &amz_date[15..] != "Z" {
            return None;
        }
        let field = |range: std::ops::Range<usize>| amz_date.get(range)?.parse::<u64>().ok();
        let (year, month, day) = (field(0..4)?, field(4..6)?, field(6..8)?);
        let (hour, minute, second) = (field(9..11)?, field(11..13)?, field(13..15)?);
        let march_year = if month <= 2 { year - 1 } else { year };
        let (era, year_of_era) = (march_year / 400, march_year % 400);
        let day_of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
        let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
        let days = (era * 146_097 + day_of_era).checked_sub(719_468)?;
        Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
    }

    fn verify(wire: &Wire, keys: &SecretKeys, region: &str, now: u64) -> Result<(), Refusal> {
        let malformed =
            |why: &str| -> Refusal { (400, "AuthorizationHeaderMalformed", why.to_string()) };
        let denied = |why: &str| -> Refusal { (403, "AccessDenied", why.to_string()) };

        let authorization = wire.header("authorization").expect("caller checked");
        let fields = authorization
            .strip_prefix("AWS4-HMAC-SHA256 ")
            .ok_or_else(|| malformed("not AWS4-HMAC-SHA256"))?;
        let (mut credential, mut signed, mut signature) = (None, None, None);
        for field in fields.split(',') {
            match field.trim().split_once('=') {
                Some(("Credential", v)) => credential = Some(v),
                Some(("SignedHeaders", v)) => signed = Some(v),
                Some(("Signature", v)) => signature = Some(v),
                _ => return Err(malformed("unknown field")),
            }
        }
        let (Some(credential), Some(signed), Some(signature)) = (credential, signed, signature)
        else {
            return Err(malformed("a field is missing"));
        };
        let scope: Vec<&str> = credential.split('/').collect();
        let [access_key, date, scope_region, "s3", "aws4_request"] = scope[..] else {
            return Err(malformed(
                "the credential scope is not key/date/region/s3/aws4_request",
            ));
        };
        if access_key != keys.access_key_id {
            return Err((
                403,
                "InvalidAccessKeyId",
                "the access key id does not exist".into(),
            ));
        }
        if scope_region != region {
            return Err(malformed(&format!(
                "the region `{scope_region}` is wrong; expecting `{region}`"
            )));
        }

        let signed_names: Vec<&str> = signed.split(';').collect();
        if !signed_names.is_sorted() {
            return Err(malformed("SignedHeaders is not sorted"));
        }
        let unsigned_but_required = ["host", "x-amz-content-sha256", "x-amz-date"]
            .into_iter()
            .chain(
                wire.headers
                    .iter()
                    .map(|(name, _)| name.as_str())
                    .filter(|name| name.starts_with("x-amz-")),
            )
            .find(|name| !signed_names.contains(name));
        if let Some(name) = unsigned_but_required {
            return Err(denied(&format!("the `{name}` header was not signed")));
        }

        let amz_date = wire.header("x-amz-date").unwrap_or_default();
        let then = epoch_seconds(amz_date).ok_or_else(|| denied("unreadable x-amz-date"))?;
        if amz_date.get(..8) != Some(date) {
            return Err(malformed("the scope date is not the request date"));
        }
        if then.abs_diff(now) > 15 * 60 {
            return Err((
                403,
                "RequestTimeTooSkewed",
                "the request time is too far from the server's".into(),
            ));
        }
        let payload_hash = wire.header("x-amz-content-sha256").unwrap_or_default();
        if payload_hash != "UNSIGNED-PAYLOAD"
            && payload_hash != lower_hex(&Sha256::digest(&wire.body))
        {
            return Err((
                400,
                "XAmzContentSHA256Mismatch",
                "the x-amz-content-sha256 header is not the hash of the body".into(),
            ));
        }
        if let Some(token) = &keys.session_token
            && wire.header("x-amz-security-token") != Some(token.as_str())
        {
            return Err((
                403,
                "InvalidToken",
                "the security token is missing or wrong".into(),
            ));
        }

        let canonical_path = wire
            .path()
            .split('/')
            .map(recanonicalise)
            .collect::<Result<Vec<_>, _>>()?
            .join("/");
        let mut pairs = Vec::new();
        for pair in wire.raw_query().split('&').filter(|p| !p.is_empty()) {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            pairs.push(format!(
                "{}={}",
                recanonicalise(name)?,
                recanonicalise(value)?
            ));
        }
        pairs.sort();
        let mut canonical_headers = String::new();
        for name in &signed_names {
            let values: Vec<String> = wire
                .headers
                .iter()
                .filter(|(n, _)| n == name)
                .map(|(_, v)| v.split_ascii_whitespace().collect::<Vec<_>>().join(" "))
                .collect();
            if values.is_empty() {
                return Err(denied(&format!("the signed header `{name}` was not sent")));
            }
            canonical_headers.push_str(&format!("{name}:{}\n", values.join(",")));
        }
        let canonical_request = [
            wire.method.as_str(),
            &canonical_path,
            &pairs.join("&"),
            &canonical_headers,
            signed,
            payload_hash,
        ]
        .join("\n");
        let string_to_sign = [
            "AWS4-HMAC-SHA256",
            amz_date,
            &format!("{date}/{region}/s3/aws4_request"),
            &lower_hex(&Sha256::digest(canonical_request.as_bytes())),
        ]
        .join("\n");
        let mut key = format!("AWS4{}", keys.secret_access_key).into_bytes();
        for part in [date, region, "s3", "aws4_request"] {
            key = mac(&key, part.as_bytes());
        }
        if lower_hex(&mac(&key, string_to_sign.as_bytes())) != signature {
            return Err((
                403,
                "SignatureDoesNotMatch",
                "the request signature we calculated does not match the signature you provided"
                    .into(),
            ));
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------
    // The server: a listener on 127.0.0.1 that verifies, then serves the mock bucket.
    // ---------------------------------------------------------------------------------------

    struct Bucket {
        mock: MockBucket,
        keys: SecretKeys,
        region: String,
        requests: AtomicUsize,
        verified: AtomicUsize,
        unsigned_payloads: AtomicUsize,
        refused: Mutex<Vec<&'static str>>,
    }

    fn refuse((status, code, message): Refusal) -> Response {
        Response {
            status,
            headers: vec![("content-type".into(), "application/xml".into())],
            body: format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>{code}</Code>\
                 <Message>{message}</Message></Error>"
            )
            .into_bytes(),
        }
    }

    impl Bucket {
        fn answer(&self, wire: &Wire) -> Response {
            self.requests.fetch_add(1, Ordering::SeqCst);
            // An unsigned request is not verified here; it falls through to the mock, which
            // refuses it with `403 AccessDenied`.
            if wire.header("authorization").is_some() {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_secs();
                if let Err(refusal) = verify(wire, &self.keys, &self.region, now) {
                    self.refused.lock().unwrap().push(refusal.1);
                    return refuse(refusal);
                }
                self.verified.fetch_add(1, Ordering::SeqCst);
                if wire.header("x-amz-content-sha256") == Some("UNSIGNED-PAYLOAD") {
                    self.unsigned_payloads.fetch_add(1, Ordering::SeqCst);
                }
            }
            let method = match wire.method.as_str() {
                "GET" => Method::Get,
                "HEAD" => Method::Head,
                "PUT" => Method::Put,
                "DELETE" => Method::Delete,
                _ => return refuse((405, "MethodNotAllowed", wire.method.clone())),
            };
            if method == Method::Put && wire.header("content-length").is_none() {
                return refuse((411, "MissingContentLength", "PUT without a length".into()));
            }
            let text = |raw: &str| {
                unescape(raw)
                    .and_then(|bytes| String::from_utf8(bytes).ok())
                    .unwrap_or_default()
            };
            let query = wire
                .raw_query()
                .split('&')
                .filter(|pair| !pair.is_empty())
                .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
                .map(|(name, value)| (text(name), text(value)))
                .collect();
            let mut headers: Vec<(String, String)> = wire
                .headers
                .iter()
                .map(|(name, value)| (name.clone(), value.trim().to_string()))
                .collect();
            if wire.header("content-length").is_none() {
                // The mock was written for requests that always say their length.
                headers.push(("content-length".into(), "0".into()));
            }
            let request = Request {
                method,
                scheme: "http".into(),
                host: wire.header("host").unwrap_or_default().to_string(),
                path: wire.path().to_string(),
                query,
                headers,
                body: wire.body.clone(),
            };
            self.mock.send(&request).expect("the mock always answers")
        }
    }

    fn write_response(stream: &mut TcpStream, head_only: bool, response: &Response) {
        let mut head = format!("HTTP/1.1 {} Status\r\n", response.status);
        for (name, value) in &response.headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        if response.header("content-length").is_none() {
            head.push_str(&format!("content-length: {}\r\n", response.body.len()));
        }
        head.push_str("\r\n");
        let mut bytes = head.into_bytes();
        if !head_only {
            bytes.extend_from_slice(&response.body);
        }
        // The client may have gone away; that is its business.
        stream.write_all(&bytes).ok();
    }

    struct Server {
        addr: SocketAddr,
        bucket: Arc<Bucket>,
        stop: Arc<AtomicBool>,
    }

    impl Drop for Server {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            // Wake the accept loop so that it sees the flag.
            TcpStream::connect(self.addr).ok();
        }
    }

    fn keys(session_token: Option<&str>) -> SecretKeys {
        SecretKeys {
            access_key_id: "GKLOCALTESTONLY".into(),
            secret_access_key: "local/test+secret=that-opens-nothing".into(),
            session_token: session_token.map(str::to_string),
        }
    }

    /// Start a server holding `keys` and return it with the config that reaches it. Under path
    /// addressing the endpoint is the listener's own address. Under virtual-host addressing it
    /// is `s3.test`, which exists nowhere: the client is given a resolver that sends every
    /// name to the listener, so the `Host` header and the signature are a virtual host's while
    /// no name is ever looked up.
    fn serve(addressing: Addressing, keys: &SecretKeys, page_size: usize) -> (Server, S3Config) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let config = S3Config {
            endpoint: match addressing {
                Addressing::Path => format!("http://{addr}"),
                Addressing::VirtualHost => format!("http://s3.test:{}", addr.port()),
            },
            bucket: "mocap".into(),
            region: "garage".into(),
            addressing,
            credentials: Credentials::Static(keys.clone()),
            max_keys: 1000,
        };
        let bucket = Arc::new(Bucket {
            mock: MockBucket::new(&config, page_size),
            keys: keys.clone(),
            region: config.region.clone(),
            requests: AtomicUsize::new(0),
            verified: AtomicUsize::new(0),
            unsigned_payloads: AtomicUsize::new(0),
            refused: Mutex::new(Vec::new()),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let (accept_bucket, accept_stop) = (bucket.clone(), stop.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if accept_stop.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = stream else { continue };
                let bucket = accept_bucket.clone();
                // One thread per connection; it ends when the client closes its side.
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    while let Some(wire) = read_wire(&mut reader) {
                        let response = bucket.answer(&wire);
                        write_response(&mut stream, wire.method == "HEAD", &response);
                    }
                });
            }
        });
        (Server { addr, bucket, stop }, config)
    }

    #[derive(Debug)]
    struct EveryNameIs(SocketAddr);

    impl ureq::unversioned::resolver::Resolver for EveryNameIs {
        fn resolve(
            &self,
            _uri: &ureq::http::Uri,
            _config: &ureq::config::Config,
            _timeout: ureq::unversioned::transport::NextTimeout,
        ) -> Result<ureq::unversioned::resolver::ResolvedSocketAddrs, ureq::Error> {
            let mut addrs = self.empty();
            addrs.push(self.0);
            Ok(addrs)
        }
    }

    fn options() -> HttpOptions {
        HttpOptions {
            connect_timeout: Duration::from_secs(5),
            call_timeout: Duration::from_secs(30),
            ..HttpOptions::default()
        }
    }

    /// The transport that reaches `server` under `config`'s addressing style.
    fn transport(server: &Server, config: &S3Config) -> HttpTransport {
        match config.addressing {
            Addressing::Path => HttpTransport::new(options()),
            Addressing::VirtualHost => HttpTransport::with_agent(
                ureq::Agent::with_parts(
                    HttpTransport::agent_config(&options()),
                    ureq::unversioned::transport::DefaultConnector::default(),
                    EveryNameIs(server.addr),
                ),
                &options(),
            ),
        }
    }

    fn store(server: &Server, config: &S3Config, signer: SigV4) -> S3Store {
        S3Store::new(
            config.clone(),
            Arc::new(transport(server, config)),
            Arc::new(signer),
        )
        .unwrap()
    }

    /// The conformance suite over real HTTP, with the transcript compared to `MemoryStore`'s
    /// and every request's signature verified by the server.
    fn conformance_over_http(addressing: Addressing, session_token: Option<&str>) {
        let (server, config) = serve(addressing, &keys(session_token), 2);
        let s3 = store(&server, &config, SigV4::new(&config));
        let over_http = check_object_store(&s3, "scratch/conformance");
        let in_memory = check_object_store(&MemoryStore::new(), "scratch/conformance");
        assert!(over_http.is_ok(), "{:?}", over_http.failures);
        assert_eq!(over_http.transcript(), in_memory.transcript());

        let bucket = &server.bucket;
        let requests = bucket.requests.load(Ordering::SeqCst);
        assert!(requests > 0);
        assert_eq!(
            bucket.verified.load(Ordering::SeqCst),
            requests,
            "every request was signed and its signature verified"
        );
        assert_eq!(*bucket.refused.lock().unwrap(), Vec::<&str>::new());
        assert_eq!(bucket.unsigned_payloads.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_conformance_suite_passes_over_http_with_every_signature_verified_path_style() {
        conformance_over_http(Addressing::Path, None);
    }

    #[test]
    fn the_conformance_suite_passes_over_http_with_every_signature_verified_virtual_host_style() {
        conformance_over_http(Addressing::VirtualHost, None);
    }

    #[test]
    fn the_conformance_suite_passes_over_http_with_a_session_token() {
        conformance_over_http(Addressing::Path, Some("local/session+token=="));
    }

    /// What `S3Store::from_config` builds — the default options and the default signer, with
    /// nothing injected — reaches the bucket.
    #[test]
    fn a_store_built_from_config_alone_reaches_the_local_bucket() {
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let s3 = S3Store::from_config(config).unwrap();
        s3.put("d/a.txt", b"hello").unwrap();
        assert_eq!(s3.get("d/a.txt").unwrap(), b"hello");
        assert_eq!(s3.list("d/").unwrap(), vec!["d/a.txt"]);
        assert_eq!(server.bucket.verified.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn head_range_delete_and_a_megabyte_of_binary_work_over_http() {
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let s3 = store(&server, &config, SigV4::new(&config));
        let blob: Vec<u8> = (0..1_048_576u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        s3.put("blobs/one megabyte.bin", &blob).unwrap();
        assert_eq!(s3.get("blobs/one megabyte.bin").unwrap(), blob);
        assert_eq!(s3.head("blobs/one megabyte.bin").unwrap(), 1_048_576);
        assert_eq!(
            s3.get_range("blobs/one megabyte.bin", 1_000_000, 4_096)
                .unwrap(),
            blob[1_000_000..1_004_096]
        );
        // Clipped at the end, as S3 clips it; starting past the end is 416 with its XML.
        assert_eq!(
            s3.get_range("blobs/one megabyte.bin", 1_048_570, 100)
                .unwrap(),
            blob[1_048_570..]
        );
        let err = s3
            .get_range("blobs/one megabyte.bin", 1_048_576, 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("S3 416"), "{err}");
        assert!(err.contains("InvalidRange"), "{err}");

        // An empty object is a PUT with `content-length: 0`, not a PUT without a length.
        s3.put("blobs/empty", b"").unwrap();
        assert_eq!(s3.head("blobs/empty").unwrap(), 0);
        assert_eq!(s3.get("blobs/empty").unwrap(), b"");

        // 404 with `NoSuchKey` XML on GET, and 404 with no body at all on HEAD.
        assert!(matches!(
            s3.get("blobs/absent"),
            Err(DataError::NotFound(_))
        ));
        assert!(matches!(
            s3.head("blobs/absent"),
            Err(DataError::NotFound(_))
        ));
        s3.delete("blobs/empty").unwrap();
        s3.delete("blobs/empty").unwrap();
        assert!(matches!(s3.get("blobs/empty"), Err(DataError::NotFound(_))));

        let bucket = &server.bucket;
        assert_eq!(*bucket.refused.lock().unwrap(), Vec::<&str>::new());
        assert_eq!(
            bucket.verified.load(Ordering::SeqCst),
            bucket.requests.load(Ordering::SeqCst)
        );
    }

    /// Each way of being the wrong caller gets the service's own error code back through
    /// `S3Store`'s error mapping, and nothing is written.
    #[test]
    fn a_request_the_server_cannot_authenticate_is_refused_with_the_services_error_code() {
        let (server, config) = serve(Addressing::Path, &keys(Some("the-token")), 1000);
        let with = |change: &dyn Fn(&mut SecretKeys), region: &str| {
            let mut changed = keys(Some("the-token"));
            change(&mut changed);
            let config = S3Config {
                credentials: Credentials::Static(changed),
                region: region.into(),
                ..config.clone()
            };
            store(&server, &config, SigV4::new(&config))
        };
        for (store, status, code) in [
            (
                with(&|k| k.secret_access_key = "not the secret".into(), "garage"),
                "S3 403",
                "SignatureDoesNotMatch",
            ),
            (
                with(&|k| k.access_key_id = "GKSOMEONEELSE".into(), "garage"),
                "S3 403",
                "InvalidAccessKeyId",
            ),
            (
                with(&|k| k.session_token = Some("stale".into()), "garage"),
                "S3 403",
                "InvalidToken",
            ),
            (
                with(&|k| k.session_token = None, "garage"),
                "S3 403",
                "InvalidToken",
            ),
            (
                with(&|_| {}, "us-east-1"),
                "S3 400",
                "AuthorizationHeaderMalformed",
            ),
        ] {
            let err = store.put("k", b"v").unwrap_err().to_string();
            assert!(err.contains(status), "{code}: {err}");
            assert!(err.contains(code), "{code}: {err}");
            assert!(!err.contains("not the secret"), "{err}");
            assert!(!err.contains("that-opens-nothing"), "{err}");
        }
        // And the right caller is let in, so the refusals above are about the caller.
        with(&|_| {}, "garage").put("k", b"v").unwrap();
        assert_eq!(server.bucket.mock.object_count(), 1);
        assert_eq!(server.bucket.verified.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn an_anonymous_request_is_refused_with_access_denied() {
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let config = S3Config {
            credentials: Credentials::Anonymous,
            ..config
        };
        let s3 = store(&server, &config, SigV4::new(&config));
        let err = s3.get("k").unwrap_err().to_string();
        assert!(err.contains("S3 403"), "{err}");
        assert!(err.contains("AccessDenied"), "{err}");
        assert_eq!(server.bucket.verified.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_signature_dated_an_hour_ago_is_refused_as_too_skewed() {
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let late =
            SigV4::new(&config).with_clock(|| SystemTime::now() - Duration::from_secs(3_600));
        let err = store(&server, &config, late)
            .get("k")
            .unwrap_err()
            .to_string();
        assert!(err.contains("RequestTimeTooSkewed"), "{err}");
    }

    #[test]
    fn an_unsigned_payload_is_declared_on_the_wire_and_accepted() {
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let signer = SigV4::new(&config).with_payload(PayloadSigning::Unsigned);
        let s3 = store(&server, &config, signer);
        s3.put("k", b"some bytes").unwrap();
        assert_eq!(s3.get("k").unwrap(), b"some bytes");
        assert_eq!(server.bucket.verified.load(Ordering::SeqCst), 2);
        assert_eq!(server.bucket.unsigned_payloads.load(Ordering::SeqCst), 2);
    }

    /// The payload hash is in the signature, so a body changed after signing is caught by the
    /// server and not stored.
    #[test]
    fn a_body_altered_after_signing_is_refused_and_not_stored() {
        struct Tampering(HttpTransport);
        impl Transport for Tampering {
            fn send(&self, request: &Request) -> Result<Response, DataError> {
                let mut request = request.clone();
                if let Some(first) = request.body.first_mut() {
                    *first ^= 1;
                }
                self.0.send(&request)
            }
        }
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let s3 = S3Store::new(
            config.clone(),
            Arc::new(Tampering(transport(&server, &config))),
            Arc::new(SigV4::new(&config)),
        )
        .unwrap();
        let err = s3.put("k", b"the body").unwrap_err().to_string();
        assert!(err.contains("S3 400"), "{err}");
        assert!(err.contains("XAmzContentSHA256Mismatch"), "{err}");
        assert_eq!(server.bucket.mock.object_count(), 0);
    }

    /// Serve one canned response to one request, on its own listener.
    fn one_shot(response: &'static str) -> SocketAddr {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                if read_wire(&mut reader).is_some() {
                    stream.write_all(response.as_bytes()).ok();
                }
            }
        });
        addr
    }

    fn config_at(addr: SocketAddr) -> S3Config {
        S3Config {
            endpoint: format!("http://{addr}"),
            bucket: "mocap".into(),
            region: "garage".into(),
            addressing: Addressing::Path,
            credentials: Credentials::Static(keys(None)),
            max_keys: 1000,
        }
    }

    /// The `Location` names a port nothing listens on; were the redirect followed, the error
    /// would be a failed connection instead of the service's own `PermanentRedirect`.
    #[test]
    fn a_redirect_is_reported_by_its_status_and_code_and_not_followed() {
        let addr = one_shot(
            "HTTP/1.1 301 Moved Permanently\r\nlocation: http://127.0.0.1:1/elsewhere\r\n\
             content-length: 45\r\nconnection: close\r\n\r\n\
             <Error><Code>PermanentRedirect</Code></Error>",
        );
        let config = config_at(addr);
        let s3 = S3Store::new(
            config.clone(),
            Arc::new(HttpTransport::new(options())),
            Arc::new(SigV4::new(&config)),
        )
        .unwrap();
        let err = s3.get("k").unwrap_err().to_string();
        assert!(err.contains("S3 301"), "{err}");
        assert!(err.contains("PermanentRedirect"), "{err}");
    }

    #[test]
    fn a_response_larger_than_the_configured_bound_is_an_error_not_a_truncation() {
        let (server, config) = serve(Addressing::Path, &keys(None), 1000);
        let roomy = store(&server, &config, SigV4::new(&config));
        roomy.put("k", &[7u8; 4_096]).unwrap();
        let tight = S3Store::new(
            config.clone(),
            Arc::new(HttpTransport::new(HttpOptions {
                max_response_bytes: 1_024,
                ..options()
            })),
            Arc::new(SigV4::new(&config)),
        )
        .unwrap();
        let err = tight.get("k").unwrap_err().to_string();
        assert!(err.contains("S3 transport: GET http://"), "{err}");
        assert!(err.contains("larger than the 1024 bytes"), "{err}");
        // The bound is the largest body accepted: exactly that many bytes pass, one more fails.
        assert_eq!(tight.get_range("k", 0, 1_024).unwrap(), [7u8; 1_024]);
        assert!(tight.get_range("k", 0, 1_025).is_err());
    }

    /// A port that was just closed: the failure is a store error naming the method and URL,
    /// and neither the secret nor the signature is in it.
    #[test]
    fn a_connection_that_cannot_be_opened_is_a_store_error_naming_the_url_and_no_secret() {
        let addr = {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            listener.local_addr().unwrap()
        };
        let config = config_at(addr);
        let s3 = S3Store::new(
            config.clone(),
            Arc::new(HttpTransport::new(options())),
            Arc::new(SigV4::new(&config)),
        )
        .unwrap();
        let err = s3.put("d/k", b"v").unwrap_err();
        assert!(matches!(err, DataError::Store(_)));
        let err = err.to_string();
        assert!(
            err.contains(&format!("S3 transport: PUT http://{addr}/mocap/d/k")),
            "{err}"
        );
        assert!(!err.contains("that-opens-nothing"), "{err}");
        assert!(!err.contains("Signature="), "{err}");
    }

    /// The verifier is only worth anything as a check on the signer if it is itself right,
    /// so it is held to the same published examples: the S3 reference's GET-object and
    /// list-objects requests verify as documented, and stop verifying when one byte moves.
    #[test]
    fn the_verifier_accepts_the_documented_examples_and_rejects_a_changed_request() {
        let documented = SecretKeys {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            session_token: None,
        };
        let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let wire = |target: &str, extra: &[(&str, &str)], signed: &str, signature: &str| {
            let mut headers = vec![
                (
                    "host".to_string(),
                    " examplebucket.s3.amazonaws.com".to_string(),
                ),
                ("x-amz-content-sha256".to_string(), format!(" {empty}")),
                ("x-amz-date".to_string(), " 20130524T000000Z".to_string()),
                (
                    "authorization".to_string(),
                    format!(
                        " AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/\
                         s3/aws4_request,SignedHeaders={signed},Signature={signature}"
                    ),
                ),
            ];
            headers.extend(extra.iter().map(|(n, v)| (n.to_string(), format!(" {v}"))));
            Wire {
                method: "GET".into(),
                target: target.into(),
                headers,
                body: Vec::new(),
            }
        };
        let at = 1_369_353_600;
        let get = |range: &str| {
            wire(
                "/test.txt",
                &[("range", range)],
                "host;range;x-amz-content-sha256;x-amz-date",
                "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
            )
        };
        assert_eq!(
            verify(&get("bytes=0-9"), &documented, "us-east-1", at),
            Ok(())
        );
        let list = |target: &str| {
            wire(
                target,
                &[],
                "host;x-amz-content-sha256;x-amz-date",
                "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7",
            )
        };
        assert_eq!(
            verify(&list("/?max-keys=2&prefix=J"), &documented, "us-east-1", at),
            Ok(())
        );
        // The query is canonicalised by the verifier, not trusted in the order it arrived.
        assert_eq!(
            verify(&list("/?prefix=J&max-keys=2"), &documented, "us-east-1", at),
            Ok(())
        );

        let code =
            |wire: &Wire, now: u64| verify(wire, &documented, "us-east-1", now).unwrap_err().1;
        assert_eq!(code(&get("bytes=0-10"), at), "SignatureDoesNotMatch");
        assert_eq!(
            code(&list("/?max-keys=3&prefix=J"), at),
            "SignatureDoesNotMatch"
        );
        assert_eq!(
            code(&list("/other?max-keys=2&prefix=J"), at),
            "SignatureDoesNotMatch"
        );
        assert_eq!(
            code(&get("bytes=0-9"), at + 16 * 60),
            "RequestTimeTooSkewed"
        );
        let mut with_body = get("bytes=0-9");
        with_body.body = b"x".to_vec();
        assert_eq!(code(&with_body, at), "XAmzContentSHA256Mismatch");
    }
}
