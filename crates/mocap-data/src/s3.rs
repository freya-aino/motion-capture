//! `S3Store`: the [`ObjectStore`] semantics of an S3-compatible bucket, with the HTTP transport
//! and the request signing behind seams.
//!
//! The planned dataset source is an S3-compatible bucket. This module owns everything about
//! that which is *decidable without a bucket*: the key-to-URL mapping under both addressing
//! styles, URI encoding of keys and query strings, `ListObjectsV2` with continuation tokens,
//! and the mapping from HTTP status plus the S3 XML error document onto [`DataError`]. The two
//! things it does not own sit behind one-method seams, and both now have an implementation:
//!
//! * **The transport.** [`Transport`] is one method: take a [`Request`], return a [`Response`].
//!   The real one is `HttpTransport` in `s3_http`, behind the non-default `s3-http` cargo
//!   feature; without the feature the crate ships only [`UnimplementedTransport`], which names
//!   the gap when called. An in-process mock bucket lives in this module's test code.
//! * **The signing.** [`Signer`] is implemented by [`crate::sigv4::SigV4`], AWS Signature V4
//!   over SHA-256 and HMAC-SHA256 from the RustCrypto crates, checked against AWS's published
//!   examples.
//!
//! **A mock is not a bucket, and neither is a local server.** No S3 service has ever been
//! contacted from this repository. The conformance transcript says this module's *semantics*
//! match `LocalStore` and `MemoryStore`, and the published vectors say the signature
//! arithmetic is AWS's; neither says anything about a particular service.

use crate::DataError;
use crate::store::{ObjectStore, validate_key, validate_prefix};
use std::sync::Arc;

/// Bucket addressing style. S3-compatible services differ here and the service's choice is not
/// knowable from this repository, so it is configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Addressing {
    /// `https://host/bucket/key` — what self-hosted services (garage, MinIO) normally want.
    #[default]
    Path,
    /// `https://bucket.host/key` — AWS's own style.
    VirtualHost,
}

/// Resolved access keys. Only a [`Signer`] has any use for these.
///
/// `Debug` is written by hand so that the secret and the session token never reach a log, a
/// panic message or a test failure: it prints the access key id (which is not secret, and is
/// sent in the clear in every `Authorization` header) and `<redacted>` for the rest.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretKeys {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

impl std::fmt::Debug for SecretKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SecretKeys")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"<redacted>")
            .field(
                "session_token",
                &self.session_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// Where the credentials come from. The service's mechanism is unknown, so this is a
/// configured choice rather than a built-in assumption.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Credentials {
    /// Carried in the config file. Fine for a self-hosted service, and the plainest thing to
    /// configure; it does put the secret in the file.
    Static(SecretKeys),
    /// `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN`, read on use.
    #[default]
    Environment,
    /// An unauthenticated request, for a public bucket.
    Anonymous,
}

impl Credentials {
    /// `Ok(None)` means *send the request unsigned*. An environment source with no keys set is
    /// an error that names the variable, not a silent fall back to anonymous.
    pub fn resolve(&self) -> Result<Option<SecretKeys>, DataError> {
        match self {
            Credentials::Static(keys) => Ok(Some(keys.clone())),
            Credentials::Anonymous => Ok(None),
            Credentials::Environment => {
                let var = |name: &str| {
                    std::env::var(name).map_err(|_| {
                        DataError::Store(format!("{name} is not set in the environment"))
                    })
                };
                Ok(Some(SecretKeys {
                    access_key_id: var("AWS_ACCESS_KEY_ID")?,
                    secret_access_key: var("AWS_SECRET_ACCESS_KEY")?,
                    session_token: std::env::var("AWS_SESSION_TOKEN").ok(),
                }))
            }
        }
    }
}

/// Everything about the bucket that this repository cannot know: it comes from config, never
/// from a constant. The crate parses no TOML itself (see `mocap-core`'s `Config`); a caller
/// fills this struct in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct S3Config {
    /// Scheme and authority only, e.g. `https://s3.example.net:3900`. No path.
    pub endpoint: String,
    pub bucket: String,
    /// Signed into every request by SigV4, so it matters even against a service that ignores
    /// regions.
    pub region: String,
    pub addressing: Addressing,
    pub credentials: Credentials,
    /// `max-keys` asked for per `list` page. 1000 is S3's own maximum and default.
    pub max_keys: u32,
}

impl Default for S3Config {
    /// Deliberately not usable: `endpoint` and `bucket` have no honest default, so the default
    /// value fails [`S3Config::validate`] until a config file supplies them.
    fn default() -> S3Config {
        S3Config {
            endpoint: String::new(),
            bucket: String::new(),
            region: "us-east-1".into(),
            addressing: Addressing::default(),
            credentials: Credentials::default(),
            max_keys: 1000,
        }
    }
}

/// The environment variables [`S3Config::from_env`] reads. The access keys are not among them:
/// those are [`Credentials::Environment`]'s `AWS_*` variables, read when a request is signed.
pub const ENV_ENDPOINT: &str = "MOCAP_S3_ENDPOINT";
pub const ENV_BUCKET: &str = "MOCAP_S3_BUCKET";
pub const ENV_REGION: &str = "MOCAP_S3_REGION";
pub const ENV_ADDRESSING: &str = "MOCAP_S3_ADDRESSING";
pub const ENV_CREDENTIALS: &str = "MOCAP_S3_CREDENTIALS";
pub const ENV_MAX_KEYS: &str = "MOCAP_S3_MAX_KEYS";

impl S3Config {
    /// The bucket described by the process environment.
    ///
    /// `MOCAP_S3_ENDPOINT`, `MOCAP_S3_BUCKET`, `MOCAP_S3_REGION` and `MOCAP_S3_ADDRESSING`
    /// (`path` or `virtual-host`) are all required: none has an honest default, and a guessed
    /// region or addressing style fails later as a signature mismatch that names neither.
    /// `MOCAP_S3_CREDENTIALS` is `environment` (the default: the `AWS_*` variables, read when a
    /// request is signed) or `anonymous`; `MOCAP_S3_MAX_KEYS` defaults to 1000. No secret is
    /// read here, and a static secret cannot be configured this way at all.
    pub fn from_env() -> Result<S3Config, DataError> {
        S3Config::from_lookup(|name| std::env::var(name).ok())
    }

    /// [`S3Config::from_env`] over any name-to-value source, so a caller holding a parsed
    /// config file (or a test) can use the same keys without touching the environment.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<S3Config, DataError> {
        let bad = |why: String| DataError::Store(format!("invalid S3 config: {why}"));
        let required = |name: &str| {
            lookup(name)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| bad(format!("{name} is not set")))
        };
        let addressing = match required(ENV_ADDRESSING)?.as_str() {
            "path" => Addressing::Path,
            "virtual-host" => Addressing::VirtualHost,
            other => {
                return Err(bad(format!(
                    "{ENV_ADDRESSING} must be `path` or `virtual-host`, not `{other}`"
                )));
            }
        };
        let credentials = match lookup(ENV_CREDENTIALS).as_deref() {
            None | Some("") | Some("environment") => Credentials::Environment,
            Some("anonymous") => Credentials::Anonymous,
            Some(other) => {
                return Err(bad(format!(
                    "{ENV_CREDENTIALS} must be `environment` or `anonymous`, not `{other}`"
                )));
            }
        };
        let max_keys = match lookup(ENV_MAX_KEYS).filter(|v| !v.is_empty()) {
            None => 1000,
            Some(v) => v
                .parse()
                .map_err(|_| bad(format!("{ENV_MAX_KEYS} must be an integer, not `{v}`")))?,
        };
        let config = S3Config {
            endpoint: required(ENV_ENDPOINT)?,
            bucket: required(ENV_BUCKET)?,
            region: required(ENV_REGION)?,
            addressing,
            credentials,
            max_keys,
        };
        config.validate()?;
        Ok(config)
    }

    /// Split the endpoint into `(scheme, authority)`, rejecting anything this module cannot
    /// address.
    fn parts(&self) -> Result<(&str, &str), DataError> {
        let bad = |why: &str| Err(DataError::Store(format!("invalid S3 config: {why}")));
        let Some((scheme, rest)) = self.endpoint.split_once("://") else {
            return bad("endpoint must be scheme://host[:port]");
        };
        if !matches!(scheme, "http" | "https") {
            return bad("endpoint scheme must be http or https");
        }
        let authority = rest.trim_end_matches('/');
        if authority.is_empty() {
            return bad("endpoint has no host");
        }
        if authority.contains('/') {
            return bad("endpoint must not have a path component");
        }
        Ok((scheme, authority))
    }

    pub fn validate(&self) -> Result<(), DataError> {
        let bad = |why: &str| Err(DataError::Store(format!("invalid S3 config: {why}")));
        self.parts()?;
        if self.bucket.is_empty() {
            return bad("bucket is empty");
        }
        let dotted_vhost = self.bucket.contains('.') && self.addressing == Addressing::VirtualHost;
        if self.bucket.contains('/') || dotted_vhost {
            // A dot in a virtual-host bucket name breaks TLS certificate matching, and a slash
            // is never a bucket name under either style.
            return bad("bucket name is not addressable (slash, or a dot under virtual-host)");
        }
        if self.region.is_empty() {
            return bad("region is empty");
        }
        if !(1..=1000).contains(&self.max_keys) {
            return bad("max_keys must be in 1..=1000");
        }
        Ok(())
    }
}

/// The HTTP methods this module uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Get,
    Head,
    Put,
    Delete,
}

impl Method {
    pub fn as_str(self) -> &'static str {
        match self {
            Method::Get => "GET",
            Method::Head => "HEAD",
            Method::Put => "PUT",
            Method::Delete => "DELETE",
        }
    }
}

/// One HTTP request, as far as this module is concerned. `path` is already URI-encoded;
/// `query` holds *decoded* pairs, which [`Request::canonical_query`] encodes.
#[derive(Clone, Debug)]
pub struct Request {
    pub method: Method,
    pub scheme: String,
    pub host: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    /// Lowercase header names, which is what SigV4 canonicalises to anyway.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// The query string, percent-encoded and sorted by key — SigV4's canonical form, so one
    /// function serves both the URL and the signature.
    pub fn canonical_query(&self) -> String {
        let mut pairs: Vec<(String, String)> = self
            .query
            .iter()
            .map(|(k, v)| (uri_encode(k, true), uri_encode(v, true)))
            .collect();
        pairs.sort();
        pairs
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("&")
    }

    /// The absolute URL a transport would open.
    pub fn url(&self) -> String {
        let q = self.canonical_query();
        let sep = if q.is_empty() { "" } else { "?" };
        format!("{}://{}{}{sep}{q}", self.scheme, self.host, self.path)
    }

    /// Header lookup, case-insensitive as HTTP requires.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// One HTTP response.
#[derive(Clone, Debug)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// The transport seam: everything S3 needs from the network, in one method.
///
/// The real implementation is `HttpTransport`, compiled only with the `s3-http` feature.
/// A transport must send the request's headers as given (the signature covers them) and must
/// not follow redirects, which would replay signed headers at another host.
pub trait Transport: Send + Sync {
    fn send(&self, request: &Request) -> Result<Response, DataError>;
}

/// The transport a default build ships: none. It names the gap instead of pretending.
pub struct UnimplementedTransport;

impl Transport for UnimplementedTransport {
    fn send(&self, request: &Request) -> Result<Response, DataError> {
        Err(DataError::Store(format!(
            "no S3 transport is compiled in: {} {} needs the HTTP client, which is behind \
             mocap-data's non-default `s3-http` feature",
            request.method.as_str(),
            request.url()
        )))
    }
}

/// The signing seam. A signer mutates the request in place, adding `authorization`,
/// `x-amz-date` and `x-amz-content-sha256`. The implementation is [`crate::sigv4::SigV4`].
pub trait Signer: Send + Sync {
    fn sign(&self, request: &mut Request) -> Result<(), DataError>;
}

/// Percent-encode per RFC 3986 with S3's unreserved set (`A-Za-z0-9-._~`), uppercase hex.
/// `encode_slash` is false for an object path (where `/` stays literal) and true everywhere
/// else, which is exactly the distinction SigV4's canonical request draws.
pub fn uri_encode(s: &str, encode_slash: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char)
            }
            b'/' if !encode_slash => out.push('/'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Reverse [`uri_encode`]. A malformed escape or non-UTF-8 result is an error, not a lossy
/// replacement: a key that does not round-trip is a bug worth seeing.
pub fn percent_decode(s: &str) -> Result<String, DataError> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = bytes
                .get(i + 1..i + 3)
                .and_then(|h| std::str::from_utf8(h).ok())
                .and_then(|h| u8::from_str_radix(h, 16).ok());
            match hex {
                Some(b) => {
                    out.push(b);
                    i += 3;
                }
                None => {
                    return Err(DataError::Store(format!(
                        "malformed percent-escape in `{s}` at byte {i}"
                    )));
                }
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|e| DataError::Store(format!("percent-decode is not UTF-8: {e}")))
}

/// The five XML predefined entities. S3 responses use them for key and message text.
fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Inner text of every `<tag>…</tag>` in document order.
///
/// This is a tag scanner, not an XML parser: it assumes the flat `ListObjectsV2` / `Error`
/// document shape (no namespaces, no attributes on these elements, no nesting of the scanned
/// tag inside itself) and `S3Store` only ever scans it for `Key`, `IsTruncated`,
/// `NextContinuationToken`, `Code` and `Message`. `S3Store` asks for `encoding-type=url`, so
/// key text is percent-encoded and cannot contain markup.
fn xml_elements(body: &str, tag: &str) -> Vec<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(start) = rest.find(&open) {
        let after = &rest[start + open.len()..];
        match after.find(&close) {
            Some(end) => {
                out.push(xml_unescape(&after[..end]));
                rest = &after[end + close.len()..];
            }
            None => break,
        }
    }
    out
}

fn xml_text(body: &str, tag: &str) -> Option<String> {
    xml_elements(body, tag).into_iter().next()
}

/// Keyed blob storage over an S3-compatible bucket.
///
/// Construction is config plus the two seams; nothing here reads the environment or a file by
/// itself ([`S3Config::from_env`] and [`Credentials::Environment`] are the two places that do,
/// and both are opt-in). The day a bucket exists, a caller builds an [`S3Config`], calls
/// [`S3Store::from_config`], and every consumer of [`ObjectStore`] is unchanged.
pub struct S3Store {
    config: S3Config,
    scheme: String,
    /// The `Host` header and URL authority, with the bucket already folded in under
    /// virtual-host addressing.
    host: String,
    transport: Arc<dyn Transport>,
    signer: Arc<dyn Signer>,
}

impl S3Store {
    pub fn new(
        config: S3Config,
        transport: Arc<dyn Transport>,
        signer: Arc<dyn Signer>,
    ) -> Result<S3Store, DataError> {
        config.validate()?;
        let (scheme, authority) = config.parts()?;
        let host = match config.addressing {
            Addressing::Path => authority.to_string(),
            Addressing::VirtualHost => format!("{}.{authority}", config.bucket),
        };
        Ok(S3Store {
            scheme: scheme.to_string(),
            host,
            config,
            transport,
            signer,
        })
    }

    /// The store a config alone describes: SigV4 signing with the config's region and
    /// credentials, over the HTTP transport when the `s3-http` feature is compiled in. Without
    /// the feature the store is valid and every call fails with the message
    /// [`UnimplementedTransport`] carries.
    pub fn from_config(config: S3Config) -> Result<S3Store, DataError> {
        let signer = Arc::new(crate::sigv4::SigV4::new(&config));
        #[cfg(feature = "s3-http")]
        let transport: Arc<dyn Transport> = Arc::new(crate::s3_http::HttpTransport::new(
            crate::s3_http::HttpOptions::default(),
        ));
        #[cfg(not(feature = "s3-http"))]
        let transport: Arc<dyn Transport> = Arc::new(UnimplementedTransport);
        S3Store::new(config, transport, signer)
    }

    pub fn config(&self) -> &S3Config {
        &self.config
    }

    /// The request path for an object key, URI-encoded with `/` left literal.
    fn object_path(&self, key: &str) -> String {
        match self.config.addressing {
            Addressing::Path => format!("/{}/{}", self.config.bucket, uri_encode(key, false)),
            Addressing::VirtualHost => format!("/{}", uri_encode(key, false)),
        }
    }

    /// The request path for a bucket-level operation (`list`).
    fn bucket_path(&self) -> String {
        match self.config.addressing {
            Addressing::Path => format!("/{}", self.config.bucket),
            Addressing::VirtualHost => "/".into(),
        }
    }

    fn send(
        &self,
        method: Method,
        path: String,
        query: Vec<(String, String)>,
        extra_headers: Vec<(String, String)>,
        body: Vec<u8>,
    ) -> Result<Response, DataError> {
        let mut headers = vec![
            ("host".into(), self.host.clone()),
            ("content-length".into(), body.len().to_string()),
        ];
        headers.extend(extra_headers);
        let mut request = Request {
            method,
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            path,
            query,
            headers,
            body,
        };
        self.signer.sign(&mut request)?;
        self.transport.send(&request)
    }

    /// Status plus the S3 XML error document, as a [`DataError`]. `404` is the missing-key
    /// error every backend returns; anything else non-2xx is a store error naming the status
    /// and the service's own `Code`, because guessing further would be invention.
    fn error(&self, what: &str, response: &Response) -> DataError {
        if response.status == 404 {
            return DataError::NotFound(what.to_string());
        }
        let body = String::from_utf8_lossy(&response.body);
        let code = xml_text(&body, "Code").unwrap_or_else(|| "no Code element".into());
        let message = xml_text(&body, "Message").unwrap_or_default();
        DataError::Store(format!(
            "S3 {} on `{what}`: {code}{}{message}",
            response.status,
            if message.is_empty() { "" } else { ": " }
        ))
    }

    /// Delete an object. Not part of [`ObjectStore`] (which has no delete); S3's own semantics
    /// are idempotent, so deleting an absent key succeeds.
    pub fn delete(&self, key: &str) -> Result<(), DataError> {
        validate_key(key)?;
        let response = self.send(
            Method::Delete,
            self.object_path(key),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )?;
        match response.status {
            200..=299 => Ok(()),
            _ => Err(self.error(key, &response)),
        }
    }

    /// The size of an object in bytes, from a `HEAD`. Not part of [`ObjectStore`]. A `HEAD`
    /// response has no body, so a failure other than 404 carries the status and no `Code`.
    pub fn head(&self, key: &str) -> Result<u64, DataError> {
        validate_key(key)?;
        let response = self.send(
            Method::Head,
            self.object_path(key),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )?;
        if !(200..=299).contains(&response.status) {
            return Err(self.error(key, &response));
        }
        response
            .header("content-length")
            .and_then(|v| v.trim().parse().ok())
            .ok_or_else(|| {
                DataError::Store(format!(
                    "S3 HEAD on `{key}` carried no readable content-length"
                ))
            })
    }

    /// `len` bytes of an object starting at `offset`, by a `Range` request. Not part of
    /// [`ObjectStore`]. A range running past the end returns the bytes that exist, as S3
    /// does; one starting at or past the end is the service's `416 InvalidRange`. Anything
    /// but `206` is an error, including a `200`: a service that ignored the header would
    /// otherwise hand back the whole object as though it were the slice.
    pub fn get_range(&self, key: &str, offset: u64, len: u64) -> Result<Vec<u8>, DataError> {
        validate_key(key)?;
        let last = len
            .checked_sub(1)
            .and_then(|l| offset.checked_add(l))
            .ok_or_else(|| {
                DataError::Store(format!(
                    "byte range {offset}+{len} on `{key}` is empty or overflows"
                ))
            })?;
        let response = self.send(
            Method::Get,
            self.object_path(key),
            Vec::new(),
            vec![("range".into(), format!("bytes={offset}-{last}"))],
            Vec::new(),
        )?;
        match response.status {
            206 => Ok(response.body),
            200 => Err(DataError::Store(format!(
                "S3 answered a range request on `{key}` with 200: the Range header was ignored"
            ))),
            _ => Err(self.error(key, &response)),
        }
    }
}

impl ObjectStore for S3Store {
    fn get(&self, key: &str) -> Result<Vec<u8>, DataError> {
        validate_key(key)?;
        let response = self.send(
            Method::Get,
            self.object_path(key),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )?;
        match response.status {
            200..=299 => Ok(response.body),
            _ => Err(self.error(key, &response)),
        }
    }

    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError> {
        validate_key(key)?;
        let response = self.send(
            Method::Put,
            self.object_path(key),
            Vec::new(),
            Vec::new(),
            bytes.to_vec(),
        )?;
        match response.status {
            200..=299 => Ok(()),
            _ => Err(self.error(key, &response)),
        }
    }

    /// `ListObjectsV2`, following continuation tokens until the service stops truncating.
    ///
    /// No `delimiter` is sent, so the listing is flat and there are no `CommonPrefixes`; the
    /// order is the one S3 documents (ascending UTF-8 byte order per page, pages in order),
    /// and this does not re-sort — a service that lists out of order is a service that broke
    /// the contract, and the conformance suite is where that shows up.
    fn list(&self, prefix: &str) -> Result<Vec<String>, DataError> {
        validate_prefix(prefix)?;
        let mut out = Vec::new();
        let mut token: Option<String> = None;
        loop {
            let mut query = vec![
                ("list-type".to_string(), "2".to_string()),
                ("prefix".to_string(), prefix.to_string()),
                ("max-keys".to_string(), self.config.max_keys.to_string()),
                ("encoding-type".to_string(), "url".to_string()),
            ];
            if let Some(t) = &token {
                query.push(("continuation-token".to_string(), t.clone()));
            }
            let response = self.send(
                Method::Get,
                self.bucket_path(),
                query,
                Vec::new(),
                Vec::new(),
            )?;
            if !(200..=299).contains(&response.status) {
                return Err(self.error(prefix, &response));
            }
            let body = String::from_utf8_lossy(&response.body);
            for key in xml_elements(&body, "Key") {
                out.push(percent_decode(&key)?);
            }
            if xml_text(&body, "IsTruncated").as_deref() != Some("true") {
                return Ok(out);
            }
            let next = xml_text(&body, "NextContinuationToken").ok_or_else(|| {
                DataError::Store("S3 list is truncated but carries no NextContinuationToken".into())
            })?;
            if token.as_deref() == Some(next.as_str()) {
                // Following the same token again would loop forever.
                return Err(DataError::Store(format!(
                    "S3 list repeated continuation token `{next}`"
                )));
            }
            token = Some(next);
        }
    }
}

/// The in-process bucket the tests and the conformance suite run against.
///
/// It is a plain `BTreeMap` behind an S3-shaped HTTP surface: it decodes the URI-encoded key
/// out of the path, answers `GET` (whole or one byte range)/`HEAD`/`PUT`/`DELETE`/
/// `ListObjectsV2`, returns `404 NoSuchKey` for a key that was never written, pages a listing
/// with continuation tokens, and refuses an unsigned request with `403 AccessDenied`. **It is
/// not a bucket**: it does not authenticate (it only checks that an `authorization` header is
/// present — the local HTTP server in `s3_http`'s tests wraps it and verifies the signature),
/// it has no ACLs, no versioning, no multipart upload, no `delimiter`/`CommonPrefixes` support
/// and no network.
#[cfg(test)]
pub(crate) mod mock {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    pub struct MockBucket {
        objects: Mutex<BTreeMap<String, Vec<u8>>>,
        /// Keys per list page, so pagination is exercised with small fixtures.
        page_size: usize,
        bucket: String,
        addressing: Addressing,
        expected_host: String,
        requests: Mutex<Vec<String>>,
    }

    fn xml(body: &str) -> Response {
        Response {
            status: 200,
            headers: vec![("content-type".into(), "application/xml".into())],
            body: format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>{body}").into_bytes(),
        }
    }

    fn fail(status: u16, code: &str, message: &str) -> Response {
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

    /// `Range: bytes=first-last` over one object: `206` with the bytes that exist, or `416`
    /// when the range starts at or past the end. Only that one form of the header is read.
    fn ranged(range: &str, bytes: &[u8]) -> Response {
        let parsed = range
            .strip_prefix("bytes=")
            .and_then(|r| r.split_once('-'))
            .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)));
        match parsed {
            Some((first, last)) if first <= last && first < bytes.len() => {
                let end = last.min(bytes.len() - 1);
                Response {
                    status: 206,
                    headers: vec![
                        ("content-length".into(), (end - first + 1).to_string()),
                        (
                            "content-range".into(),
                            format!("bytes {first}-{end}/{}", bytes.len()),
                        ),
                    ],
                    body: bytes[first..=end].to_vec(),
                }
            }
            Some(_) => fail(
                416,
                "InvalidRange",
                "the requested range is not satisfiable",
            ),
            None => fail(400, "InvalidArgument", "unreadable Range header"),
        }
    }

    impl MockBucket {
        pub fn new(config: &S3Config, page_size: usize) -> MockBucket {
            let (_, authority) = config.parts().expect("valid config");
            let expected_host = match config.addressing {
                Addressing::Path => authority.to_string(),
                Addressing::VirtualHost => format!("{}.{authority}", config.bucket),
            };
            MockBucket {
                objects: Mutex::new(BTreeMap::new()),
                page_size,
                bucket: config.bucket.clone(),
                addressing: config.addressing,
                expected_host,
                requests: Mutex::new(Vec::new()),
            }
        }

        /// `"GET https://host/path?query"` per request served, in order.
        pub fn requests(&self) -> Vec<String> {
            self.requests.lock().unwrap().clone()
        }

        pub fn object_count(&self) -> usize {
            self.objects.lock().unwrap().len()
        }

        /// Split the request path into the addressed bucket and the decoded key (empty key =
        /// a bucket-level request).
        fn route(&self, path: &str) -> Result<(String, String), Response> {
            let decode =
                |s: &str| percent_decode(s).map_err(|e| fail(400, "InvalidURI", &format!("{e}")));
            let rest = path.strip_prefix('/').unwrap_or(path);
            match self.addressing {
                Addressing::Path => match rest.split_once('/') {
                    Some((bucket, key)) => Ok((decode(bucket)?, decode(key)?)),
                    None => Ok((decode(rest)?, String::new())),
                },
                Addressing::VirtualHost => Ok((self.bucket.clone(), decode(rest)?)),
            }
        }

        /// Decoded query pairs, parsed back out of the wire form — so the mock exercises
        /// [`Request::canonical_query`] the way a server would.
        fn query(&self, request: &Request) -> Result<Vec<(String, String)>, Response> {
            let raw = request.canonical_query();
            if raw.is_empty() {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            for pair in raw.split('&') {
                let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
                let d = |s: &str| {
                    percent_decode(s).map_err(|e| fail(400, "InvalidArgument", &format!("{e}")))
                };
                out.push((d(k)?, d(v)?));
            }
            Ok(out)
        }

        fn list(&self, request: &Request, prefix_bucket: &str) -> Response {
            let query = match self.query(request) {
                Ok(q) => q,
                Err(r) => return r,
            };
            let get = |name: &str| {
                query
                    .iter()
                    .find(|(k, _)| k == name)
                    .map(|(_, v)| v.clone())
            };
            if get("list-type").as_deref() != Some("2") {
                return fail(400, "InvalidArgument", "only ListObjectsV2 is implemented");
            }
            if get("encoding-type").as_deref() != Some("url") {
                // S3 itself allows this; the mock does not, because a key holding `<` or `&`
                // would then need XML escaping and nothing here would ever exercise it.
                return fail(
                    400,
                    "InvalidArgument",
                    "the mock requires encoding-type=url",
                );
            }
            let prefix = get("prefix").unwrap_or_default();
            let max_keys: usize = match get("max-keys") {
                Some(v) => match v.parse() {
                    Ok(n) if (1..=1000).contains(&n) => n,
                    _ => return fail(400, "InvalidArgument", "max-keys out of range"),
                },
                None => 1000,
            };
            // The token is "after this key"; a real token is opaque, and `S3Store` treats it
            // as opaque, which is the property that matters here.
            let after =
                get("continuation-token").map(|t| t.trim_start_matches("after:").to_string());
            let objects = self.objects.lock().unwrap();
            let matching: Vec<&String> = objects
                .keys()
                .filter(|k| k.starts_with(&prefix))
                .filter(|k| after.as_ref().is_none_or(|a| *k > a))
                .collect();
            let page_len = max_keys.min(self.page_size);
            let truncated = matching.len() > page_len;
            let page = &matching[..page_len.min(matching.len())];
            let mut body = format!(
                "<ListBucketResult><Name>{prefix_bucket}</Name><Prefix>{}</Prefix>\
                 <MaxKeys>{max_keys}</MaxKeys><KeyCount>{}</KeyCount><IsTruncated>{}</IsTruncated>",
                uri_encode(&prefix, true),
                page.len(),
                truncated
            );
            if truncated {
                let last = page.last().expect("a truncated page is non-empty");
                body.push_str(&format!(
                    "<NextContinuationToken>after:{last}</NextContinuationToken>"
                ));
            }
            for key in page {
                body.push_str(&format!(
                    "<Contents><Key>{}</Key><Size>{}</Size></Contents>",
                    uri_encode(key, true),
                    objects[*key].len()
                ));
            }
            body.push_str("</ListBucketResult>");
            xml(&body)
        }
    }

    impl Transport for MockBucket {
        fn send(&self, request: &Request) -> Result<Response, DataError> {
            self.requests.lock().unwrap().push(format!(
                "{} {}",
                request.method.as_str(),
                request.url()
            ));

            // Everything a server checks before it looks at the object.
            if request.header("authorization").is_none() {
                return Ok(fail(403, "AccessDenied", "the request was not signed"));
            }
            if request.header("host") != Some(self.expected_host.as_str()) {
                return Ok(fail(400, "BadRequest", "wrong Host header"));
            }
            if request.header("content-length") != Some(request.body.len().to_string().as_str()) {
                return Ok(fail(
                    400,
                    "BadRequest",
                    "content-length disagrees with the body",
                ));
            }
            let (bucket, key) = match self.route(&request.path) {
                Ok(parts) => parts,
                Err(response) => return Ok(response),
            };
            if bucket != self.bucket {
                return Ok(fail(404, "NoSuchBucket", "no such bucket"));
            }
            Ok(match (request.method, key.as_str()) {
                (Method::Get, "") => self.list(request, &bucket),
                (Method::Get, key) => match self.objects.lock().unwrap().get(key) {
                    Some(bytes) => match request.header("range") {
                        None => Response {
                            status: 200,
                            headers: vec![("content-length".into(), bytes.len().to_string())],
                            body: bytes.clone(),
                        },
                        Some(range) => ranged(range, bytes),
                    },
                    None => fail(404, "NoSuchKey", "the specified key does not exist"),
                },
                (Method::Head, "") => fail(400, "BadRequest", "HEAD needs a key"),
                // A HEAD response carries the object's length and never a body, error or not.
                (Method::Head, key) => match self.objects.lock().unwrap().get(key) {
                    Some(bytes) => Response {
                        status: 200,
                        headers: vec![("content-length".into(), bytes.len().to_string())],
                        body: Vec::new(),
                    },
                    None => Response {
                        status: 404,
                        headers: Vec::new(),
                        body: Vec::new(),
                    },
                },
                (Method::Put, "") => fail(400, "BadRequest", "PUT needs a key"),
                (Method::Put, key) => {
                    self.objects
                        .lock()
                        .unwrap()
                        .insert(key.to_string(), request.body.clone());
                    Response {
                        status: 200,
                        headers: vec![("etag".into(), format!("\"{}\"", request.body.len()))],
                        body: Vec::new(),
                    }
                }
                (Method::Delete, "") => fail(400, "BadRequest", "DELETE needs a key"),
                // S3's delete is idempotent: an absent key is still a 204.
                (Method::Delete, key) => {
                    self.objects.lock().unwrap().remove(key);
                    Response {
                        status: 204,
                        headers: Vec::new(),
                        body: Vec::new(),
                    }
                }
            })
        }
    }

    /// A stand-in signer. It adds the headers SigV4 would add, with a signature that is a
    /// length, not a MAC: it proves that `S3Store` routes every request through the signer and
    /// that the mock's signature check is reachable. **It proves nothing about SigV4.**
    pub struct StubSigner;

    impl Signer for StubSigner {
        fn sign(&self, request: &mut Request) -> Result<(), DataError> {
            let canonical = format!(
                "{}\n{}\n{}",
                request.method.as_str(),
                request.path,
                request.canonical_query()
            );
            request
                .headers
                .push(("x-amz-content-sha256".into(), "UNSIGNED-PAYLOAD".into()));
            request
                .headers
                .push(("x-amz-date".into(), "20260101T000000Z".into()));
            request.headers.push((
                "authorization".into(),
                format!("STUB-NOT-SIGV4 over={} bytes", canonical.len()),
            ));
            Ok(())
        }
    }

    /// Config pointing at nothing, for the mock to answer.
    pub fn config(addressing: Addressing) -> S3Config {
        S3Config {
            endpoint: "http://s3.invalid:3900".into(),
            bucket: "mocap".into(),
            region: "garage".into(),
            addressing,
            credentials: Credentials::Anonymous,
            max_keys: 1000,
        }
    }

    /// An `S3Store` over a fresh mock bucket, plus the bucket for inspection.
    pub fn store(addressing: Addressing, page_size: usize) -> (Arc<MockBucket>, S3Store) {
        let config = config(addressing);
        let bucket = Arc::new(MockBucket::new(&config, page_size));
        let transport: Arc<dyn Transport> = bucket.clone();
        let store = S3Store::new(config, transport, Arc::new(StubSigner)).unwrap();
        (bucket, store)
    }
}

#[cfg(test)]
mod tests {
    use super::mock::{MockBucket, StubSigner, config, store};
    use super::*;

    #[test]
    fn round_trip_overwrite_and_delete() {
        let (bucket, s3) = store(Addressing::Path, 1000);
        s3.put("datasets/a.txt", b"hello").unwrap();
        assert_eq!(s3.get("datasets/a.txt").unwrap(), b"hello");
        s3.put("datasets/a.txt", b"").unwrap();
        assert_eq!(s3.get("datasets/a.txt").unwrap(), b"");
        assert_eq!(bucket.object_count(), 1);
        s3.delete("datasets/a.txt").unwrap();
        assert!(matches!(
            s3.get("datasets/a.txt"),
            Err(DataError::NotFound(_))
        ));
        // S3's delete is idempotent, and so is this one.
        s3.delete("datasets/a.txt").unwrap();
        assert_eq!(bucket.object_count(), 0);
    }

    #[test]
    fn a_missing_key_is_a_404_mapped_to_the_missing_key_error() {
        let (bucket, s3) = store(Addressing::Path, 1000);
        assert!(matches!(s3.get("nope"), Err(DataError::NotFound(_))));
        assert_eq!(
            bucket.requests(),
            vec!["GET http://s3.invalid:3900/mocap/nope"]
        );
    }

    #[test]
    fn awkward_keys_are_percent_encoded_on_the_wire_and_round_trip() {
        let (bucket, s3) = store(Addressing::Path, 1000);
        let key = "awkward/hash#and?query & plus+pct%20 ünïcødé.txt";
        s3.put(key, b"v").unwrap();
        assert_eq!(s3.get(key).unwrap(), b"v");
        let url = &bucket.requests()[0];
        assert!(url.contains("%23and%3Fquery"), "{url}");
        assert!(url.contains("%20%26%20plus%2Bpct%2520"), "{url}");
        assert!(url.contains("%C3%BCn%C3%AFc%C3%B8d%C3%A9"), "{url}");
        // The slash in the key stays a path separator; nothing else does.
        assert!(url.contains("/mocap/awkward/"), "{url}");
        assert_eq!(s3.list("awkward/").unwrap(), vec![key]);
    }

    #[test]
    fn the_two_addressing_styles_build_the_urls_they_claim() {
        let (path, path_store) = store(Addressing::Path, 1000);
        let (vhost, vhost_store) = store(Addressing::VirtualHost, 1000);
        path_store.put("k", b"v").unwrap();
        vhost_store.put("k", b"v").unwrap();
        assert_eq!(path.requests(), vec!["PUT http://s3.invalid:3900/mocap/k"]);
        assert_eq!(vhost.requests(), vec!["PUT http://mocap.s3.invalid:3900/k"]);
        // Both reach the object, which is the point of the style being configuration.
        assert_eq!(vhost_store.get("k").unwrap(), b"v");
    }

    #[test]
    fn list_follows_continuation_tokens_and_keeps_byte_order() {
        let (bucket, s3) = store(Addressing::Path, 2);
        for name in ["d/a", "d/aa", "d/1", "d/10", "d/2", "e/x"] {
            s3.put(name, name.as_bytes()).unwrap();
        }
        assert_eq!(
            s3.list("d/").unwrap(),
            vec!["d/1", "d/10", "d/2", "d/a", "d/aa"]
        );
        // Five keys at two per page: three pages, the last of them not truncated.
        let lists: Vec<String> = bucket
            .requests()
            .into_iter()
            .filter(|r| r.contains("list-type"))
            .collect();
        assert_eq!(lists.len(), 3, "{lists:?}");
        assert!(lists[0].contains("prefix=d%2F"), "{}", lists[0]);
        assert!(
            lists[1].contains("continuation-token=after%3Ad%2F10"),
            "{}",
            lists[1]
        );
        assert_eq!(s3.list("").unwrap().len(), 6);
        assert_eq!(s3.list("nothing").unwrap(), Vec::<String>::new());
    }

    #[test]
    fn an_invalid_key_is_rejected_before_a_request_is_made() {
        let (bucket, s3) = store(Addressing::Path, 1000);
        assert!(matches!(s3.get("a//b"), Err(DataError::Store(_))));
        assert!(matches!(s3.put("../x", b"v"), Err(DataError::Store(_))));
        assert!(matches!(s3.list("/lead"), Err(DataError::Store(_))));
        assert!(bucket.requests().is_empty());
    }

    #[test]
    fn a_signer_that_fails_stops_the_request_before_the_transport_sees_it() {
        struct Refusing;
        impl Signer for Refusing {
            fn sign(&self, _: &mut Request) -> Result<(), DataError> {
                Err(DataError::Store("no keys".into()))
            }
        }
        let cfg = config(Addressing::Path);
        let bucket = Arc::new(MockBucket::new(&cfg, 1000));
        let transport: Arc<dyn Transport> = bucket.clone();
        let s3 = S3Store::new(cfg, transport, Arc::new(Refusing)).unwrap();
        let err = s3.put("k", b"v").unwrap_err().to_string();
        assert!(err.contains("no keys"), "{err}");
        // It fails before the request, so the bucket never saw one.
        assert!(bucket.requests().is_empty());
    }

    /// The mock refuses an unsigned request, which is what makes the signer seam load-bearing
    /// rather than decorative.
    #[test]
    fn an_unsigned_request_is_refused_and_the_error_document_is_mapped() {
        struct NoSigner;
        impl Signer for NoSigner {
            fn sign(&self, _: &mut Request) -> Result<(), DataError> {
                Ok(())
            }
        }
        let cfg = config(Addressing::Path);
        let bucket = Arc::new(MockBucket::new(&cfg, 1000));
        let transport: Arc<dyn Transport> = bucket.clone();
        let s3 = S3Store::new(cfg, transport, Arc::new(NoSigner)).unwrap();
        let err = s3.put("k", b"v").unwrap_err().to_string();
        assert!(err.contains("S3 403"), "{err}");
        assert!(err.contains("AccessDenied"), "{err}");
        assert!(err.contains("the request was not signed"), "{err}");
        assert_eq!(bucket.object_count(), 0);
    }

    #[test]
    fn without_the_http_feature_no_transport_is_shipped_and_the_error_names_the_url() {
        // Only a default build has no transport behind `from_config`; with `s3-http` this
        // would open a connection, and no test may do that to anything but a local listener.
        #[cfg(not(feature = "s3-http"))]
        {
            let from_config = S3Store::from_config(config(Addressing::Path)).unwrap();
            let err = from_config.get("k").unwrap_err().to_string();
            assert!(err.contains("`s3-http` feature"), "{err}");
        }

        let s3 = S3Store::new(
            config(Addressing::Path),
            Arc::new(UnimplementedTransport),
            Arc::new(StubSigner),
        )
        .unwrap();
        let err = s3.get("k").unwrap_err().to_string();
        assert!(err.contains("no S3 transport is compiled in"), "{err}");
        assert!(err.contains("GET http://s3.invalid:3900/mocap/k"), "{err}");
    }

    /// A truncated listing that cannot be continued must fail rather than return a short list
    /// or spin.
    #[test]
    fn a_broken_listing_is_an_error_not_a_short_list() {
        struct Canned(&'static str);
        impl Transport for Canned {
            fn send(&self, _: &Request) -> Result<Response, DataError> {
                Ok(Response {
                    status: 200,
                    headers: Vec::new(),
                    body: self.0.as_bytes().to_vec(),
                })
            }
        }
        let build = |body: &'static str| {
            S3Store::new(
                config(Addressing::Path),
                Arc::new(Canned(body)),
                Arc::new(StubSigner),
            )
            .unwrap()
        };
        let no_token =
            build("<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>");
        let err = no_token.list("x/").unwrap_err().to_string();
        assert!(err.contains("no NextContinuationToken"), "{err}");

        let same_token = build(
            "<ListBucketResult><IsTruncated>true</IsTruncated>\
             <NextContinuationToken>t</NextContinuationToken></ListBucketResult>",
        );
        let err = same_token.list("x/").unwrap_err().to_string();
        assert!(err.contains("repeated continuation token"), "{err}");
    }

    #[test]
    fn a_status_without_an_error_document_still_names_the_status() {
        struct Broken;
        impl Transport for Broken {
            fn send(&self, _: &Request) -> Result<Response, DataError> {
                Ok(Response {
                    status: 503,
                    headers: Vec::new(),
                    body: b"<html>not xml</html>".to_vec(),
                })
            }
        }
        let s3 = S3Store::new(
            config(Addressing::Path),
            Arc::new(Broken),
            Arc::new(StubSigner),
        )
        .unwrap();
        let err = s3.get("k").unwrap_err().to_string();
        assert!(err.contains("S3 503 on `k`"), "{err}");
        assert!(err.contains("no Code element"), "{err}");
    }

    #[test]
    fn config_is_validated_and_names_what_is_wrong() {
        assert!(S3Config::default().validate().is_err());
        let base = config(Addressing::Path);
        for (why, broken) in [
            (
                "no scheme",
                S3Config {
                    endpoint: "s3.invalid".into(),
                    ..base.clone()
                },
            ),
            (
                "ftp",
                S3Config {
                    endpoint: "ftp://s3.invalid".into(),
                    ..base.clone()
                },
            ),
            (
                "path",
                S3Config {
                    endpoint: "http://s3.invalid/sub".into(),
                    ..base.clone()
                },
            ),
            (
                "no host",
                S3Config {
                    endpoint: "http://".into(),
                    ..base.clone()
                },
            ),
            (
                "no bucket",
                S3Config {
                    bucket: String::new(),
                    ..base.clone()
                },
            ),
            (
                "slash in bucket",
                S3Config {
                    bucket: "a/b".into(),
                    ..base.clone()
                },
            ),
            (
                "no region",
                S3Config {
                    region: String::new(),
                    ..base.clone()
                },
            ),
            (
                "max_keys",
                S3Config {
                    max_keys: 0,
                    ..base.clone()
                },
            ),
            (
                "max_keys",
                S3Config {
                    max_keys: 1001,
                    ..base.clone()
                },
            ),
        ] {
            let e = broken.validate().unwrap_err().to_string();
            assert!(e.contains("invalid S3 config"), "{why}: {e}");
        }
        // A dotted bucket name is addressable by path and not by virtual host.
        let dotted = S3Config {
            bucket: "my.bucket".into(),
            ..base.clone()
        };
        assert!(dotted.validate().is_ok());
        assert!(
            S3Config {
                addressing: Addressing::VirtualHost,
                ..dotted
            }
            .validate()
            .is_err()
        );
        assert!(base.validate().is_ok());
    }

    #[test]
    fn credentials_resolve_from_the_configured_source() {
        let keys = SecretKeys {
            access_key_id: "AKIA".into(),
            secret_access_key: "s3cret".into(),
            session_token: None,
        };
        assert_eq!(
            Credentials::Static(keys.clone()).resolve().unwrap(),
            Some(keys)
        );
        assert_eq!(Credentials::Anonymous.resolve().unwrap(), None);
        // The environment source names the variable it wants rather than falling back.
        match std::env::var("AWS_ACCESS_KEY_ID") {
            Err(_) => {
                let e = Credentials::Environment.resolve().unwrap_err().to_string();
                assert!(e.contains("AWS_ACCESS_KEY_ID"), "{e}");
            }
            Ok(id) => {
                let got = Credentials::Environment.resolve();
                assert!(matches!(&got, Ok(Some(k)) if k.access_key_id == id) || got.is_err());
            }
        }
    }

    #[test]
    fn the_secret_and_the_session_token_never_appear_in_debug_output() {
        let config = S3Config {
            credentials: Credentials::Static(SecretKeys {
                access_key_id: "AKIDVISIBLE".into(),
                secret_access_key: "hunter2-secret".into(),
                session_token: Some("hunter2-token".into()),
            }),
            ..config(Addressing::Path)
        };
        let shown = format!("{config:?} {:#?}", config.credentials);
        assert!(shown.contains("AKIDVISIBLE"), "{shown}");
        assert!(shown.contains("<redacted>"), "{shown}");
        assert!(!shown.contains("hunter2"), "{shown}");
    }

    #[test]
    fn a_config_is_read_from_named_variables_and_refuses_a_missing_or_unknown_one() {
        let full = |name: &str| {
            Some(
                match name {
                    ENV_ENDPOINT => "https://s3.example.net:3900",
                    ENV_BUCKET => "mocap",
                    ENV_REGION => "garage",
                    ENV_ADDRESSING => "virtual-host",
                    ENV_CREDENTIALS => "anonymous",
                    ENV_MAX_KEYS => "250",
                    _ => return None,
                }
                .to_string(),
            )
        };
        assert_eq!(
            S3Config::from_lookup(full).unwrap(),
            S3Config {
                endpoint: "https://s3.example.net:3900".into(),
                bucket: "mocap".into(),
                region: "garage".into(),
                addressing: Addressing::VirtualHost,
                credentials: Credentials::Anonymous,
                max_keys: 250,
            }
        );
        // The two optional ones default; the credentials default is the environment source.
        let minimal = |name: &str| match name {
            ENV_CREDENTIALS | ENV_MAX_KEYS => None,
            ENV_ADDRESSING => Some("path".to_string()),
            other => full(other),
        };
        let config = S3Config::from_lookup(minimal).unwrap();
        assert_eq!(config.credentials, Credentials::Environment);
        assert_eq!(config.max_keys, 1000);
        assert_eq!(config.addressing, Addressing::Path);
        // Each required variable is named when it is missing, and nothing is guessed for it.
        for missing in [ENV_ENDPOINT, ENV_BUCKET, ENV_REGION, ENV_ADDRESSING] {
            let e = S3Config::from_lookup(|name| if name == missing { None } else { full(name) })
                .unwrap_err()
                .to_string();
            assert!(e.contains(missing), "{missing}: {e}");
        }
        for (name, value) in [
            (ENV_ADDRESSING, "vhost"),
            (ENV_CREDENTIALS, "static"),
            (ENV_MAX_KEYS, "many"),
            (ENV_MAX_KEYS, "0"),
            (ENV_ENDPOINT, "s3.example.net"),
        ] {
            let e = S3Config::from_lookup(|n| {
                if n == name {
                    Some(value.to_string())
                } else {
                    full(n)
                }
            })
            .unwrap_err()
            .to_string();
            assert!(e.contains("invalid S3 config"), "{name}={value}: {e}");
        }
    }

    #[test]
    fn head_reports_the_size_and_a_range_returns_the_bytes_that_exist() {
        let (_bucket, s3) = store(Addressing::Path, 1000);
        s3.put("d/blob", b"0123456789").unwrap();
        assert_eq!(s3.head("d/blob").unwrap(), 10);
        assert!(matches!(s3.head("d/absent"), Err(DataError::NotFound(_))));
        assert_eq!(s3.get_range("d/blob", 2, 3).unwrap(), b"234");
        assert_eq!(s3.get_range("d/blob", 0, 10).unwrap(), b"0123456789");
        // Past the end is clipped, as S3 clips it; starting past the end is S3's 416.
        assert_eq!(s3.get_range("d/blob", 8, 100).unwrap(), b"89");
        let err = s3.get_range("d/blob", 10, 1).unwrap_err().to_string();
        assert!(err.contains("S3 416"), "{err}");
        assert!(err.contains("InvalidRange"), "{err}");
        assert!(s3.get_range("d/blob", 0, 0).is_err(), "an empty range");
        assert!(s3.get_range("d/blob", u64::MAX, 2).is_err(), "overflow");
        assert!(matches!(
            s3.get_range("d/absent", 0, 1),
            Err(DataError::NotFound(_))
        ));
    }

    /// A service that ignores `Range` answers 200 with the whole object; returning that as
    /// the slice would be silent corruption.
    #[test]
    fn a_range_request_answered_with_the_whole_object_is_an_error() {
        struct Whole;
        impl Transport for Whole {
            fn send(&self, _: &Request) -> Result<Response, DataError> {
                Ok(Response {
                    status: 200,
                    headers: Vec::new(),
                    body: b"0123456789".to_vec(),
                })
            }
        }
        let s3 = S3Store::new(
            config(Addressing::Path),
            Arc::new(Whole),
            Arc::new(StubSigner),
        )
        .unwrap();
        let err = s3.get_range("k", 2, 3).unwrap_err().to_string();
        assert!(err.contains("Range header was ignored"), "{err}");
    }

    #[test]
    fn uri_encoding_round_trips_and_rejects_a_malformed_escape() {
        for s in [
            "",
            "plain",
            "a b/c",
            "ünïcødé-ß",
            "hash#?&=+%20",
            "a..b~-_.",
        ] {
            assert_eq!(percent_decode(&uri_encode(s, true)).unwrap(), s);
            assert_eq!(percent_decode(&uri_encode(s, false)).unwrap(), s);
        }
        assert_eq!(uri_encode("a/b", false), "a/b");
        assert_eq!(uri_encode("a/b", true), "a%2Fb");
        assert!(percent_decode("%2").is_err());
        assert!(percent_decode("%zz").is_err());
        assert!(percent_decode("%FF").is_err(), "not UTF-8");
    }

    #[test]
    fn the_canonical_query_is_sorted_and_encoded() {
        let request = Request {
            method: Method::Get,
            scheme: "https".into(),
            host: "h".into(),
            path: "/b".into(),
            query: vec![
                ("prefix".into(), "a/b c".into()),
                ("list-type".into(), "2".into()),
            ],
            headers: Vec::new(),
            body: Vec::new(),
        };
        assert_eq!(request.canonical_query(), "list-type=2&prefix=a%2Fb%20c");
        assert_eq!(request.url(), "https://h/b?list-type=2&prefix=a%2Fb%20c");
    }

    #[test]
    fn the_xml_scanner_reads_the_elements_it_claims_to() {
        let body = "<Error><Code>NoSuchKey</Code><Message>a &amp; b &lt;c&gt;</Message></Error>";
        assert_eq!(xml_text(body, "Code").as_deref(), Some("NoSuchKey"));
        assert_eq!(xml_text(body, "Message").as_deref(), Some("a & b <c>"));
        assert_eq!(xml_text(body, "Absent"), None);
        assert_eq!(
            xml_elements("<Key>a</Key><Key>b</Key>", "Key"),
            vec!["a", "b"]
        );
        // An unterminated element is dropped rather than read past.
        assert_eq!(xml_elements("<Key>a</Key><Key>b", "Key"), vec!["a"]);
    }
}
