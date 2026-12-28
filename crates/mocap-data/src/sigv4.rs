//! AWS Signature Version 4, as the [`Signer`] `S3Store` routes every request through.
//!
//! The arithmetic is the documented one and nothing else: a canonical request (method, encoded
//! path, sorted query, the signed headers, the payload hash), hashed into a string-to-sign
//! under a `date/region/service/aws4_request` scope, and signed with a key derived by four
//! chained HMACs from the secret. SHA-256 and HMAC-SHA256 come from the RustCrypto `sha2` and
//! `hmac` crates (`DEC-26`: the primitives are not hand-rolled); what is written here is the
//! canonicalisation and the calendar arithmetic for the timestamp.
//!
//! **What this is checked against.** The four worked examples in the S3 API reference's
//! "Authenticating Requests: Using the Authorization Header" (GET object with a `Range`, PUT
//! object, GET bucket lifecycle, list objects), the `get-vanilla` case of AWS's SigV4 test
//! suite, and the signing-key derivation example from the SigV4 documentation: each published
//! signature is reproduced exactly. **What it is not checked against** is any service: no
//! request signed here has ever been sent to one. The session-token path has no published
//! vector reproduced here; it is covered only by this repository's own verifier.

use crate::DataError;
use crate::s3::{Credentials, Request, S3Config, SecretKeys, Signer};
use hmac::{Hmac, Mac};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// The `x-amz-content-sha256` value that tells S3 the body is not covered by the signature.
pub const UNSIGNED_PAYLOAD: &str = "UNSIGNED-PAYLOAD";

/// Headers that are sent but never signed: the HTTP client owns them and may set or rewrite
/// them after signing, and a proxy may too. Everything else in the request is signed.
const UNSIGNED_HEADERS: [&str; 8] = [
    "accept",
    "accept-encoding",
    "authorization",
    "connection",
    "content-length",
    "expect",
    "transfer-encoding",
    "user-agent",
];

/// Whether the body is covered by the signature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PayloadSigning {
    /// `x-amz-content-sha256` is the SHA-256 of the body, so the service rejects a body that
    /// was altered or truncated in transit. Costs one hash of every uploaded object.
    #[default]
    Signed,
    /// `x-amz-content-sha256: UNSIGNED-PAYLOAD`. The headers are still signed. AWS accepts
    /// this only over HTTPS, and whether a given S3-compatible service accepts it at all is
    /// not known here.
    Unsigned,
}

type Clock = Arc<dyn Fn() -> SystemTime + Send + Sync>;

/// The SigV4 signer for one bucket's region and credentials.
///
/// Credentials are resolved on every request, so an environment source picks up a rotated
/// key without a restart, and a request under [`Credentials::Anonymous`] is left unsigned.
#[derive(Clone)]
pub struct SigV4 {
    region: String,
    service: String,
    credentials: Credentials,
    payload: PayloadSigning,
    clock: Clock,
}

impl std::fmt::Debug for SigV4 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `Credentials`' own `Debug` redacts the secret and the session token.
        f.debug_struct("SigV4")
            .field("region", &self.region)
            .field("service", &self.service)
            .field("credentials", &self.credentials)
            .field("payload", &self.payload)
            .finish_non_exhaustive()
    }
}

impl SigV4 {
    /// A signer for `config`'s region and credentials, for the `s3` service, with a signed
    /// payload and the system clock.
    pub fn new(config: &S3Config) -> SigV4 {
        SigV4 {
            region: config.region.clone(),
            service: "s3".into(),
            credentials: config.credentials.clone(),
            payload: PayloadSigning::default(),
            clock: Arc::new(SystemTime::now),
        }
    }

    pub fn with_payload(mut self, payload: PayloadSigning) -> SigV4 {
        self.payload = payload;
        self
    }

    /// Replace the clock. A signature is only valid near the time it names (S3 allows fifteen
    /// minutes of skew), so this exists for reproducing published vectors, not for production.
    pub fn with_clock(mut self, clock: impl Fn() -> SystemTime + Send + Sync + 'static) -> SigV4 {
        self.clock = Arc::new(clock);
        self
    }
}

impl Signer for SigV4 {
    fn sign(&self, request: &mut Request) -> Result<(), DataError> {
        let Some(keys) = self.credentials.resolve()? else {
            return Ok(());
        };
        let amz_date = amz_date((self.clock)())?;
        let payload_hash = match self.payload {
            PayloadSigning::Signed => hex(&Sha256::digest(&request.body)),
            PayloadSigning::Unsigned => UNSIGNED_PAYLOAD.to_string(),
        };
        // Signing twice must not leave two of anything.
        request.headers.retain(|(name, _)| {
            ![
                "authorization",
                "x-amz-date",
                "x-amz-content-sha256",
                "x-amz-security-token",
            ]
            .iter()
            .any(|owned| name.eq_ignore_ascii_case(owned))
        });
        request
            .headers
            .push(("x-amz-content-sha256".into(), payload_hash.clone()));
        request
            .headers
            .push(("x-amz-date".into(), amz_date.clone()));
        if let Some(token) = &keys.session_token {
            request
                .headers
                .push(("x-amz-security-token".into(), token.clone()));
        }
        let authorization = authorization(
            &keys,
            &self.region,
            &self.service,
            &amz_date,
            request,
            &payload_hash,
        )?;
        request
            .headers
            .push(("authorization".into(), authorization));
        Ok(())
    }
}

/// The `Authorization` header value for `request` as it stands: every header it carries is
/// signed except [`UNSIGNED_HEADERS`], and `payload_hash` is used as given.
///
/// This is the whole of SigV4 and it reads no clock, no environment and no configuration,
/// which is what lets the published vectors be reproduced through it.
pub fn authorization(
    keys: &SecretKeys,
    region: &str,
    service: &str,
    amz_date: &str,
    request: &Request,
    payload_hash: &str,
) -> Result<String, DataError> {
    let date = amz_date.get(..8).ok_or_else(|| {
        DataError::Store(format!(
            "SigV4 timestamp `{amz_date}` is not YYYYMMDDTHHMMSSZ"
        ))
    })?;
    let (canonical_headers, signed_headers) = canonical_headers(request);
    if !signed_headers.split(';').any(|name| name == "host") {
        return Err(DataError::Store(
            "SigV4 needs a `host` header on the request to sign".into(),
        ));
    }
    let path = if request.path.is_empty() {
        "/"
    } else {
        request.path.as_str()
    };
    let canonical_request = format!(
        "{}\n{path}\n{}\n{canonical_headers}\n{signed_headers}\n{payload_hash}",
        request.method.as_str(),
        request.canonical_query(),
    );
    let scope = format!("{date}/{region}/{service}/aws4_request");
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}",
        hex(&Sha256::digest(canonical_request.as_bytes()))
    );
    let key = signing_key(&keys.secret_access_key, date, region, service);
    let signature = hex(&hmac(&key, string_to_sign.as_bytes()));
    Ok(format!(
        "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, \
         Signature={signature}",
        keys.access_key_id
    ))
}

/// `(canonical headers block, signed-header list)`: names lowercased and sorted, values
/// trimmed with inner runs of spaces collapsed, repeated names joined with a comma.
fn canonical_headers(request: &Request) -> (String, String) {
    let mut headers: Vec<(String, String)> = Vec::new();
    for (name, value) in &request.headers {
        let name = name.to_ascii_lowercase();
        if UNSIGNED_HEADERS.contains(&name.as_str()) {
            continue;
        }
        let value = value.split_whitespace().collect::<Vec<_>>().join(" ");
        match headers.iter_mut().find(|(n, _)| *n == name) {
            Some((_, existing)) => {
                existing.push(',');
                existing.push_str(&value);
            }
            None => headers.push((name, value)),
        }
    }
    headers.sort();
    let block: String = headers
        .iter()
        .map(|(name, value)| format!("{name}:{value}\n"))
        .collect();
    let names = headers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join(";");
    (block, names)
}

fn hmac(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("HMAC accepts a key of any length");
    mac.update(data);
    mac.finalize().into_bytes().into()
}

/// `HMAC(HMAC(HMAC(HMAC("AWS4" + secret, date), region), service), "aws4_request")`.
fn signing_key(secret: &str, date: &str, region: &str, service: &str) -> [u8; 32] {
    let k_date = hmac(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let k_region = hmac(&k_date, region.as_bytes());
    let k_service = hmac(&k_region, service.as_bytes());
    hmac(&k_service, b"aws4_request")
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `YYYYMMDDTHHMMSSZ` in UTC. The date part is the proleptic-Gregorian civil date of the day
/// count since 1970-01-01; there is no time-zone or leap-second handling because SigV4 has
/// none.
fn amz_date(time: SystemTime) -> Result<String, DataError> {
    let secs = time
        .duration_since(UNIX_EPOCH)
        .map_err(|_| DataError::Store("the system clock is before 1970; cannot sign".into()))?
        .as_secs();
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Days-to-civil over 400-year eras, with the year starting in March so the leap day is
    // the last day of the year.
    let z = days + 719_468;
    let (era, day_of_era) = (z / 146_097, z % 146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    Ok(format!(
        "{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conformance::assert_object_store;
    use crate::s3::{Addressing, Method, S3Store, Transport, mock};
    use std::time::Duration;

    /// The example credentials of the S3 API reference. They are documentation material, are
    /// published by AWS for exactly this purpose, and open nothing.
    fn documented_keys() -> SecretKeys {
        SecretKeys {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            session_token: None,
        }
    }

    /// The signer the S3 reference's examples assume: `us-east-1`, and the clock stopped at
    /// 2013-05-24T00:00:00Z.
    fn documented_signer() -> SigV4 {
        let config = S3Config {
            endpoint: "https://s3.amazonaws.com".into(),
            bucket: "examplebucket".into(),
            region: "us-east-1".into(),
            addressing: Addressing::VirtualHost,
            credentials: Credentials::Static(documented_keys()),
            max_keys: 1000,
        };
        SigV4::new(&config).with_clock(|| UNIX_EPOCH + Duration::from_secs(1_369_353_600))
    }

    fn documented_request(
        method: Method,
        path: &str,
        query: &[(&str, &str)],
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Request {
        let mut all = vec![(
            "host".to_string(),
            "examplebucket.s3.amazonaws.com".to_string(),
        )];
        all.extend(headers.iter().map(|(k, v)| (k.to_string(), v.to_string())));
        Request {
            method,
            scheme: "https".into(),
            host: "examplebucket.s3.amazonaws.com".into(),
            path: path.into(),
            query: query
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            headers: all,
            body: body.to_vec(),
        }
    }

    const EMPTY_SHA256: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    #[test]
    fn the_documented_get_object_example_is_reproduced_exactly() {
        let mut request = documented_request(
            Method::Get,
            "/test.txt",
            &[],
            &[("range", "bytes=0-9")],
            b"",
        );
        documented_signer().sign(&mut request).unwrap();
        assert_eq!(request.header("x-amz-date"), Some("20130524T000000Z"));
        assert_eq!(request.header("x-amz-content-sha256"), Some(EMPTY_SHA256));
        assert_eq!(
            request.header("authorization"),
            Some(
                "AWS4-HMAC-SHA256 \
                 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, \
                 SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, \
                 Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
            )
        );
    }

    /// The PUT example signs a body, a header that is not `x-amz-*` (`date`), one that is, and
    /// a key whose `$` is percent-encoded in the path.
    #[test]
    fn the_documented_put_object_example_is_reproduced_exactly() {
        let mut request = documented_request(
            Method::Put,
            "/test%24file.text",
            &[],
            &[
                ("date", "Fri, 24 May 2013 00:00:00 GMT"),
                ("x-amz-storage-class", "REDUCED_REDUNDANCY"),
            ],
            b"Welcome to Amazon S3.",
        );
        documented_signer().sign(&mut request).unwrap();
        assert_eq!(
            request.header("x-amz-content-sha256"),
            Some("44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072")
        );
        let authorization = request.header("authorization").unwrap();
        assert!(
            authorization.contains(
                "SignedHeaders=date;host;x-amz-content-sha256;x-amz-date;x-amz-storage-class, "
            ),
            "{authorization}"
        );
        assert!(
            authorization.ends_with(
                "Signature=98ad721746da40c64f1a55b78f14c238d841ea1380cd77a1b5971af0ece108bd"
            ),
            "{authorization}"
        );
    }

    /// A query parameter with no value (`?lifecycle`) is `lifecycle=` in the canonical request.
    #[test]
    fn the_documented_get_bucket_lifecycle_example_is_reproduced_exactly() {
        let mut request = documented_request(Method::Get, "/", &[("lifecycle", "")], &[], b"");
        documented_signer().sign(&mut request).unwrap();
        let authorization = request.header("authorization").unwrap();
        assert!(
            authorization.ends_with(
                "SignedHeaders=host;x-amz-content-sha256;x-amz-date, \
                 Signature=fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"
            ),
            "{authorization}"
        );
    }

    /// The query pairs are given out of order, so this also checks that they are sorted.
    #[test]
    fn the_documented_list_objects_example_is_reproduced_exactly() {
        let mut request = documented_request(
            Method::Get,
            "/",
            &[("prefix", "J"), ("max-keys", "2")],
            &[],
            b"",
        );
        documented_signer().sign(&mut request).unwrap();
        let authorization = request.header("authorization").unwrap();
        assert!(
            authorization.ends_with(
                "SignedHeaders=host;x-amz-content-sha256;x-amz-date, \
                 Signature=34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"
            ),
            "{authorization}"
        );
    }

    /// `get-vanilla` from AWS's SigV4 test suite: another service name, another date, and no
    /// `x-amz-content-sha256` header, so it goes through [`authorization`] directly.
    #[test]
    fn the_get_vanilla_case_of_the_sigv4_test_suite_is_reproduced_exactly() {
        let keys = SecretKeys {
            access_key_id: "AKIDEXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".into(),
            session_token: None,
        };
        let request = Request {
            method: Method::Get,
            scheme: "https".into(),
            host: "example.amazonaws.com".into(),
            path: "/".into(),
            query: Vec::new(),
            headers: vec![
                ("Host".into(), "example.amazonaws.com".into()),
                ("X-Amz-Date".into(), "20150830T123600Z".into()),
            ],
            body: Vec::new(),
        };
        assert_eq!(
            authorization(
                &keys,
                "us-east-1",
                "service",
                "20150830T123600Z",
                &request,
                EMPTY_SHA256
            )
            .unwrap(),
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, \
             SignedHeaders=host;x-amz-date, \
             Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
        );
    }

    #[test]
    fn the_documented_signing_key_derivation_example_is_reproduced_exactly() {
        let key = signing_key(
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            "20120215",
            "us-east-1",
            "iam",
        );
        assert_eq!(
            hex(&key),
            "f4780e2d9f65fa895f9c67b32ce1baf0b0d8a43505a000a1a9e090d414db404d"
        );
    }

    #[test]
    fn the_timestamp_is_the_utc_civil_date_across_leap_days_and_year_ends() {
        for (secs, want) in [
            (0, "19700101T000000Z"),
            (951_782_399, "20000228T235959Z"),
            (951_782_400, "20000229T000000Z"),
            (951_868_800, "20000301T000000Z"),
            (1_369_353_600, "20130524T000000Z"),
            (1_440_938_160, "20150830T123600Z"),
            (1_709_251_199, "20240229T235959Z"),
            (1_735_689_599, "20241231T235959Z"),
            (1_735_689_600, "20250101T000000Z"),
            (4_107_542_400, "21000301T000000Z"),
        ] {
            assert_eq!(
                amz_date(UNIX_EPOCH + Duration::from_secs(secs)).unwrap(),
                want
            );
        }
        assert!(amz_date(UNIX_EPOCH - Duration::from_secs(1)).is_err());
    }

    #[test]
    fn header_values_are_trimmed_and_collapsed_and_client_owned_headers_are_not_signed() {
        let request = documented_request(
            Method::Get,
            "/k",
            &[],
            &[
                ("X-Amz-Meta-Note", "  two   spaces\tand a tab  "),
                ("content-length", "0"),
                ("User-Agent", "anything"),
                ("x-amz-meta-list", "a"),
                ("X-Amz-Meta-List", "b"),
            ],
            b"",
        );
        let (block, names) = canonical_headers(&request);
        assert_eq!(
            block,
            "host:examplebucket.s3.amazonaws.com\nx-amz-meta-list:a,b\n\
             x-amz-meta-note:two spaces and a tab\n"
        );
        assert_eq!(names, "host;x-amz-meta-list;x-amz-meta-note");
    }

    /// No published vector is reproduced for a session token, so what is asserted here is
    /// structure: the header is sent, it is signed, and it changes the signature.
    #[test]
    fn a_session_token_is_sent_signed_and_changes_the_signature() {
        let sign_with = |token: Option<&str>| {
            let mut signer = documented_signer();
            signer.credentials = Credentials::Static(SecretKeys {
                session_token: token.map(str::to_string),
                ..documented_keys()
            });
            let mut request = documented_request(Method::Get, "/test.txt", &[], &[], b"");
            signer.sign(&mut request).unwrap();
            request
        };
        let plain = sign_with(None);
        let with_token = sign_with(Some("TOKEN/+=example"));
        assert_eq!(plain.header("x-amz-security-token"), None);
        assert_eq!(
            with_token.header("x-amz-security-token"),
            Some("TOKEN/+=example")
        );
        let authorization = with_token.header("authorization").unwrap();
        assert!(
            authorization.contains(
                "SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-security-token, "
            ),
            "{authorization}"
        );
        let signature = |r: &Request| {
            let a = r.header("authorization").unwrap();
            a[a.rfind('=').unwrap() + 1..].to_string()
        };
        assert_ne!(signature(&plain), signature(&with_token));
        // The token is a header, not part of the Authorization value.
        assert!(!authorization.contains("TOKEN"), "{authorization}");
    }

    #[test]
    fn an_unsigned_payload_is_declared_in_the_header_and_in_the_signature() {
        let mut signed = documented_request(Method::Put, "/k", &[], &[], b"body");
        let mut unsigned = signed.clone();
        documented_signer().sign(&mut signed).unwrap();
        documented_signer()
            .with_payload(PayloadSigning::Unsigned)
            .sign(&mut unsigned)
            .unwrap();
        assert_eq!(
            unsigned.header("x-amz-content-sha256"),
            Some(UNSIGNED_PAYLOAD)
        );
        assert_ne!(
            signed.header("authorization"),
            unsigned.header("authorization")
        );
    }

    #[test]
    fn signing_twice_replaces_the_signature_headers_rather_than_repeating_them() {
        let mut request = documented_request(Method::Get, "/test.txt", &[], &[], b"");
        let signer = documented_signer();
        signer.sign(&mut request).unwrap();
        let once = request.clone();
        signer.sign(&mut request).unwrap();
        assert_eq!(request.headers, once.headers);
        assert_eq!(request.headers.len(), 4);
    }

    #[test]
    fn anonymous_credentials_leave_the_request_unsigned() {
        let mut signer = documented_signer();
        signer.credentials = Credentials::Anonymous;
        let mut request = documented_request(Method::Get, "/test.txt", &[], &[], b"");
        signer.sign(&mut request).unwrap();
        assert_eq!(request.headers.len(), 1, "{:?}", request.headers);
    }

    #[test]
    fn a_request_without_a_host_header_is_refused_rather_than_signed() {
        let mut request = documented_request(Method::Get, "/test.txt", &[], &[], b"");
        request.headers.clear();
        let err = documented_signer().sign(&mut request).unwrap_err();
        assert!(err.to_string().contains("`host` header"), "{err}");
    }

    #[test]
    fn neither_the_signer_nor_the_signed_request_shows_the_secret() {
        let signer = documented_signer();
        let mut request = documented_request(Method::Put, "/k", &[], &[], b"v");
        signer.sign(&mut request).unwrap();
        let shown = format!("{signer:?} {request:?}");
        assert!(shown.contains("AKIAIOSFODNN7EXAMPLE"), "{shown}");
        assert!(!shown.contains("wJalrXUtnFEMI"), "{shown}");
    }

    /// The default build's end-to-end statement: `S3Store` with the real signer still conforms
    /// over the mock, under both payload modes. The mock checks only that an `authorization`
    /// header is present, so this says the signer fits the seam, not that it signs correctly —
    /// the vectors above say that.
    #[test]
    fn s3_store_with_the_real_signer_conforms_over_the_mock() {
        for payload in [PayloadSigning::Signed, PayloadSigning::Unsigned] {
            let config = S3Config {
                credentials: Credentials::Static(documented_keys()),
                ..mock::config(Addressing::Path)
            };
            let bucket = Arc::new(mock::MockBucket::new(&config, 2));
            let transport: Arc<dyn Transport> = bucket.clone();
            let signer = SigV4::new(&config).with_payload(payload);
            let s3 = S3Store::new(config, transport, Arc::new(signer)).unwrap();
            assert_object_store(&s3, "scratch/conformance");
        }
    }
}
