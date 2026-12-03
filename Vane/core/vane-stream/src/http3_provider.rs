//! Native **HTTP/3 (QUIC)** content-addressed asset mirror provider built directly on
//! `h3 0.0.8` + `h3-quinn 0.0.10` + `quinn 0.11.12` (zero unstable cfg flags), with automatic
//! seamless fallback to `reqwest 0.13.5` (HTTP/2 / HTTP/1.1) when UDP/443 or HTTP/3 is unavailable.
//!
//! Fetches immutable blobs and `.ktx2` byte ranges from `mirror_urls`
//! (e.g. `https://vane.sadaani.com/cas/<blake3_hash>`) and enforces strict local BLAKE3
//! cryptographic verification on every full-blob fetch.

use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::Arc;
use std::time::Duration;

use bytes::Buf;
use http::{Request, StatusCode, Uri};
use quinn::crypto::rustls::QuicClientConfig;
use rustls::pki_types::CertificateDer;
use tokio::runtime::Runtime;
use vane_protocol::{AssetHash, StreamingPriority};
use vane_traits::{AssetProvider, AssetProviderError, ByteRange};

/// Default official Project Vane HTTP/3 R2/CAS mirror prefix.
pub const OFFICIAL_CAS_MIRROR_BASE: &str = "https://vane.sadaani.com/cas";

/// Configuration for [`Http3MirrorProvider`].
#[derive(Debug, Clone)]
pub struct Http3MirrorConfig {
    /// Ordered list of mirror base URLs (tried in order; e.g. `https://vane.sadaani.com/cas`).
    pub mirror_urls: Vec<String>,
    /// Attempt native HTTP/3 (QUIC) via `h3` + `h3-quinn` + `quinn` before HTTP/2 fallback.
    pub prefer_http3: bool,
    /// Per-request network timeout.
    pub timeout: Duration,
    /// Optional extra root CA certificates (used for local TLS/QUIC integration tests).
    pub extra_root_certs_der: Vec<Vec<u8>>,
}

impl Http3MirrorConfig {
    /// Creates a mirror configuration pointing at a single base URL (e.g.
    /// `https://vane.sadaani.com/cas`).
    pub fn single(base_url: impl Into<String>) -> Self {
        Self {
            mirror_urls: vec![base_url.into()],
            prefer_http3: true,
            timeout: Duration::from_secs(10),
            extra_root_certs_der: Vec::new(),
        }
    }
}

impl Default for Http3MirrorConfig {
    fn default() -> Self {
        Self::single(OFFICIAL_CAS_MIRROR_BASE)
    }
}

/// Native HTTP/3 + HTTP/2 fallback content-addressed mirror provider implementing
/// [`vane_traits::AssetProvider`].
pub struct Http3MirrorProvider {
    config: Http3MirrorConfig,
    runtime: Arc<Runtime>,
    reqwest_client: reqwest::Client,
}

impl std::fmt::Debug for Http3MirrorProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Http3MirrorProvider")
            .field("mirror_urls", &self.config.mirror_urls)
            .field("prefer_http3", &self.config.prefer_http3)
            .finish_non_exhaustive()
    }
}

impl Http3MirrorProvider {
    /// Constructs an [`Http3MirrorProvider`] with a dedicated Tokio worker runtime and configured
    /// HTTP/3 + HTTP/2 TLS trust store.
    ///
    /// # Errors
    /// Returns [`AssetProviderError::Network`] if the runtime or HTTP client fails to initialize.
    pub fn new(config: Http3MirrorConfig) -> Result<Self, AssetProviderError> {
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .thread_name("vane-http3-mirror")
                .build()
                .map_err(|e| AssetProviderError::Network(format!("create tokio runtime: {e}")))?,
        );

        let mut builder = reqwest::Client::builder()
            .timeout(config.timeout)
            .user_agent("ProjectVane/0.2.0-alpha.3");
        for der in &config.extra_root_certs_der {
            let cert = reqwest::Certificate::from_der(der)
                .map_err(|e| AssetProviderError::Network(format!("parse custom root cert: {e}")))?;
            builder = builder.add_root_certificate(cert);
        }
        let reqwest_client = builder
            .build()
            .map_err(|e| AssetProviderError::Network(format!("build reqwest client: {e}")))?;

        Ok(Self {
            config,
            runtime,
            reqwest_client,
        })
    }

    /// Formats the canonical CAS URL `<base>/<blake3_hex>` for `hash`.
    pub fn blob_url(base_url: &str, hash: AssetHash) -> String {
        format!("{}/{hash}", base_url.trim_end_matches('/'))
    }

    fn fetch_from_mirrors(
        &self,
        hash: AssetHash,
        range: Option<ByteRange>,
    ) -> Result<Vec<u8>, AssetProviderError> {
        if self.config.mirror_urls.is_empty() {
            return Err(AssetProviderError::NotFound(hash));
        }

        let mut last_err = AssetProviderError::NotFound(hash);
        for base in &self.config.mirror_urls {
            let url = Self::blob_url(base, hash);
            match self.fetch_single_url(&url, hash, range) {
                Ok(bytes) => return Ok(bytes),
                Err(err) => {
                    tracing::debug!(url = %url, error = %err, "mirror attempt failed");
                    last_err = err;
                }
            }
        }
        Err(last_err)
    }

    fn fetch_single_url(
        &self,
        url: &str,
        hash: AssetHash,
        range: Option<ByteRange>,
    ) -> Result<Vec<u8>, AssetProviderError> {
        let range_header = range.map(|r| {
            let end_inclusive = r.start.saturating_add(r.len).saturating_sub(1);
            format!("bytes={}-{end_inclusive}", r.start)
        });

        let prefer_h3 = self.config.prefer_http3 && url.starts_with("https://");
        let timeout = self.config.timeout;
        let extra_certs = self.config.extra_root_certs_der.clone();
        let reqwest_client = self.reqwest_client.clone();
        let url_owned = url.to_owned();

        let bytes = self.runtime.block_on(async move {
            if prefer_h3 {
                match tokio::time::timeout(
                    timeout,
                    fetch_over_h3_quinn(&url_owned, range_header.as_deref(), &extra_certs),
                )
                .await
                {
                    Ok(Ok(data)) => return Ok(data),
                    Ok(Err(err)) => {
                        tracing::debug!(url = %url_owned, error = %err, "HTTP/3 unavailable; falling back to HTTP/2");
                    }
                    Err(_) => {
                        tracing::debug!(url = %url_owned, "HTTP/3 timed out; falling back to HTTP/2");
                    }
                }
            }

            let mut req = reqwest_client.get(&url_owned);
            if let Some(rh) = range_header {
                req = req.header(reqwest::header::RANGE, rh);
            }
            let resp = req
                .send()
                .await
                .map_err(|e| AssetProviderError::Network(format!("http fetch {url_owned}: {e}")))?;

            let status = resp.status();
            if status == StatusCode::NOT_FOUND {
                return Err(AssetProviderError::NotFound(hash));
            }
            if !status.is_success() {
                return Err(AssetProviderError::Network(format!(
                    "mirror {url_owned} returned HTTP {status}"
                )));
            }
            let body = resp
                .bytes()
                .await
                .map_err(|e| AssetProviderError::Network(format!("read http body: {e}")))?;
            Ok(body.to_vec())
        })?;

        if let Some(r) = range {
            let expected_len = usize::try_from(r.len).unwrap_or(usize::MAX);
            if bytes.len() != expected_len {
                // If an origin ignored `Range` and returned the whole blob, slice safely after
                // verifying full BLAKE3 integrity!
                if hash.verify_bytes(&bytes) {
                    let start = usize::try_from(r.start).unwrap_or(usize::MAX);
                    let end = start.saturating_add(expected_len);
                    return bytes.get(start..end).map(<[u8]>::to_vec).ok_or_else(|| {
                        AssetProviderError::Network("range slice out of bounds".to_owned())
                    });
                }
                return Err(AssetProviderError::Network(format!(
                    "expected {expected_len} range bytes, got {}",
                    bytes.len()
                )));
            }
        } else if !hash.verify_bytes(&bytes) {
            // Mandatory local BLAKE3 verification: reject any corrupted or tampered mirror response!
            return Err(AssetProviderError::CorruptPayload(hash));
        }

        Ok(bytes)
    }
}

impl AssetProvider for Http3MirrorProvider {
    fn source_label(&self) -> &'static str {
        "R2 Mirror"
    }

    fn fetch_blob(
        &self,
        hash: AssetHash,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        self.fetch_from_mirrors(hash, None)
    }

    fn fetch_range(
        &self,
        hash: AssetHash,
        range: ByteRange,
        _priority: StreamingPriority,
    ) -> Result<Vec<u8>, AssetProviderError> {
        self.fetch_from_mirrors(hash, Some(range))
    }
}

/// Performs a native HTTP/3 GET request over QUIC using `quinn 0.11` + `h3-quinn 0.0.10` + `h3 0.0.8`.
async fn fetch_over_h3_quinn(
    url: &str,
    range_header: Option<&str>,
    extra_root_certs_der: &[Vec<u8>],
) -> Result<Vec<u8>, String> {
    let uri: Uri = url.parse().map_err(|e| format!("invalid uri: {e}"))?;
    let host = uri
        .host()
        .ok_or_else(|| "missing host in mirror uri".to_owned())?;
    let port = uri.port_u16().unwrap_or(443);

    let remote_addr: SocketAddr = format!("{host}:{port}")
        .to_socket_addrs()
        .map_err(|e| format!("resolve {host}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("no socket address resolved for {host}:{port}"))?;

    let mut roots = rustls::RootCertStore::empty();
    for der in extra_root_certs_der {
        roots
            .add(CertificateDer::from(der.clone()))
            .map_err(|e| format!("add root cert: {e}"))?;
    }

    let mut tls_config = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| format!("tls versions: {e}"))?
    .with_root_certificates(roots)
    .with_no_client_auth();
    tls_config.alpn_protocols = vec![b"h3".to_vec()];

    let quic_crypto = QuicClientConfig::try_from(tls_config)
        .map_err(|e| format!("build quic tls config: {e}"))?;
    let client_config = quinn::ClientConfig::new(Arc::new(quic_crypto));

    let bind_addr: SocketAddr = if remote_addr.is_ipv4() {
        "0.0.0.0:0"
            .parse()
            .map_err(|e| format!("parse v4 bind: {e}"))?
    } else {
        "[::]:0"
            .parse()
            .map_err(|e| format!("parse v6 bind: {e}"))?
    };

    let mut endpoint =
        quinn::Endpoint::client(bind_addr).map_err(|e| format!("quinn client: {e}"))?;
    endpoint.set_default_client_config(client_config);

    let conn = endpoint
        .connect(remote_addr, host)
        .map_err(|e| format!("quinn connect: {e}"))?
        .await
        .map_err(|e| format!("quinn handshake: {e}"))?;

    let h3_conn = h3_quinn::Connection::new(conn);
    let (mut driver, mut send_request) = h3::client::new(h3_conn)
        .await
        .map_err(|e| format!("h3 client handshake: {e}"))?;

    let driver_task = tokio::spawn(async move {
        let _ = std::future::poll_fn(|cx| driver.poll_close(cx)).await;
    });

    let mut req_builder = Request::builder().method("GET").uri(uri);
    if let Some(rh) = range_header {
        req_builder = req_builder.header("range", rh);
    }
    let request = req_builder
        .body(())
        .map_err(|e| format!("build h3 request: {e}"))?;

    let mut stream = send_request
        .send_request(request)
        .await
        .map_err(|e| format!("h3 send_request: {e}"))?;
    stream
        .finish()
        .await
        .map_err(|e| format!("h3 finish request: {e}"))?;

    let resp = stream
        .recv_response()
        .await
        .map_err(|e| format!("h3 recv_response: {e}"))?;
    if !resp.status().is_success() {
        driver_task.abort();
        endpoint.close(0_u32.into(), b"done");
        return Err(format!("h3 HTTP status {}", resp.status()));
    }

    let mut out = Vec::new();
    while let Some(mut chunk) = stream
        .recv_data()
        .await
        .map_err(|e| format!("h3 recv_data: {e}"))?
    {
        out.extend_from_slice(chunk.chunk());
        chunk.advance(chunk.remaining());
    }

    driver_task.abort();
    endpoint.close(0_u32.into(), b"done");
    Ok(out)
}
