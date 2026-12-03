//! Pre-1.0 abstraction seams enforcing clean portability between native desktop binaries
//! (Windows/Linux) and post-1.0 WebGPU browser builds.

pub mod asset_provider;
pub mod audio_io;
pub mod cache;
pub mod transport;
pub mod vrs;
pub mod wasm_host;

pub use asset_provider::{AssetProvider, AssetProviderError, ByteRange};
pub use audio_io::{AudioIo, AudioIoError, AudioStreamConfig};
pub use cache::{AotCacheKey, CacheError, CacheStats, CacheStore};
pub use transport::{PeerEndpointId, Transport, TransportChannel, TransportError, TransportStats};
pub use vrs::{ShadingRate, VrsBackend, VrsCapabilities};
pub use wasm_host::{GuestRole, WasmHost, WasmHostError};
