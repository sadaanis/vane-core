//! Shared native Bevy `0.20.1` Vane Client runtime (Phase 4 Vertical Slice).
//!
//! Renders natively on Linux (Vulkan + Wayland/X11) and Windows (DX12/Vulkan), with zero
//! `bevy_audio` and zero Proton/Wine dependencies. Synchronizes `oxijolt` double-precision
//! prediction, `leafwing-input-manager` actions, and `lightyear 0.31` + `iroh 1.6` QUIC links.

pub mod slice;
pub mod watchdog;

pub use slice::{VaneClientConfig, parse_client_cli_args, run_vane_client};
pub use watchdog::{DegradationTier, PerformanceWatchdog, VaneWatchdogPlugin, WatchdogConfig};
