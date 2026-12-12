//! Shared native Bevy `0.20.1` Vane Client runtime, UX Shell, and isolated host chrome.
//!
//! Renders natively on Linux (Vulkan + Wayland/X11) and Windows (DX12/Vulkan), with zero
//! `bevy_audio` and zero Proton/Wine dependencies. Integrates `oxijolt` double-precision
//! prediction, `leafwing-input-manager` actions, `lightyear 0.31` + `iroh 1.6` QUIC links,
//! `vane-audio` (Firewheel + Steam Audio), `vane-shader-guard`, and `bevy_egui` host UI.

pub mod cache_manager;
pub mod deep_link;
pub mod discover;
pub mod escape_drawer;
pub mod join_overlay;
pub mod main_menu;
pub mod quarantine_modal;
pub mod server_browser;
pub mod settings;
pub mod slice;
pub mod voidbreaker_hud;
pub mod voidbreaker_planet_lod;
pub mod voidbreaker_play;
pub mod voidbreaker_sector;
pub mod voidbreaker_universe;
pub mod watchdog;

pub use cache_manager::{CacheManagerState, CachedWorldItem};
pub use deep_link::{DeepLinkError, VANE_URI_SCHEME, VaneDeepLink};
pub use discover::DiscoverExperience;
pub use escape_drawer::{
    EscapeDrawerState, GuestInputGate, GuestUiLayerRegistry, HOST_OVERLAY_Z_BASE,
    HOST_TOP_CAMERA_ORDER, HostOverlayCamera,
};
pub use join_overlay::{JoinOverlayState, JoinStage};
pub use main_menu::{
    ClientShellMode, ClientShellState, MainMenuTab, NAV_RAIL_COLLAPSED_PX, NAV_RAIL_EXPANDED_PX,
    TOP_UTILITY_BAR_HEIGHT_PX, VaneClientUiPlugin,
};
pub use quarantine_modal::QuarantineModalState;
pub use server_browser::{ServerBrowserEntry, ServerTransportPath, StreamSourceBadge};
pub use settings::{ClientSettingsState, GiTierPreset, SettingsCategory};
pub use slice::{VaneClientConfig, parse_client_cli_args, run_vane_client};
pub use vane_fovea::{
    AngularConeScheduler, CameraAngularPredictor, FoveaBandwidthBudget, FoveaRuntimeState,
    FoveaZone, VaneFoveaPlugin, VaneVrsBackend,
};
pub use vane_gameplay_kit::{
    CombatRewindBuffer, GameplayKitHostCallbacks, GuestUiRegistry, VaneGameplayKitPlugin,
};
pub use vane_render::{
    CubeLut3d, GiLadderConfig, GiTier, HdrOutputMode, HdrPipelineState, NegotiatedSwapchain,
    VaneColorGradingConfig, VaneRenderPlugin, negotiate_hdr_swapchain,
};
pub use vane_terrain::{
    ActiveRagdollHandoff, ActiveRagdollMode, NavmeshTileRegistry, TerrainCell128, TerrainSplatCell,
    VaneTerrainPlugin,
};
pub use vane_voice_vrm::{
    VaneVoiceVrmPlugin, VoiceDatagram, VoiceFrameProcessor, VoicePacketCodec, VrmAvatarBinding,
};
pub use vane_volumetrics::{
    ActiveAtmosphereBinding, CloudTopology, FogPatch26670Status, LocalFroxelGrid, VaneCloudsConfig,
    VaneVolumetricsPlugin, VolumetricFogPatch26670Plugin,
};
pub use vane_voxel_gi::{
    AnisoMipLevel, GpuAtomicVoxelizer, GpuVoxelConeTracer, StaticVoxelBrickBlob, VaneVoxelGiPlugin,
    VoxelClipmapCascade, VoxelGiRuntimeState,
};
pub use voidbreaker_hud::render_voidbreaker_hud;
pub use voidbreaker_planet_lod::{PlanetLodManager, VanePlanetLodPlugin};
pub use voidbreaker_play::{VaneVoidbreakerPlayPlugin, VoidbreakerArenaState};
pub use voidbreaker_sector::{VanePlanetSectorPlugin, VoidbreakerSectorState};
pub use voidbreaker_universe::UniverseOrigin;
pub use watchdog::{DegradationTier, PerformanceWatchdog, VaneWatchdogPlugin, WatchdogConfig};
