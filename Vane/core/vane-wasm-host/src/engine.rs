//! Deterministic Wasmtime 51.0+ Engine builder, Cranelift AOT `.cwasm` compilation, and
//! validated AOT deserialization.

use std::sync::Arc;

use vane_traits::WasmHostError;
use wasmtime::component::Component;
use wasmtime::{Config, Engine, OptLevel, Strategy};

use crate::epoch::EpochTicker;

/// Compiler selection policy enforcing Cranelift AOT in production and gating fast dev tiers
/// strictly to local Vane VANTAGE Studio hot-reload sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilerTier {
    /// Production tier: Cranelift with speed optimizations and NaN canonicalization.
    ProductionCranelift,
    /// Studio-only local hot-reload tier: Cranelift `OptLevel::None` (or Winch when enabled).
    #[cfg(feature = "studio-dev-compiler")]
    StudioHotReload,
}

/// Shared deterministic Wasmtime engine paired with its `1 ms` wall-clock [`EpochTicker`].
pub struct VaneWasmEngine {
    engine: Engine,
    _ticker: Arc<EpochTicker>,
    tier: CompilerTier,
}

impl VaneWasmEngine {
    /// Creates a deterministic production Cranelift Wasmtime engine with NaN canonicalization
    /// and `1 ms` wall-clock epoch interruption enabled.
    ///
    /// # Errors
    /// Returns [`WasmHostError::Runtime`] if Wasmtime configuration fails.
    pub fn new_production() -> Result<Self, WasmHostError> {
        Self::with_tier(CompilerTier::ProductionCranelift)
    }

    /// Creates a Wasmtime engine configured for the requested [`CompilerTier`].
    ///
    /// # Errors
    /// Returns [`WasmHostError::Runtime`] if Wasmtime configuration fails.
    pub fn with_tier(tier: CompilerTier) -> Result<Self, WasmHostError> {
        let mut config = Config::new();
        config.wasm_component_model(true);
        // NON-NEGOTIABLE: Deterministic NaN canonicalization across x86_64/aarch64/wasm32.
        config.cranelift_nan_canonicalization(true);
        // NON-NEGOTIABLE: Wall-clock epoch interruption preventing infinite-loop DoS.
        config.epoch_interruption(true);

        match tier {
            CompilerTier::ProductionCranelift => {
                config.strategy(Strategy::Cranelift);
                config.cranelift_opt_level(OptLevel::Speed);
            }
            #[cfg(feature = "studio-dev-compiler")]
            CompilerTier::StudioHotReload => {
                config.strategy(Strategy::Cranelift);
                config.cranelift_opt_level(OptLevel::None);
            }
        }

        let engine = Engine::new(&config).map_err(|err| WasmHostError::Runtime(err.to_string()))?;
        let ticker = Arc::new(EpochTicker::spawn(engine.clone()));
        Ok(Self {
            engine,
            _ticker: ticker,
            tier,
        })
    }

    /// Returns the active [`CompilerTier`].
    pub const fn tier(&self) -> CompilerTier {
        self.tier
    }

    /// Returns a reference to the underlying Wasmtime [`Engine`].
    pub(crate) fn inner(&self) -> &Engine {
        &self.engine
    }

    /// Compiles raw `.wasm` component bytes via Cranelift AOT into a host-local `.cwasm` blob.
    ///
    /// # Errors
    /// Returns [`WasmHostError::Runtime`] if the input bytes are not a valid Wasm component.
    pub fn precompile_component(&self, wasm_bytes: &[u8]) -> Result<Vec<u8>, WasmHostError> {
        self.engine
            .precompile_component(wasm_bytes)
            .map_err(|err| WasmHostError::Runtime(format!("AOT precompile failed: {err}")))
    }

    /// Compiles a WebAssembly component in memory (for tests or Studio hot-reload).
    ///
    /// # Errors
    /// Returns [`WasmHostError::Runtime`] if compilation fails.
    pub fn compile_component(&self, wasm_bytes: &[u8]) -> Result<Component, WasmHostError> {
        Component::new(&self.engine, wasm_bytes)
            .map_err(|err| WasmHostError::Runtime(format!("component compile failed: {err}")))
    }

    /// Deserializes a locally AOT-compiled `.cwasm` artifact produced by [`Self::precompile_component`].
    ///
    /// # Safety
    /// Callers MUST only pass `.cwasm` bytes compiled locally by the same engine version and
    /// architecture (verified via BLAKE3 + `AotCacheKey` or sealed Supervisor `memfd`).
    /// Never deserialize untrusted `.cwasm` bytes received over the network.
    ///
    /// # Errors
    /// Returns [`WasmHostError::Runtime`] if deserialization fails.
    pub unsafe fn deserialize_precompiled(
        &self,
        cwasm_bytes: &[u8],
    ) -> Result<Component, WasmHostError> {
        // SAFETY: Caller guarantees `cwasm_bytes` were produced locally by `precompile_component`
        // for this exact engine version & target architecture (never untrusted remote bytes).
        unsafe { Component::deserialize(&self.engine, cwasm_bytes) }
            .map_err(|err| WasmHostError::Runtime(format!("AOT deserialize failed: {err}")))
    }
}
