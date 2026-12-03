//! Generated Wasmtime Component Model host bindings for `vane:game@0.1.0`.
//!
//! Generates two distinct worlds:
//! - [`client_world::GuestModule`] — excludes `vane:game/storage` entirely.
//! - [`server_world::ServerGuestModule`] — includes `vane:game/storage`.

#![allow(missing_docs, clippy::all, clippy::pedantic)]

/// Client-safe guest world bindings (ZERO `storage` capability).
pub mod client_world {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "guest-module",
    });
}

/// Authoritative server guest world bindings (includes quota-enforced `storage`).
pub mod server_world {
    wasmtime::component::bindgen!({
        path: "wit",
        world: "server-guest-module",
    });
}
