//! Mandatory Browser Link Gate proving Bevy 0.20 + `oxijolt` + `wasm-bindgen` compile and link
//! cleanly for `wasm32-unknown-unknown`.

use bevy::prelude::*;
use wasm_bindgen::prelude::*;

/// Exports a browser-callable entry symbol confirming Bevy ECS and `oxijolt` types link cleanly.
#[wasm_bindgen]
pub fn vane_wasm_gate_probe() -> u32 {
    let mut app = App::new();
    app.add_plugins(MinimalPlugins);
    app.update();
    // Touch oxijolt crate symbol to ensure the Jolt FFI unit is linked.
    let _ = core::mem::size_of::<oxijolt::BodyId>();
    1
}
