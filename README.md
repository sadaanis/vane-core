<p align="center">
  <img src="docs/assets/banner.png" alt="Vane" width="100%">
</p>

<p align="center">
  <a href="https://vane.sadaani.com"><img alt="Website" src="https://img.shields.io/badge/website-vane.sadaani.com-2DD4BF?style=for-the-badge&labelColor=0B0F14"></a>
  <a href="https://vane.sadaani.com/docs"><img alt="Docs" src="https://img.shields.io/badge/docs-read-14B8A6?style=for-the-badge&labelColor=0B0F14"></a>
  <a href="https://vane.sadaani.com/roadmap"><img alt="Roadmap" src="https://img.shields.io/badge/roadmap-46_phases-F59E0B?style=for-the-badge&labelColor=0B0F14"></a>
  <a href="https://vane.sadaani.com/learn"><img alt="Playground" src="https://img.shields.io/badge/try-VaneBit_playground-38BDF8?style=for-the-badge&labelColor=0B0F14"></a>
</p>

<p align="center">
  <img alt="Rust" src="https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white">
  <img alt="Bevy" src="https://img.shields.io/badge/Bevy_0.20-232326?style=flat-square&logo=bevy&logoColor=white">
  <img alt="WebAssembly" src="https://img.shields.io/badge/WebAssembly-654FF0?style=flat-square&logo=webassembly&logoColor=white">
  <img alt="Vulkan" src="https://img.shields.io/badge/Vulkan-AC162C?style=flat-square&logo=vulkan&logoColor=white">
  <img alt="wgpu" src="https://img.shields.io/badge/wgpu-30-2DD4BF?style=flat-square">
  <img alt="oxijolt" src="https://img.shields.io/badge/oxijolt-f64_physics-F97316?style=flat-square">
  <img alt="MoonBit" src="https://img.shields.io/badge/MoonBit-1.0-3B82F6?style=flat-square">
  <img alt="QUIC" src="https://img.shields.io/badge/iroh-QUIC-0EA5E9?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/AGPLv3-+_Wasm_exception-7C3AED?style=flat-square">
</p>

# Vane

**Vane is a game engine and multiplayer platform where worlds load in seconds, run in a sandbox, and can be hosted on any machine.**
You write gameplay once in a small scripting language, publish it, and anyone with the Vane client can join. No installs per game, no trust required.

<p align="center">
  <img src="docs/assets/voidbreaker-flight.jpg" alt="Vane: Voidbreaker, flying a starfighter past a planet" width="88%">
  <br>
  <sub><i>Vane: Voidbreaker running on the native client (real in-game capture).</i></sub>
</p>

## What is in here

| | |
|---|---|
| 🚀 **Native client** | A fast Bevy/Rust client for Linux and Windows. Worlds stream in while you play. |
| 🛡️ **Safe by default** | Every world is a signed WebAssembly module inside an OS-level jail. A stranger's server cannot touch your files. |
| 🧰 **Vane VANTAGE** | The studio. Edit, hot-reload, bake lighting and drive everything with an AI co-pilot over MCP. |
| ✍️ **VaneBit** | The scripting language for worlds. Readable, compiles to WebAssembly, runs the same on every client. |
| 🌐 **Rollback netcode** | 60 Hz deterministic physics (`oxijolt`, `f64`) with Lightyear prediction over iroh QUIC. |
| 🎮 **Vane: Voidbreaker** | The open-source flagship: an endless, procedural space sandbox you can fly into planets. |

<p align="center">
  <img src="docs/assets/vantage-teal.png" alt="VANTAGE" height="34">
  &nbsp;&nbsp;&nbsp;
  <img src="docs/assets/vanebit-teal.png" alt="VaneBit" height="34">
</p>

## See it

<p align="center">
  <img src="docs/assets/site-home.png" alt="vane.sadaani.com" width="48%">
  <img src="docs/assets/site-learn.png" alt="The in-browser VaneBit playground" width="48%">
</p>

The [3D playground](https://vane.sadaani.com/learn) compiles real VaneBit to WebAssembly in your browser, no backend involved.

## Quick start

```bash
git clone https://github.com/sadaanis/Vane.git
cd Vane
cargo build --release --bin vane-client-linux
./target/release/vane-client-linux --voidbreaker
```

On Windows, build `vane-client-windows` instead. You need a recent stable Rust toolchain and a Vulkan (or DX12) capable GPU.

Quality gates used on every phase:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo deny check licenses advisories
```

## Repository map

```text
Vane/
├─ Vane/core/        Engine crates shared by every platform (single source of truth)
├─ Linux/            Linux client, dedicated server and VANTAGE entry points
├─ Windows/          Windows client, dedicated server and VANTAGE entry points
├─ docs/             README assets and project documents
├─ CLA.md            Contributor license agreement
└─ WASM-RUNTIME-EXCEPTION.md
```

| Crate | Purpose |
|---|---|
| `vane-wasm-host`, `vane-sandbox` | Wasmtime host and the OS jail around it |
| `vane-net`, `vane-protocol` | Lightyear + iroh netcode, signed manifests |
| `vane-physics` | `oxijolt` deterministic physics, floating-origin grids |
| `vane-planet`, `vane-terrain`, `vane-lod` | Planets, terrain, streaming levels of detail |
| `vane-render`, `vane-volumetrics`, `vane-voxel-gi` | HDR, atmosphere, clouds, real-time GI |
| `vane-audio` | Lock-free audio graph with Steam Audio |
| `vane-studio-app`, `vane-gi-baker`, `vane-mcp` | VANTAGE studio, lightmap baker, AI co-pilot |
| `vane-client-app`, `vane-server-app` | The client and dedicated server runtimes |

## Companion repositories

| Repo | What it is | License |
|---|---|---|
| [**Vane**](https://github.com/sadaanis/Vane) (this repo) | Engine, client, server, VANTAGE | AGPLv3 + Wasm Runtime Exception |
| [**vane-sdk**](https://github.com/sadaanis/vane-sdk) | WIT contracts, MoonBit/Rust SDKs, starter kit | MIT or Apache-2.0 |
| [**vane-voidbreaker**](https://github.com/sadaanis/vane-voidbreaker) | The flagship game | MIT or Apache-2.0 |

Games and mods you build with the SDK are yours. The Wasm Runtime Exception means guest code is not pulled under the AGPL.

## Status

Phases 1 to 20 (the alpha) are shipped. The beta is in progress: see the [live roadmap](https://vane.sadaani.com/roadmap).

## Contributing

Read [`CLA.md`](CLA.md), open an issue, and make sure the quality gates above pass.

## Credits

Starfighter model by **JazOone** and raider model by **Jungle Jim**, both CC-BY-4.0. Full attribution lives in the [Voidbreaker repo](https://github.com/sadaanis/vane-voidbreaker/blob/main/ATTRIBUTIONS.md).
