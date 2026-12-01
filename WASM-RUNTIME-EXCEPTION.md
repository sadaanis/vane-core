# Project Vane — WebAssembly Runtime Exception to GNU AGPLv3

As a special exception to the GNU Affero General Public License version 3.0
(`LICENSE-AGPL-3.0`), the Project Vane copyright holders grant you permission
to execute, load, link, transmit, and distribute compiled WebAssembly (`.wasm`
or `.cwasm`) guest modules and world asset bundles that interact with the
Project Vane Client, Vane VANTAGE Studio, or Vane Dedicated Server **solely
across the documented canonical WIT ABI boundary (`vane:game@*` and companion
`vane:*` WIT interfaces)**.

## Scope of the Exception

1. **Guest Games & Worlds Are Separate Works:** Any game, world, shader,
   script, or asset bundle compiled to WebAssembly and communicating strictly
   through the public WIT interface is an independent work and is **not**
   subject to AGPLv3 copyleft obligations. Creators may license their games
   under any license they choose (open source or proprietary commercial).
2. **Core Engine & Server Modifications Remain AGPLv3:** Modifications to the
   Vane Client, Vane VANTAGE Studio, shared `Vane/core/` engine crates, or the
   Vane Dedicated Server itself — including any modified Dedicated Server made
   accessible to users over a network — remain governed by AGPLv3.
3. **Permissive Creator SDK:** The WIT definitions, MoonBit/Rust/C# guest SDKs,
   Starter Kit, cross-engine exporters, and *Vane: Voidbreaker* are separately
   dual-licensed under MIT and Apache-2.0.
