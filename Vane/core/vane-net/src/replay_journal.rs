//! Deterministic Lockstep-Lite Replay & Spectator Journal (`~2–4 KB/s` per player).
//!
//! Records only the initial [`ReplayHeader`] (`world_seed`, `manifest_hash`, `tick_hz`) plus
//! sparse per-tick [`TickInputDelta`] records (emitted only when a player's input changes),
//! compressed with `lz4_flex` and sealed with a 256-bit BLAKE3 integrity digest.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::NetError;
use crate::input::NormalizedInputFrame;

/// Header describing a deterministic replay session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayHeader {
    /// Deterministic world PRNG seed passed to Wasm `init(world_seed)`.
    pub world_seed: u64,
    /// BLAKE3 hash of the world manifest & Wasm modules.
    pub manifest_hash: [u8; 32],
    /// Fixed simulation rate in Hertz (e.g. `60`).
    pub tick_hz: u16,
    /// Number of recorded player input slots.
    pub player_count: u16,
}

/// Sparse input change recorded only on ticks where `player_slot`'s input changed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TickInputDelta {
    /// Simulation tick index when this input took effect.
    pub tick: u32,
    /// Deterministic player slot (`0..player_count`).
    pub player_slot: u16,
    /// New normalized input frame active from `tick` until the next delta for `player_slot`.
    pub input: NormalizedInputFrame,
}

#[derive(Debug, Serialize, Deserialize)]
struct SerializedJournal {
    header: ReplayHeader,
    total_ticks: u32,
    deltas: Vec<TickInputDelta>,
    final_state_hash: Option<[u8; 32]>,
}

/// Compact deterministic input journal supporting spectator streaming and bit-identical replay.
#[derive(Debug, Clone)]
pub struct LockstepReplayJournal {
    header: ReplayHeader,
    total_ticks: u32,
    deltas: Vec<TickInputDelta>,
    last_recorded: BTreeMap<u16, NormalizedInputFrame>,
    final_state_hash: Option<[u8; 32]>,
}

impl LockstepReplayJournal {
    /// Starts a new replay journal for a session.
    pub fn new(header: ReplayHeader) -> Self {
        Self {
            header,
            total_ticks: 0,
            deltas: Vec::new(),
            last_recorded: BTreeMap::new(),
            final_state_hash: None,
        }
    }

    /// Records `input` for `player_slot` at `tick`, eliding unchanged inputs to stay `< 4 KB/s`.
    pub fn record_input(&mut self, tick: u32, player_slot: u16, input: NormalizedInputFrame) {
        self.total_ticks = self.total_ticks.max(tick + 1);
        let unchanged = self
            .last_recorded
            .get(&player_slot)
            .is_some_and(|prev| *prev == input);
        if !unchanged {
            self.last_recorded.insert(player_slot, input);
            self.deltas.push(TickInputDelta {
                tick,
                player_slot,
                input,
            });
        }
    }

    /// Seals the journal with the authoritative final world BLAKE3 state digest.
    pub fn seal_final_hash(&mut self, hash: [u8; 32]) {
        self.final_state_hash = Some(hash);
    }

    /// Returns the journal header.
    pub const fn header(&self) -> &ReplayHeader {
        &self.header
    }

    /// Returns the total tick count covered by this journal.
    pub const fn total_ticks(&self) -> u32 {
        self.total_ticks
    }

    /// Returns the sealed final world state hash, if recorded.
    pub const fn final_state_hash(&self) -> Option<[u8; 32]> {
        self.final_state_hash
    }

    /// Reconstructs the exact per-player [`NormalizedInputFrame`] active at every tick `0..total_ticks`
    /// and invokes `on_tick(tick, &active_inputs)` in strict deterministic order.
    pub fn replay_ticks<F>(&self, mut on_tick: F)
    where
        F: FnMut(u32, &[NormalizedInputFrame]),
    {
        let slots = usize::from(self.header.player_count);
        let mut active = vec![NormalizedInputFrame::default(); slots];
        let mut cursor = 0usize;

        for tick in 0..self.total_ticks {
            while cursor < self.deltas.len() && self.deltas[cursor].tick == tick {
                let d = &self.deltas[cursor];
                let slot = usize::from(d.player_slot);
                if slot < active.len() {
                    active[slot] = d.input;
                }
                cursor += 1;
            }
            on_tick(tick, &active);
        }
    }

    /// Encodes the journal into a self-verifying `[32-byte BLAKE3][LZ4(CBOR)]` binary blob.
    ///
    /// # Errors
    /// Returns [`NetError::Codec`] if CBOR encoding fails.
    pub fn to_bytes(&self) -> Result<Vec<u8>, NetError> {
        let payload = SerializedJournal {
            header: self.header.clone(),
            total_ticks: self.total_ticks,
            deltas: self.deltas.clone(),
            final_state_hash: self.final_state_hash,
        };
        let mut cbor = Vec::new();
        ciborium::into_writer(&payload, &mut cbor)
            .map_err(|err| NetError::Codec(format!("replay cbor encode failed: {err}")))?;
        let compressed = lz4_flex::compress_prepend_size(&cbor);
        let digest = blake3::hash(&compressed);

        let mut out = Vec::with_capacity(32 + compressed.len());
        out.extend_from_slice(digest.as_bytes());
        out.extend_from_slice(&compressed);
        Ok(out)
    }

    /// Decodes and integrity-verifies a journal blob created by [`Self::to_bytes`].
    ///
    /// # Errors
    /// Returns [`NetError::ReplayIntegrity`] on truncation or BLAKE3 mismatch, or [`NetError::Codec`]
    /// if LZ4/CBOR decoding fails.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NetError> {
        if bytes.len() < 36 {
            return Err(NetError::ReplayIntegrity(
                "replay blob truncated".to_owned(),
            ));
        }
        let (expected_hash, compressed) = bytes.split_at(32);
        let actual_hash = blake3::hash(compressed);
        if actual_hash.as_bytes() != expected_hash {
            return Err(NetError::ReplayIntegrity(
                "replay BLAKE3 integrity mismatch".to_owned(),
            ));
        }

        let cbor = lz4_flex::decompress_size_prepended(compressed)
            .map_err(|err| NetError::Codec(format!("replay lz4 decode failed: {err}")))?;
        let decoded: SerializedJournal = ciborium::from_reader(cbor.as_slice())
            .map_err(|err| NetError::Codec(format!("replay cbor decode failed: {err}")))?;

        let mut last_recorded = BTreeMap::new();
        for d in &decoded.deltas {
            last_recorded.insert(d.player_slot, d.input);
        }

        Ok(Self {
            header: decoded.header,
            total_ticks: decoded.total_ticks,
            deltas: decoded.deltas,
            last_recorded,
            final_state_hash: decoded.final_state_hash,
        })
    }
}
