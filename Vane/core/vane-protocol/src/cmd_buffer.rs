//! Flat, 4-byte-aligned little-endian batched command buffer codec shared across the WIT boundary.
//!
//! Each command begins with an 8-byte header (`u16 opcode`, `u16 flags`, `u32 payload_len`)
//! followed by 4-byte-aligned little-endian struct-of-arrays payloads so a single FFI crossing
//! can update up to 4,096 entity transforms in one tight host loop.

use thiserror::Error;

use crate::AssetHash;

/// Fixed 8-byte command header length.
pub const CMD_HEADER_LEN: usize = 8;

/// Maximum entity transforms accepted in a single `OP_SET_TRANSFORMS` batch (`4096`).
pub const MAX_TRANSFORMS_PER_FLUSH: usize = 4096;

/// Strict host-enforced Z-order ceiling for untrusted creator UI layers.
///
/// Platform chrome, Escape menu, and GPU Quarantine dialogs render on a dedicated top-order
/// Bevy camera strictly above this ceiling.
pub const MAX_GUEST_UI_Z_ORDER: i32 = 10_000;

/// Packed transform entry size: `u64 entity_id (8)` + `pos [f32; 3] (12)` + `rot [f32; 4] (16)` + `scale [f32; 3] (12)` = `48` bytes.
pub const PACKED_TRANSFORM_BYTES: usize = 48;

/// Errors returned while decoding a guest-submitted command buffer.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CommandBufferError {
    /// Command buffer ended mid-header or mid-payload.
    #[error("truncated command buffer at byte offset {0}")]
    Truncated(usize),
    /// Payload length is not 4-byte aligned.
    #[error("unaligned command payload length {0} (must be multiple of 4)")]
    UnalignedPayload(u32),
    /// Unknown command opcode.
    #[error("unknown command opcode: 0x{0:04X}")]
    UnknownOpcode(u16),
    /// Batch exceeded maximum transform updates per command.
    #[error("transform batch count {0} exceeds max {MAX_TRANSFORMS_PER_FLUSH}")]
    TooManyTransforms(usize),
    /// Payload byte length did not match opcode structural requirements.
    #[error("invalid payload length {len} for opcode {op:?}")]
    InvalidPayloadLen {
        /// Command opcode.
        op: CommandOp,
        /// Actual payload length in bytes.
        len: usize,
    },
}

/// Canonical batched command opcodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum CommandOp {
    /// Batch transform update for up to 4,096 entities (`48 bytes * count`).
    SetTransforms = 0x0001,
    /// Despawn a batch of entity IDs (`8 bytes * count`).
    DespawnEntities = 0x0002,
    /// Bind a validated material/shader asset hash to an entity (`8 + 32 = 40 bytes`).
    SetMaterial = 0x0003,
    /// Trigger spatial audio playback (`8 entity + 32 clip hash + 4 gain f32 = 44 bytes`; header `flags` carries target bus ID).
    PlayAudio = 0x0004,
    /// Set guest UI node Z-order (`4 node_id + 4 z_order = 8 bytes`; host clamps `<= MAX_GUEST_UI_Z_ORDER`).
    SetUiZOrder = 0x0005,
    /// Set mixer bus gain with smooth ramp (`4 bus_id + 4 gain_db + 4 ramp_ms = 12 bytes`).
    SetBusGain = 0x0006,
    /// Trigger automatic bus ducking envelope (`4 target_bus_id + 4 duck_db + 4 attack_ms + 4 hold_ms + 4 release_ms = 20 bytes`).
    TriggerBusDuck = 0x0007,
}

impl TryFrom<u16> for CommandOp {
    type Error = CommandBufferError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0x0001 => Ok(Self::SetTransforms),
            0x0002 => Ok(Self::DespawnEntities),
            0x0003 => Ok(Self::SetMaterial),
            0x0004 => Ok(Self::PlayAudio),
            0x0005 => Ok(Self::SetUiZOrder),
            0x0006 => Ok(Self::SetBusGain),
            0x0007 => Ok(Self::TriggerBusDuck),
            other => Err(CommandBufferError::UnknownOpcode(other)),
        }
    }
}

/// 8-byte command frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandHeader {
    /// Operation code.
    pub opcode: CommandOp,
    /// Reserved per-opcode flags.
    pub flags: u16,
    /// Payload length in bytes (always a multiple of 4).
    pub payload_len: u32,
}

/// Single entity transform mutation packed inside [`CommandOp::SetTransforms`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransformUpdate {
    /// Target entity ID.
    pub entity_id: u64,
    /// Local position `(x, y, z)`.
    pub pos: [f32; 3],
    /// Unit quaternion `(x, y, z, w)`.
    pub rot: [f32; 4],
    /// Non-uniform scale `(x, y, z)`.
    pub scale: [f32; 3],
}

/// Decoded command record produced by [`CommandBufferDecoder`].
#[derive(Debug, Clone, PartialEq)]
pub enum CommandRecord {
    /// Batch of entity transform updates.
    SetTransforms(Vec<TransformUpdate>),
    /// Batch of entity IDs to despawn.
    DespawnEntities(Vec<u64>),
    /// Bind material/shader hash to entity.
    SetMaterial {
        /// Target entity ID.
        entity_id: u64,
        /// Validated material/shader digest.
        material_hash: AssetHash,
    },
    /// Spatial audio trigger.
    PlayAudio {
        /// Emitter entity ID (`0` = non-spatial bus).
        entity_id: u64,
        /// BLAKE3 digest of audio asset.
        clip_hash: AssetHash,
        /// Linear gain scalar (clamped to `[0.0, 4.0]` on decode).
        gain: f32,
        /// Target mixer bus identifier (`0` = default SFX bus).
        bus_id: u16,
    },
    /// Sandboxed UI Z-order update (already clamped `<= MAX_GUEST_UI_Z_ORDER` on decode).
    SetUiZOrder {
        /// Guest UI node ID.
        node_id: u32,
        /// Clamped Z-order strictly below platform chrome ceiling.
        clamped_z_order: i32,
    },
    /// Mixer bus gain adjustment (gain clamped to `[-96.0, +12.0] dB` on decode).
    SetBusGain {
        /// Target mixer bus identifier.
        bus_id: u32,
        /// Target gain in decibels (`[-96.0, +12.0] dB`).
        gain_db: f32,
        /// Smooth ramp duration in milliseconds (`<= 60_000 ms`).
        ramp_ms: u32,
    },
    /// Trigger automatic ducking on a target mixer bus.
    TriggerBusDuck {
        /// Target mixer bus to attenuate (e.g. Music bus when Voice speaks).
        target_bus_id: u32,
        /// Attenuation depth in decibels (clamped to `[-48.0, 0.0] dB`).
        duck_db: f32,
        /// Attack ramp duration in milliseconds.
        attack_ms: u32,
        /// Hold duration in milliseconds.
        hold_ms: u32,
        /// Release ramp duration in milliseconds.
        release_ms: u32,
    },
}

/// Encodes commands into a flat little-endian 4-byte-aligned byte buffer.
#[derive(Debug, Default)]
pub struct CommandBufferEncoder {
    buf: Vec<u8>,
}

impl CommandBufferEncoder {
    /// Creates an encoder with pre-allocated byte capacity.
    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(bytes),
        }
    }

    /// Appends a [`CommandOp::SetTransforms`] batch.
    ///
    /// # Errors
    /// Returns [`CommandBufferError::TooManyTransforms`] if `updates.len() > MAX_TRANSFORMS_PER_FLUSH`.
    pub fn push_transforms(
        &mut self,
        updates: &[TransformUpdate],
    ) -> Result<(), CommandBufferError> {
        if updates.len() > MAX_TRANSFORMS_PER_FLUSH {
            return Err(CommandBufferError::TooManyTransforms(updates.len()));
        }
        let payload_len = u32::try_from(updates.len() * PACKED_TRANSFORM_BYTES)
            .map_err(|_| CommandBufferError::TooManyTransforms(updates.len()))?;
        self.write_header(CommandOp::SetTransforms, 0, payload_len);
        self.buf.reserve(payload_len as usize);
        for u in updates {
            self.buf.extend_from_slice(&u.entity_id.to_le_bytes());
            for f in u.pos {
                self.buf.extend_from_slice(&f.to_le_bytes());
            }
            for f in u.rot {
                self.buf.extend_from_slice(&f.to_le_bytes());
            }
            for f in u.scale {
                self.buf.extend_from_slice(&f.to_le_bytes());
            }
        }
        Ok(())
    }

    /// Appends a [`CommandOp::DespawnEntities`] batch.
    pub fn push_despawns(&mut self, entities: &[u64]) {
        let Ok(payload_len) = u32::try_from(entities.len() * 8) else {
            return;
        };
        self.write_header(CommandOp::DespawnEntities, 0, payload_len);
        for &id in entities {
            self.buf.extend_from_slice(&id.to_le_bytes());
        }
    }

    /// Appends a [`CommandOp::SetMaterial`] command.
    pub fn push_set_material(&mut self, entity_id: u64, material_hash: AssetHash) {
        self.write_header(CommandOp::SetMaterial, 0, 40);
        self.buf.extend_from_slice(&entity_id.to_le_bytes());
        self.buf.extend_from_slice(material_hash.as_bytes());
    }

    /// Appends a [`CommandOp::PlayAudio`] command targeting the default SFX bus (`bus_id = 0`).
    pub fn push_play_audio(&mut self, entity_id: u64, clip_hash: AssetHash, gain: f32) {
        self.push_play_audio_on_bus(entity_id, clip_hash, gain, 0);
    }

    /// Appends a [`CommandOp::PlayAudio`] command targeting a specific mixer `bus_id`.
    pub fn push_play_audio_on_bus(
        &mut self,
        entity_id: u64,
        clip_hash: AssetHash,
        gain: f32,
        bus_id: u16,
    ) {
        self.write_header(CommandOp::PlayAudio, bus_id, 44);
        self.buf.extend_from_slice(&entity_id.to_le_bytes());
        self.buf.extend_from_slice(clip_hash.as_bytes());
        self.buf.extend_from_slice(&gain.to_le_bytes());
    }

    /// Appends a [`CommandOp::SetBusGain`] command.
    pub fn push_set_bus_gain(&mut self, bus_id: u32, gain_db: f32, ramp_ms: u32) {
        self.write_header(CommandOp::SetBusGain, 0, 12);
        self.buf.extend_from_slice(&bus_id.to_le_bytes());
        self.buf.extend_from_slice(&gain_db.to_le_bytes());
        self.buf.extend_from_slice(&ramp_ms.to_le_bytes());
    }

    /// Appends a [`CommandOp::TriggerBusDuck`] command.
    pub fn push_trigger_bus_duck(
        &mut self,
        target_bus_id: u32,
        duck_db: f32,
        attack_ms: u32,
        hold_ms: u32,
        release_ms: u32,
    ) {
        self.write_header(CommandOp::TriggerBusDuck, 0, 20);
        self.buf.extend_from_slice(&target_bus_id.to_le_bytes());
        self.buf.extend_from_slice(&duck_db.to_le_bytes());
        self.buf.extend_from_slice(&attack_ms.to_le_bytes());
        self.buf.extend_from_slice(&hold_ms.to_le_bytes());
        self.buf.extend_from_slice(&release_ms.to_le_bytes());
    }

    /// Appends a [`CommandOp::SetUiZOrder`] command.
    pub fn push_ui_z_order(&mut self, node_id: u32, z_order: i32) {
        self.write_header(CommandOp::SetUiZOrder, 0, 8);
        self.buf.extend_from_slice(&node_id.to_le_bytes());
        self.buf.extend_from_slice(&z_order.to_le_bytes());
    }

    /// Consumes the encoder and returns the packed command bytes.
    pub fn finish(self) -> Vec<u8> {
        self.buf
    }

    fn write_header(&mut self, op: CommandOp, flags: u16, payload_len: u32) {
        self.buf.extend_from_slice(&(op as u16).to_le_bytes());
        self.buf.extend_from_slice(&flags.to_le_bytes());
        self.buf.extend_from_slice(&payload_len.to_le_bytes());
    }
}

/// Zero-copy streaming decoder for packed guest command buffers.
pub struct CommandBufferDecoder;

impl CommandBufferDecoder {
    /// Decodes all commands from `bytes`, strictly enforcing alignment, counts, and Z-order caps.
    ///
    /// # Errors
    /// Returns [`CommandBufferError`] if the buffer is malformed, truncated, or exceeds limits.
    pub fn decode_all(bytes: &[u8]) -> Result<Vec<CommandRecord>, CommandBufferError> {
        let mut cursor = 0usize;
        let mut out = Vec::new();
        while cursor < bytes.len() {
            if cursor + CMD_HEADER_LEN > bytes.len() {
                return Err(CommandBufferError::Truncated(cursor));
            }
            let raw_op = u16::from_le_bytes([bytes[cursor], bytes[cursor + 1]]);
            let flags = u16::from_le_bytes([bytes[cursor + 2], bytes[cursor + 3]]);
            let opcode = CommandOp::try_from(raw_op)?;
            let payload_len = u32::from_le_bytes([
                bytes[cursor + 4],
                bytes[cursor + 5],
                bytes[cursor + 6],
                bytes[cursor + 7],
            ]);
            if !payload_len.is_multiple_of(4) {
                return Err(CommandBufferError::UnalignedPayload(payload_len));
            }
            cursor += CMD_HEADER_LEN;
            let len = payload_len as usize;
            if cursor + len > bytes.len() {
                return Err(CommandBufferError::Truncated(cursor));
            }
            let payload = &bytes[cursor..cursor + len];
            cursor += len;

            let record = match opcode {
                CommandOp::SetTransforms => decode_transforms(payload)?,
                CommandOp::DespawnEntities => decode_despawns(payload)?,
                CommandOp::SetMaterial => decode_set_material(payload)?,
                CommandOp::PlayAudio => decode_play_audio(payload, flags)?,
                CommandOp::SetUiZOrder => decode_ui_z_order(payload)?,
                CommandOp::SetBusGain => decode_set_bus_gain(payload)?,
                CommandOp::TriggerBusDuck => decode_trigger_bus_duck(payload)?,
            };
            out.push(record);
        }
        Ok(out)
    }
}

fn read_u64(slice: &[u8]) -> u64 {
    let mut arr = [0u8; 8];
    arr.copy_from_slice(slice);
    u64::from_le_bytes(arr)
}

fn read_f32(slice: &[u8]) -> f32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    f32::from_le_bytes(arr)
}

fn decode_transforms(payload: &[u8]) -> Result<CommandRecord, CommandBufferError> {
    if !payload.len().is_multiple_of(PACKED_TRANSFORM_BYTES) {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::SetTransforms,
            len: payload.len(),
        });
    }
    let count = payload.len() / PACKED_TRANSFORM_BYTES;
    if count > MAX_TRANSFORMS_PER_FLUSH {
        return Err(CommandBufferError::TooManyTransforms(count));
    }
    let mut updates = Vec::with_capacity(count);
    let (chunks, _) = payload.as_chunks::<PACKED_TRANSFORM_BYTES>();
    for chunk in chunks {
        updates.push(TransformUpdate {
            entity_id: read_u64(&chunk[0..8]),
            pos: [
                read_f32(&chunk[8..12]),
                read_f32(&chunk[12..16]),
                read_f32(&chunk[16..20]),
            ],
            rot: [
                read_f32(&chunk[20..24]),
                read_f32(&chunk[24..28]),
                read_f32(&chunk[28..32]),
                read_f32(&chunk[32..36]),
            ],
            scale: [
                read_f32(&chunk[36..40]),
                read_f32(&chunk[40..44]),
                read_f32(&chunk[44..48]),
            ],
        });
    }
    Ok(CommandRecord::SetTransforms(updates))
}

fn decode_despawns(payload: &[u8]) -> Result<CommandRecord, CommandBufferError> {
    if !payload.len().is_multiple_of(8) {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::DespawnEntities,
            len: payload.len(),
        });
    }
    let (chunks, _) = payload.as_chunks::<8>();
    let ids = chunks.iter().map(|c| u64::from_le_bytes(*c)).collect();
    Ok(CommandRecord::DespawnEntities(ids))
}

fn decode_set_material(payload: &[u8]) -> Result<CommandRecord, CommandBufferError> {
    if payload.len() != 40 {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::SetMaterial,
            len: payload.len(),
        });
    }
    let entity_id = read_u64(&payload[0..8]);
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&payload[8..40]);
    Ok(CommandRecord::SetMaterial {
        entity_id,
        material_hash: AssetHash::from_bytes(hash),
    })
}

fn read_u32(slice: &[u8]) -> u32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(slice);
    u32::from_le_bytes(arr)
}

fn decode_play_audio(payload: &[u8], bus_id: u16) -> Result<CommandRecord, CommandBufferError> {
    if payload.len() != 44 {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::PlayAudio,
            len: payload.len(),
        });
    }
    let entity_id = read_u64(&payload[0..8]);
    let mut hash = [0u8; 32];
    hash.copy_from_slice(&payload[8..40]);
    let raw_gain = read_f32(&payload[40..44]);
    let gain = if raw_gain.is_finite() {
        raw_gain.clamp(0.0, 4.0)
    } else {
        0.0
    };
    Ok(CommandRecord::PlayAudio {
        entity_id,
        clip_hash: AssetHash::from_bytes(hash),
        gain,
        bus_id,
    })
}

fn decode_set_bus_gain(payload: &[u8]) -> Result<CommandRecord, CommandBufferError> {
    if payload.len() != 12 {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::SetBusGain,
            len: payload.len(),
        });
    }
    let bus_id = read_u32(&payload[0..4]);
    let raw_db = read_f32(&payload[4..8]);
    let gain_db = if raw_db.is_finite() {
        raw_db.clamp(-96.0, 12.0)
    } else {
        -96.0
    };
    let ramp_ms = read_u32(&payload[8..12]).min(60_000);
    Ok(CommandRecord::SetBusGain {
        bus_id,
        gain_db,
        ramp_ms,
    })
}

fn decode_trigger_bus_duck(payload: &[u8]) -> Result<CommandRecord, CommandBufferError> {
    if payload.len() != 20 {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::TriggerBusDuck,
            len: payload.len(),
        });
    }
    let target_bus_id = read_u32(&payload[0..4]);
    let raw_duck = read_f32(&payload[4..8]);
    let duck_db = if raw_duck.is_finite() {
        raw_duck.clamp(-48.0, 0.0)
    } else {
        0.0
    };
    let attack_ms = read_u32(&payload[8..12]).min(10_000);
    let hold_ms = read_u32(&payload[12..16]).min(60_000);
    let release_ms = read_u32(&payload[16..20]).min(30_000);
    Ok(CommandRecord::TriggerBusDuck {
        target_bus_id,
        duck_db,
        attack_ms,
        hold_ms,
        release_ms,
    })
}

fn decode_ui_z_order(payload: &[u8]) -> Result<CommandRecord, CommandBufferError> {
    if payload.len() != 8 {
        return Err(CommandBufferError::InvalidPayloadLen {
            op: CommandOp::SetUiZOrder,
            len: payload.len(),
        });
    }
    let node_id = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    let requested_z = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let clamped_z_order = requested_z.clamp(-MAX_GUEST_UI_Z_ORDER, MAX_GUEST_UI_Z_ORDER);
    Ok(CommandRecord::SetUiZOrder {
        node_id,
        clamped_z_order,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_buffer_encodes_4096_transforms_and_clamps_ui_z_order() {
        let mut enc = CommandBufferEncoder::with_capacity(4096 * PACKED_TRANSFORM_BYTES + 64);
        let batch: Vec<TransformUpdate> = (0..4096u16)
            .map(|id| TransformUpdate {
                entity_id: u64::from(id),
                pos: [f32::from(id), 1.0, -2.5],
                rot: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
            })
            .collect();
        enc.push_transforms(&batch).unwrap();
        enc.push_ui_z_order(7, i32::MAX);

        let bytes = enc.finish();
        let records = CommandBufferDecoder::decode_all(&bytes).unwrap();
        assert_eq!(records.len(), 2);
        match &records[0] {
            CommandRecord::SetTransforms(ts) => assert_eq!(ts.len(), 4096),
            other => panic!("expected SetTransforms, got {other:?}"),
        }
        assert_eq!(
            records[1],
            CommandRecord::SetUiZOrder {
                node_id: 7,
                clamped_z_order: MAX_GUEST_UI_Z_ORDER
            }
        );
    }

    #[test]
    fn command_buffer_audio_playback_bus_gain_and_ducking_roundtrip() {
        let clip = AssetHash::hash_bytes(b"thruster-loop.flac");
        let mut enc = CommandBufferEncoder::with_capacity(128);
        enc.push_play_audio_on_bus(42, clip, 0.85, 1);
        enc.push_set_bus_gain(2, -6.0, 250);
        enc.push_trigger_bus_duck(2, -12.0, 20, 400, 300);

        let bytes = enc.finish();
        let records = CommandBufferDecoder::decode_all(&bytes).unwrap();
        assert_eq!(records.len(), 3);
        assert_eq!(
            records[0],
            CommandRecord::PlayAudio {
                entity_id: 42,
                clip_hash: clip,
                gain: 0.85,
                bus_id: 1,
            }
        );
        assert_eq!(
            records[1],
            CommandRecord::SetBusGain {
                bus_id: 2,
                gain_db: -6.0,
                ramp_ms: 250,
            }
        );
        assert_eq!(
            records[2],
            CommandRecord::TriggerBusDuck {
                target_bus_id: 2,
                duck_db: -12.0,
                attack_ms: 20,
                hold_ms: 400,
                release_ms: 300,
            }
        );
    }
}
