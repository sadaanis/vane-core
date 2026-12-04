//! Audio command dispatch bridge from decoded Wasm guest command buffers to the host DSP graph.
//!
//! Translates validated [`vane_protocol::CommandRecord`] audio opcodes (`PlayAudio`, `SetBusGain`,
//! `TriggerBusDuck`) into typed host-side [`GuestAudioCommand`] instructions with strict
//! sanitization so untrusted creator Wasm cannot emit `NaN`, infinite gains, or unbounded ramps.

use vane_protocol::{AssetHash, CommandRecord};

/// Sanitized audio command extracted from a guest command buffer flush.
#[derive(Debug, Clone, PartialEq)]
pub enum GuestAudioCommand {
    /// Trigger spatial (`entity_id != 0`) or 2D bus (`entity_id == 0`) audio playback.
    Play {
        /// Emitter entity ID (`0` = non-spatial bus playback).
        entity_id: u64,
        /// BLAKE3 hash of the audio clip asset.
        clip_hash: AssetHash,
        /// Linear gain scalar clamped to `[0.0, 4.0]`.
        gain: f32,
        /// Target mixer bus identifier (`0` = default SFX bus).
        bus_id: u16,
    },
    /// Smoothly adjust a mixer bus gain in decibels.
    SetBusGain {
        /// Target mixer bus identifier.
        bus_id: u32,
        /// Clamped target gain in dB (`[-96.0, +12.0]`).
        gain_db: f32,
        /// Ramp time in milliseconds (`<= 60_000`).
        ramp_ms: u32,
    },
    /// Trigger automatic bus ducking envelope (e.g. duck `Music` during `Voice` or explosions).
    TriggerBusDuck {
        /// Target mixer bus to duck.
        target_bus_id: u32,
        /// Ducking attenuation depth in dB (`[-48.0, 0.0]`).
        duck_db: f32,
        /// Attack ramp in milliseconds.
        attack_ms: u32,
        /// Hold time in milliseconds.
        hold_ms: u32,
        /// Release ramp in milliseconds.
        release_ms: u32,
    },
}

/// Filters and sanitizes all audio opcodes from a decoded guest [`CommandRecord`] slice.
pub fn extract_audio_commands(records: &[CommandRecord]) -> Vec<GuestAudioCommand> {
    let mut out = Vec::new();
    for record in records {
        match *record {
            CommandRecord::PlayAudio {
                entity_id,
                clip_hash,
                gain,
                bus_id,
            } => {
                out.push(GuestAudioCommand::Play {
                    entity_id,
                    clip_hash,
                    gain: if gain.is_finite() {
                        gain.clamp(0.0, 4.0)
                    } else {
                        0.0
                    },
                    bus_id,
                });
            }
            CommandRecord::SetBusGain {
                bus_id,
                gain_db,
                ramp_ms,
            } => {
                out.push(GuestAudioCommand::SetBusGain {
                    bus_id,
                    gain_db: if gain_db.is_finite() {
                        gain_db.clamp(-96.0, 12.0)
                    } else {
                        -96.0
                    },
                    ramp_ms: ramp_ms.min(60_000),
                });
            }
            CommandRecord::TriggerBusDuck {
                target_bus_id,
                duck_db,
                attack_ms,
                hold_ms,
                release_ms,
            } => {
                out.push(GuestAudioCommand::TriggerBusDuck {
                    target_bus_id,
                    duck_db: if duck_db.is_finite() {
                        duck_db.clamp(-48.0, 0.0)
                    } else {
                        0.0
                    },
                    attack_ms: attack_ms.min(10_000),
                    hold_ms: hold_ms.min(60_000),
                    release_ms: release_ms.min(30_000),
                });
            }
            CommandRecord::SetTransforms(_)
            | CommandRecord::DespawnEntities(_)
            | CommandRecord::SetMaterial { .. }
            | CommandRecord::SetUiZOrder { .. } => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vane_protocol::{CommandBufferDecoder, CommandBufferEncoder};

    #[test]
    fn extracts_and_clamps_guest_audio_opcodes() {
        let clip = AssetHash::hash_bytes(b"pulse-cannon.opus");
        let mut enc = CommandBufferEncoder::with_capacity(128);
        enc.push_play_audio_on_bus(99, clip, f32::NAN, 1);
        enc.push_set_bus_gain(2, 500.0, 100_000);
        enc.push_trigger_bus_duck(2, -120.0, 15, 500, 250);
        let decoded = CommandBufferDecoder::decode_all(&enc.finish()).expect("valid command bytes");
        let audio = extract_audio_commands(&decoded);
        assert_eq!(
            audio,
            vec![
                GuestAudioCommand::Play {
                    entity_id: 99,
                    clip_hash: clip,
                    gain: 0.0,
                    bus_id: 1,
                },
                GuestAudioCommand::SetBusGain {
                    bus_id: 2,
                    gain_db: 12.0,
                    ramp_ms: 60_000,
                },
                GuestAudioCommand::TriggerBusDuck {
                    target_bus_id: 2,
                    duck_db: -48.0,
                    attack_ms: 15,
                    hold_ms: 500,
                    release_ms: 250,
                },
            ]
        );
    }
}
