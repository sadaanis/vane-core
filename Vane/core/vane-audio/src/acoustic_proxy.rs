//! Lightweight `acoustic_proxy_blob` geometry and physically-based acoustic materials.
//!
//! Creators tag simplified collision/acoustic proxy meshes with [`AcousticMaterial`] presets
//! (`Brick`, `Wood`, `Glass`, `Carpet`, `HullAlloy`) that serialize deterministically to CBOR
//! and upload directly to Steam Audio (`audionimbus::geometry::StaticMesh`) for real-time
//! raycast occlusion, frequency-dependent transmission, and reflection simulation.

use serde::{Deserialize, Serialize};
use vane_protocol::AssetHash;

use crate::AudioError;

/// Physically measured 3-band acoustic surface properties matching Steam Audio's frequency bands
/// (`Low < 800 Hz`, `Mid 800 Hz..4 kHz`, `High > 4 kHz`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AcousticMaterial {
    /// Energy absorption fractions in `[0.0, 1.0]` for `[low, mid, high]` frequency bands.
    pub absorption: [f32; 3],
    /// Diffuse scattering fraction in `[0.0, 1.0]` (`0.0` = specular, `1.0` = purely diffuse).
    pub scattering: f32,
    /// Energy transmission fractions in `[0.0, 1.0]` through an occluding surface for
    /// `[low, mid, high]` frequency bands.
    pub transmission: [f32; 3],
}

impl AcousticMaterial {
    /// Solid brick masonry wall — strongly absorbs and blocks high-frequency (`> 2 kHz`) energy.
    pub const BRICK: Self = Self {
        absorption: [0.03, 0.04, 0.07],
        scattering: 0.05,
        transmission: [0.055, 0.015, 0.002],
    };

    /// Structural timber / wooden wall panel.
    pub const WOOD: Self = Self {
        absorption: [0.11, 0.07, 0.06],
        scattering: 0.05,
        transmission: [0.09, 0.045, 0.015],
    };

    /// Architectural glass window pane.
    pub const GLASS: Self = Self {
        absorption: [0.06, 0.03, 0.02],
        scattering: 0.05,
        transmission: [0.08, 0.05, 0.03],
    };

    /// Thick acoustic carpet flooring.
    pub const CARPET: Self = Self {
        absorption: [0.24, 0.69, 0.73],
        scattering: 0.05,
        transmission: [0.03, 0.008, 0.002],
    };

    /// Pressurized starship hull alloy bulkhead (for *Vane: Voidbreaker* interiors & hangars).
    pub const HULL_ALLOY: Self = Self {
        absorption: [0.02, 0.03, 0.05],
        scattering: 0.15,
        transmission: [0.025, 0.006, 0.001],
    };

    /// Converts this material into an [`audionimbus::geometry::Material`].
    #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
    pub const fn to_steam_audio(self) -> audionimbus::geometry::Material {
        audionimbus::geometry::Material {
            absorption: self.absorption,
            scattering: self.scattering,
            transmission: self.transmission,
        }
    }
}

/// Compact triangle mesh + acoustic material table representing an `acoustic_proxy_blob`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticProxyBlob {
    /// Vertex positions in local/world meters `[x, y, z]`.
    pub vertices: Vec<[f32; 3]>,
    /// Triangle vertex index triples `[i0, i1, i2]`.
    pub triangles: Vec<[u32; 3]>,
    /// Per-triangle index into `materials`.
    pub material_indices: Vec<u16>,
    /// Deduplicated acoustic material palette.
    pub materials: Vec<AcousticMaterial>,
}

impl AcousticProxyBlob {
    /// Builds an axis-aligned rectangular acoustic wall/box centered at `center` with full
    /// extents `size` (`[width, height, depth]` in meters) tagged with `material`.
    pub fn wall_box(center: [f32; 3], size: [f32; 3], material: AcousticMaterial) -> Self {
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let [cx, cy, cz] = center;

        let vertices = vec![
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ];
        let triangles = vec![
            // -Z face
            [0, 1, 2],
            [0, 2, 3],
            // +Z face
            [4, 6, 5],
            [4, 7, 6],
            // -X face
            [0, 3, 7],
            [0, 7, 4],
            // +X face
            [1, 5, 6],
            [1, 6, 2],
            // -Y face
            [0, 4, 5],
            [0, 5, 1],
            // +Y face
            [3, 2, 6],
            [3, 6, 7],
        ];
        let material_indices = vec![0u16; triangles.len()];
        Self {
            vertices,
            triangles,
            material_indices,
            materials: vec![material],
        }
    }

    /// Validates triangle and material index bounds.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidProxyBlob`] if any index is out of bounds or arrays mismatch.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.triangles.len() != self.material_indices.len() {
            return Err(AudioError::InvalidProxyBlob(format!(
                "triangles ({}) != material_indices ({})",
                self.triangles.len(),
                self.material_indices.len()
            )));
        }
        if self.materials.is_empty() && !self.triangles.is_empty() {
            return Err(AudioError::InvalidProxyBlob(
                "non-empty proxy mesh must define at least one material".to_owned(),
            ));
        }
        let vlen = self.vertices.len();
        let mlen = self.materials.len();
        for (tri_idx, tri) in self.triangles.iter().enumerate() {
            for &vi in tri {
                if (vi as usize) >= vlen {
                    return Err(AudioError::InvalidProxyBlob(format!(
                        "triangle {tri_idx} references vertex {vi} >= {vlen}"
                    )));
                }
            }
            let mi = usize::from(self.material_indices[tri_idx]);
            if mi >= mlen {
                return Err(AudioError::InvalidProxyBlob(format!(
                    "triangle {tri_idx} references material {mi} >= {mlen}"
                )));
            }
        }
        Ok(())
    }

    /// Serializes the proxy blob to deterministic CBOR bytes.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidProxyBlob`] if validation or CBOR serialization fails.
    pub fn encode_cbor(&self) -> Result<Vec<u8>, AudioError> {
        self.validate()?;
        let mut out = Vec::new();
        ciborium::ser::into_writer(self, &mut out)
            .map_err(|err| AudioError::InvalidProxyBlob(format!("CBOR encode failed: {err}")))?;
        Ok(out)
    }

    /// Deserializes and validates an [`AcousticProxyBlob`] from CBOR bytes.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidProxyBlob`] if CBOR decoding or bounds validation fails.
    pub fn decode_cbor(bytes: &[u8]) -> Result<Self, AudioError> {
        let blob: Self = ciborium::de::from_reader(bytes)
            .map_err(|err| AudioError::InvalidProxyBlob(format!("CBOR decode failed: {err}")))?;
        blob.validate()?;
        Ok(blob)
    }

    /// Computes the canonical BLAKE3 content hash of this proxy blob's CBOR representation.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidProxyBlob`] if encoding fails.
    pub fn content_hash(&self) -> Result<AssetHash, AudioError> {
        Ok(AssetHash::hash_bytes(&self.encode_cbor()?))
    }

    /// Uploads this proxy blob as an [`audionimbus::r#static::StaticMesh`] inside a Steam Audio `Scene`.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidProxyBlob`] or [`AudioError::SteamAudio`] on failure.
    #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
    pub fn to_steam_audio_mesh(
        &self,
        scene: &audionimbus::r#static::Scene<audionimbus::DefaultRayTracer>,
    ) -> Result<audionimbus::r#static::StaticMesh<audionimbus::DefaultRayTracer>, AudioError> {
        self.validate()?;
        let vertices: Vec<audionimbus::geometry::Point> = self
            .vertices
            .iter()
            .map(|v| audionimbus::geometry::Point::new(v[0], v[1], v[2]))
            .collect();
        let triangles: Vec<audionimbus::geometry::Triangle> = self
            .triangles
            .iter()
            .map(|t| {
                audionimbus::geometry::Triangle::new(
                    i32::try_from(t[0]).unwrap_or(0),
                    i32::try_from(t[1]).unwrap_or(0),
                    i32::try_from(t[2]).unwrap_or(0),
                )
            })
            .collect();
        let material_indices: Vec<usize> = self
            .material_indices
            .iter()
            .map(|&idx| usize::from(idx))
            .collect();
        let materials: Vec<audionimbus::geometry::Material> =
            self.materials.iter().map(|m| m.to_steam_audio()).collect();

        let settings = audionimbus::geometry::StaticMeshSettings {
            vertices: &vertices,
            triangles: &triangles,
            material_indices: &material_indices,
            materials: &materials,
        };
        audionimbus::r#static::StaticMesh::try_new(scene, &settings)
            .map_err(|err| AudioError::SteamAudio(format!("StaticMesh::try_new failed: {err}")))
    }
}
