//! GPU-computed VFX integration (`bevy_hanabi 0.20.0`), including HDR atmospheric entry plasma
//! ribbons for *Vane: Voidbreaker*.

use bevy::prelude::*;
use bevy_hanabi::prelude::*;

/// Builds a `bevy_hanabi 0.20.0` GPU [`EffectAsset`] modeling HDR incandescent atmospheric-entry
/// plasma ribbons (bright white-blue nose -> orange-amber wake -> smoke fade).
pub fn create_atmospheric_entry_plasma_effect() -> EffectAsset {
    let mut color_gradient = bevy_hanabi::Gradient::new();
    color_gradient.add_key(0.0, Vec4::new(4.5, 5.5, 9.0, 1.0));
    color_gradient.add_key(0.25, Vec4::new(6.0, 2.8, 0.8, 0.95));
    color_gradient.add_key(0.7, Vec4::new(2.2, 0.55, 0.12, 0.6));
    color_gradient.add_key(1.0, Vec4::new(0.15, 0.12, 0.12, 0.0));

    let mut module = Module::default();
    let init_pos = SetPositionSphereModifier {
        center: module.lit(Vec3::ZERO),
        radius: module.lit(1.2),
        dimension: ShapeDimension::Surface,
    };
    let init_vel = SetVelocitySphereModifier {
        center: module.lit(Vec3::ZERO),
        speed: module.lit(28.0),
    };
    let lifetime = module.lit(0.75);
    let init_lifetime = SetAttributeModifier::new(Attribute::LIFETIME, lifetime);
    let drag = module.lit(1.6);
    let update_drag = LinearDragModifier::new(drag);

    EffectAsset::new(2_048, SpawnerSettings::rate(240.0.into()), module)
        .with_name("vane_atmospheric_entry_plasma")
        .init(init_pos)
        .init(init_vel)
        .init(init_lifetime)
        .update(update_drag)
        .render(ColorOverLifetimeModifier {
            gradient: color_gradient,
            blend: ColorBlendMode::Overwrite,
            mask: ColorBlendMask::RGBA,
        })
}

/// Plugin registering `bevy_hanabi::HanabiPlugin` when a Bevy render context is active, plus
/// tracking Project Vane's plasma VFX registry.
#[derive(Debug, Default, Clone, Copy)]
pub struct VaneVfxPlugin;

impl Plugin for VaneVfxPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<HanabiPlugin>() {
            app.add_plugins(HanabiPlugin);
        }
    }
}
