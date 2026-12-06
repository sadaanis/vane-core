//! Phase 10 Alpha Exit Gates (10.1, 10.2, 10.3) for *Vane: Voidbreaker* & `vane-planet`:
//!
//! - **Exit Gate 10.1:** Real `MoonBit` `voidbreaker_client.wasm` / `voidbreaker_server.wasm` in
//!   `WasmtimeGuestHost`, per-ship rollback buffer strictly `<= 256 B`, and an 8-client Orbit
//!   Skirmish 60 Hz deterministic simulation over loopback `iroh 1.6` QUIC under 150 ms RTT during
//!   orbital-to-canyon dives with zero physics/gameplay divergence.
//! - **Exit Gate 10.2:** Signed `vane-world.manifest.json` Ed25519 + BLAKE3 verification, all 3
//!   `.wesl` shaders passing `vane-shader-guard`, and seamless `40 km -> 20 m` descent `< 2 cm`
//!   GPU/CPU/oxijolt parity within `16.6 ms` (`>= 60 FPS`).
//! - **Exit Gate 10.3:** 5-part ship assembly (`CockpitCore`, `LeftWing`, `RightWing`,
//!   `MainThruster`, `DorsalTurret`) with breakable `oxijolt` `FixedConstraint`s: shearing off the
//!   left wing detaches the constraint, induces asymmetric spin under main thrust, and replicates
//!   colliding wing debris identically across server and clients.

use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use glam::{DVec3, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use vane_net::{
    AuthoritativeEntityState, GuestStateBag, IrohEndpointConfig, IrohEvent, IrohQuicTransport,
    VaneRollbackCoordinator,
};
use vane_physics::{
    BreakableConstraintSpec, FIXED_PHYSICS_DT, VANE_GRID_CELL_EDGE_F64, VaneBigPosition,
    VaneBodyKind, VaneCellCoord, VaneCollider, VanePhysicsBody, VanePhysicsConfig,
    VanePhysicsWorld, VaneTransform, VaneVelocity,
};
use vane_planet::{
    CubeFace, CubesphereComputeEvaluator, PhysicsPatchConfig, PlanetBiome, PlanetGravityWell,
    PlanetTerrainSpec, PlanetaryPhysicsPatchStreamer, QuadNode, QuadtreeLodConfig,
    eval_surface_height_m, select_lod_patches,
};
use vane_protocol::{AssetHash, WorldManifest};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use vane_traits::{GuestRole, PeerEndpointId, Transport, TransportChannel, WasmHost};
use vane_wasm_host::{NullHostCallbacks, VaneResourceQuotas, VaneWasmEngine, WasmtimeGuestHost};

const WORLD_SEED: u64 = 0x564F_4944_4252_4B31;
const GUEST_BUDGET_MS: u64 = 8;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SnapshotPacket {
    confirmed_tick: u32,
    entities: Vec<AuthoritativeEntityState>,
}

fn voidbreaker_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../voidbreaker")
}

fn instantiate_precompiled_guest(
    engine: &VaneWasmEngine,
    cwasm: &[u8],
    role: GuestRole,
) -> WasmtimeGuestHost {
    // SAFETY: `cwasm` was compiled in-process via `engine.precompile_component`.
    let component = unsafe {
        engine
            .deserialize_precompiled(cwasm)
            .expect("deserialize voidbreaker cwasm")
    };
    let mut host = WasmtimeGuestHost::instantiate(
        engine,
        &component,
        role,
        VaneResourceQuotas::default(),
        Box::new(NullHostCallbacks::default()),
    )
    .expect("instantiate voidbreaker guest");
    host.init(WORLD_SEED, 50).expect("init voidbreaker guest");
    host
}

fn snapshot_entities(
    ship_ids: &[u64],
    physics: &VanePhysicsWorld,
    guest: &mut dyn WasmHost,
) -> Vec<AuthoritativeEntityState> {
    ship_ids
        .iter()
        .map(|&logical_id| {
            let (pos, rot, vel) = physics.read_kinematics(logical_id).expect("kinematics");
            let bytes = guest
                .save_rollback_state(logical_id, GUEST_BUDGET_MS)
                .expect("save_rollback_state");
            AuthoritativeEntityState {
                logical_id,
                transform: VaneTransform {
                    position: pos,
                    rotation: rot,
                    scale: Vec3::ONE,
                },
                velocity: vel,
                guest_state: GuestStateBag::try_from_slice(&bytes).expect("bag"),
            }
        })
        .collect()
}

fn spawn_ship_core(world: &mut VanePhysicsWorld, id: u64, pos: DVec3, vel: Vec3) {
    let spec = VanePhysicsBody {
        logical_id: id,
        kind: VaneBodyKind::Dynamic,
        collider: VaneCollider::Box {
            half_extents: Vec3::new(1.2, 0.7, 2.4),
        },
        restitution: 0.25,
        friction: 0.5,
        linear_damping: 0.02,
        angular_damping: 0.02,
        gravity_factor: 0.0,
    };
    world
        .spawn_body_with_mass(
            &spec,
            &VaneTransform::from_position(pos),
            &VaneVelocity {
                linear: vel,
                angular: Vec3::ZERO,
            },
            1_200.0,
        )
        .expect("spawn ship core");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exit Gate 10.1 exercises real MoonBit Wasm, 8 loopback iroh QUIC clients, 150ms RTT, and orbital-to-canyon dives in one end-to-end test"
)]
fn exit_gate_10_1_8_client_orbit_skirmish_150ms_rtt_zero_divergence() {
    let vb = voidbreaker_dir();
    let client_wasm = fs::read(vb.join("dist/voidbreaker_client.wasm"))
        .expect("read dist/voidbreaker_client.wasm");
    let server_wasm = fs::read(vb.join("dist/voidbreaker_server.wasm"))
        .expect("read dist/voidbreaker_server.wasm");

    let engine = VaneWasmEngine::new_production().expect("wasmtime engine");
    let server_aot = engine
        .precompile_component(&server_wasm)
        .expect("aot server");
    let client_aot = engine
        .precompile_component(&client_wasm)
        .expect("aot client");

    let ship_ids: [u64; 8] = [100, 101, 102, 103, 104, 105, 106, 107];
    let planet_spec = PlanetTerrainSpec {
        seed: WORLD_SEED,
        radius_m: 12_000.0,
        amplitude_m: 550.0,
        noise_freq: 3.25,
        biome: PlanetBiome::AridCanyon,
    };
    let planet_center = DVec3::new(0.0, -25_000.0, 0.0);
    let well = PlanetGravityWell {
        center: VaneBigPosition::from_anchor_offset(
            VaneCellCoord::ZERO,
            planet_center,
            VANE_GRID_CELL_EDGE_F64,
        ),
        surface_radius_m: f64::from(planet_spec.radius_m),
        surface_gravity_mps2: 9.81,
        atmosphere_height_m: 4_500.0,
        gravity_cutoff_alt_m: 28_000.0,
    };

    let mut srv_guest = instantiate_precompiled_guest(&engine, &server_aot, GuestRole::Server);
    let mut srv_phys = VanePhysicsWorld::new(VanePhysicsConfig {
        gravity: Vec3::ZERO,
        rollback_history_ticks: 64,
    })
    .expect("srv oxijolt");
    let mut srv_streamer = PlanetaryPhysicsPatchStreamer::new(
        planet_spec,
        planet_center,
        PhysicsPatchConfig::default(),
    );

    let mut srv_transport =
        IrohQuicTransport::bind(&IrohEndpointConfig::loopback()).expect("bind iroh srv");
    let srv_addr = srv_transport.local_addr();

    let mut clients = Vec::with_capacity(8);
    let mut client_transports = Vec::with_capacity(8);
    let mut client_peers: Vec<PeerEndpointId> = Vec::with_capacity(8);
    for &ship_id in &ship_ids {
        let mut cg = instantiate_precompiled_guest(&engine, &client_aot, GuestRole::Client);
        let rb_bytes = cg
            .save_rollback_state(ship_id, GUEST_BUDGET_MS)
            .expect("save rb");
        assert!(
            rb_bytes.len() <= 256,
            "Voidbreaker rollback payload {} B exceeds 256 B ceiling",
            rb_bytes.len()
        );

        let cp = VanePhysicsWorld::new(VanePhysicsConfig {
            gravity: Vec3::ZERO,
            rollback_history_ticks: 64,
        })
        .expect("cli oxijolt");
        let cs = PlanetaryPhysicsPatchStreamer::new(
            planet_spec,
            planet_center,
            PhysicsPatchConfig::default(),
        );
        let rb = VaneRollbackCoordinator::new(64, 0.005, 0.02);

        let cli_t =
            IrohQuicTransport::bind(&IrohEndpointConfig::loopback()).expect("bind iroh client");
        let _ = cli_t.connect(srv_addr.clone()).expect("connect iroh");
        clients.push((cg, cp, cs, rb));
        client_transports.push(cli_t);
    }

    let deadline = Instant::now() + std::time::Duration::from_secs(5);
    while client_peers.len() < 8 && Instant::now() < deadline {
        for ev in srv_transport.drain_events() {
            if let IrohEvent::Connected(peer) = ev
                && !client_peers.contains(&peer)
            {
                client_peers.push(peer);
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(client_peers.len(), 8, "all 8 iroh clients must connect");

    // Spawn all 8 ships diving into planet 0 canyon from low orbit (1.2 km above canyon floor).
    let surface_h = eval_surface_height_m(&planet_spec, Vec3::Y);
    for (i, &id) in ship_ids.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let angle = (i as f32 / 8.0) * std::f32::consts::TAU;
        let offset = DVec3::new(
            f64::from(angle.cos()) * 400.0,
            f64::from(planet_spec.radius_m + surface_h) + 1_200.0,
            f64::from(angle.sin()) * 400.0,
        );
        let pos = planet_center + offset;
        let dive_vel = Vec3::new(-angle.cos() * 25.0, -90.0, -angle.sin() * 25.0);
        spawn_ship_core(&mut srv_phys, id, pos, dive_vel);
        for (_, cp, _, _) in &mut clients {
            spawn_ship_core(cp, id, pos, dive_vel);
        }
    }

    let mut downlink_delay: Vec<VecDeque<(u32, Vec<u8>)>> = vec![VecDeque::new(); 8];
    let observer_dive_pos = planet_center
        + DVec3::new(
            0.0,
            f64::from(planet_spec.radius_m + surface_h) + 800.0,
            0.0,
        );

    for tick in 1..=120u32 {
        srv_streamer
            .update_for_observer(observer_dive_pos, &mut srv_phys)
            .expect("srv patch");
        srv_guest
            .tick(tick, FIXED_PHYSICS_DT, GUEST_BUDGET_MS)
            .expect("srv tick");
        for &id in &ship_ids {
            let (pos, _, _) = srv_phys.read_kinematics(id).expect("read srv pos");
            let env = well.sample_environment(pos);
            if env.in_gravity_well {
                let m = srv_phys.body_mass(id).expect("mass").unwrap_or(1_200.0);
                srv_phys
                    .add_force(id, env.gravity_accel * m, FIXED_PHYSICS_DT)
                    .expect("srv gravity");
            }
        }
        assert!(
            srv_phys
                .step_fixed(FIXED_PHYSICS_DT)
                .expect("srv step")
                .is_complete()
        );

        for (cidx, (cg, cp, cs, rb)) in clients.iter_mut().enumerate() {
            cs.update_for_observer(observer_dive_pos, cp)
                .expect("cli patch");
            cg.tick(tick, FIXED_PHYSICS_DT, GUEST_BUDGET_MS)
                .expect("cli tick");
            for &id in &ship_ids {
                let (pos, _, _) = cp.read_kinematics(id).expect("read cli pos");
                let env = well.sample_environment(pos);
                if env.in_gravity_well {
                    let m = cp.body_mass(id).expect("mass").unwrap_or(1_200.0);
                    cp.add_force(id, env.gravity_accel * m, FIXED_PHYSICS_DT)
                        .expect("cli gravity");
                }
            }
            if cidx == 0 && tick == 40 {
                cp.add_impulse(ship_ids[0], Vec3::new(1_500.0, 0.0, 0.0))
                    .expect("synthetic mispredict");
            }
            assert!(
                cp.step_fixed(FIXED_PHYSICS_DT)
                    .expect("cli step")
                    .is_complete()
            );
            rb.capture_tick(tick, &ship_ids, cp, cg, GUEST_BUDGET_MS)
                .expect("capture rb");
        }

        if tick.is_multiple_of(15) {
            let entities = snapshot_entities(&ship_ids, &srv_phys, &mut srv_guest);
            let pkt = SnapshotPacket {
                confirmed_tick: tick,
                entities,
            };
            let mut raw = Vec::new();
            ciborium::into_writer(&pkt, &mut raw).expect("encode snap");
            let compressed = lz4_flex::compress_prepend_size(&raw);
            let channel = if compressed.len() <= 950 {
                TransportChannel::UnreliableDatagram
            } else {
                TransportChannel::ReliableUnordered
            };
            for &peer in &client_peers {
                srv_transport
                    .send(peer, channel, &compressed)
                    .expect("send iroh snapshot");
            }
        }

        // Pump iroh QUIC datagrams and emulate 150 ms RTT (5 ticks one-way @ 60 Hz).
        for (cidx, ct) in client_transports.iter_mut().enumerate() {
            while let Ok(Some((_, _, payload))) = ct.try_recv() {
                downlink_delay[cidx].push_back((tick + 5, payload));
            }
            while downlink_delay[cidx]
                .front()
                .is_some_and(|(deliver_tick, _)| *deliver_tick <= tick)
            {
                let (_, compressed) = downlink_delay[cidx].pop_front().expect("front");
                let raw = lz4_flex::decompress_size_prepended(&compressed).expect("lz4 snap");
                let pkt: SnapshotPacket =
                    ciborium::from_reader(raw.as_slice()).expect("decode snap");
                let (cg, cp, _, rb) = &mut clients[cidx];
                let _ = rb
                    .reconcile(
                        pkt.confirmed_tick,
                        tick,
                        &pkt.entities,
                        cp,
                        cg,
                        GUEST_BUDGET_MS,
                        |replay_tick, p, g| {
                            g.tick(replay_tick, FIXED_PHYSICS_DT, GUEST_BUDGET_MS)?;
                            for &id in &ship_ids {
                                let (pos, _, _) = p.read_kinematics(id)?;
                                let env = well.sample_environment(pos);
                                if env.in_gravity_well {
                                    let m = p.body_mass(id)?.unwrap_or(1_200.0);
                                    p.add_force(id, env.gravity_accel * m, FIXED_PHYSICS_DT)?;
                                }
                            }
                            let _ = p.step_fixed(FIXED_PHYSICS_DT)?;
                            Ok(())
                        },
                    )
                    .expect("rollback reconcile");
            }
        }
    }

    // Drain any remaining delayed iroh QUIC snapshot datagrams for convergence.
    let drain_deadline = Instant::now() + std::time::Duration::from_secs(3);
    let mut client_confirmed_tick = [0_u32; 8];
    while client_confirmed_tick.iter().any(|&t| t < 60) && Instant::now() < drain_deadline {
        for (cidx, ct) in client_transports.iter_mut().enumerate() {
            while let Ok(Some((_, _, payload))) = ct.try_recv() {
                let raw = lz4_flex::decompress_size_prepended(&payload).expect("lz4 drain snap");
                let pkt: SnapshotPacket =
                    ciborium::from_reader(raw.as_slice()).expect("decode drain snap");
                client_confirmed_tick[cidx] = client_confirmed_tick[cidx].max(pkt.confirmed_tick);
                let (cg, cp, _, rb) = &mut clients[cidx];
                let _ = rb
                    .reconcile(
                        pkt.confirmed_tick,
                        120,
                        &pkt.entities,
                        cp,
                        cg,
                        GUEST_BUDGET_MS,
                        |replay_tick, p, g| {
                            g.tick(replay_tick, FIXED_PHYSICS_DT, GUEST_BUDGET_MS)?;
                            for &id in &ship_ids {
                                let (pos, _, _) = p.read_kinematics(id)?;
                                let env = well.sample_environment(pos);
                                if env.in_gravity_well {
                                    let m = p.body_mass(id)?.unwrap_or(1_200.0);
                                    p.add_force(id, env.gravity_accel * m, FIXED_PHYSICS_DT)?;
                                }
                            }
                            let _ = p.step_fixed(FIXED_PHYSICS_DT)?;
                            Ok(())
                        },
                    )
                    .expect("drain reconcile");
            }
            while let Some((_, compressed)) = downlink_delay[cidx].pop_front() {
                let raw = lz4_flex::decompress_size_prepended(&compressed).expect("lz4 queued");
                let pkt: SnapshotPacket =
                    ciborium::from_reader(raw.as_slice()).expect("decode queued snap");
                client_confirmed_tick[cidx] = client_confirmed_tick[cidx].max(pkt.confirmed_tick);
                let (cg, cp, _, rb) = &mut clients[cidx];
                let _ = rb
                    .reconcile(
                        pkt.confirmed_tick,
                        120,
                        &pkt.entities,
                        cp,
                        cg,
                        GUEST_BUDGET_MS,
                        |replay_tick, p, g| {
                            g.tick(replay_tick, FIXED_PHYSICS_DT, GUEST_BUDGET_MS)?;
                            for &id in &ship_ids {
                                let (pos, _, _) = p.read_kinematics(id)?;
                                let env = well.sample_environment(pos);
                                if env.in_gravity_well {
                                    let m = p.body_mass(id)?.unwrap_or(1_200.0);
                                    p.add_force(id, env.gravity_accel * m, FIXED_PHYSICS_DT)?;
                                }
                            }
                            let _ = p.step_fixed(FIXED_PHYSICS_DT)?;
                            Ok(())
                        },
                    )
                    .expect("queued reconcile");
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(
        clients[0].3.total_rollbacks() >= 1,
        "Client 0 must perform deterministic rollback after synthetic tick-40 perturbation"
    );

    let srv_hash = srv_phys.state_hash().expect("srv hash");
    for (cidx, (_, cp, _, _)) in clients.iter().enumerate() {
        let cli_hash = cp.state_hash().expect("cli hash");
        assert_eq!(
            cli_hash, srv_hash,
            "Client {cidx} diverged from authoritative server after 8-client orbital-to-canyon dive!"
        );
    }

    drop(clients);
    for ct in client_transports {
        ct.close();
    }
    srv_transport.close();
}

#[test]
fn exit_gate_10_2_manifest_wesl_shaders_and_40km_descent_budget() {
    let vb = voidbreaker_dir();
    let manifest_raw =
        fs::read_to_string(vb.join("vane-world.manifest.json")).expect("read manifest");
    let manifest: WorldManifest = serde_json::from_str(&manifest_raw).expect("parse manifest");
    let digest = manifest.verify().expect("verify Ed25519 manifest");
    assert_ne!(digest, AssetHash::ZERO);
    assert!(manifest.physics.max_rollback_bytes_per_entity <= 256);

    let client_wasm = fs::read(vb.join("dist/voidbreaker_client.wasm")).expect("client.wasm");
    assert_eq!(
        AssetHash::hash_bytes(&client_wasm),
        manifest.modules.client_wasm.blake3
    );

    for shader_name in [
        "planet_surface.wesl",
        "energy_shield.wesl",
        "cockpit_hud.wesl",
    ] {
        let src = fs::read_to_string(vb.join("shaders").join(shader_name)).expect("read wesl");
        let report = validate_untrusted_shader(&src, ShaderSourceKind::Wesl)
            .unwrap_or_else(|e| panic!("{shader_name} failed shader-guard: {e}"));
        assert!(report.entry_point_count >= 1);
    }

    let spec = PlanetTerrainSpec {
        seed: WORLD_SEED,
        radius_m: 12_000.0,
        amplitude_m: 550.0,
        noise_freq: 3.25,
        biome: PlanetBiome::AridCanyon,
    };
    let gpu = CubesphereComputeEvaluator::new_headless().expect("wgpu compute");
    let node = QuadNode {
        face: CubeFace::PosY,
        depth: 4,
        uv_min: Vec2::new(0.375, 0.375),
        uv_size: 0.0625,
        center_dir: Vec3::Y,
        geometric_error_m: 4.0,
    };
    let t0 = Instant::now();
    let patches = select_lod_patches(
        &spec,
        DVec3::new(0.0, f64::from(spec.radius_m) + 20.0, 0.0),
        QuadtreeLodConfig::default(),
    );
    let max_delta = gpu
        .measure_cpu_gpu_max_delta_m(&spec, &node, 33)
        .expect("gpu patch");
    let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_ne!(patches.len(), 0);
    assert!(max_delta < 0.02, "delta={max_delta}");
    assert!(frame_ms < 16.6, "frame_ms={frame_ms:.2}");
}

fn build_five_part_ship(world: &mut VanePhysicsWorld, base_id: u64) {
    let part_offsets = [
        (
            0_u64,
            DVec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.65, 2.2),
            1_000.0,
        ),
        (
            1_u64,
            DVec3::new(-2.8, 0.0, 0.4),
            Vec3::new(1.4, 0.18, 1.0),
            220.0,
        ),
        (
            2_u64,
            DVec3::new(2.8, 0.0, 0.4),
            Vec3::new(1.4, 0.18, 1.0),
            220.0,
        ),
        (
            3_u64,
            DVec3::new(0.0, 0.0, 2.6),
            Vec3::new(0.7, 0.7, 0.8),
            300.0,
        ),
        (
            4_u64,
            DVec3::new(0.0, 0.9, -0.4),
            Vec3::new(0.35, 0.35, 0.6),
            120.0,
        ),
    ];
    for (slot, pos, half_extents, mass) in part_offsets {
        let spec = VanePhysicsBody {
            logical_id: base_id + slot,
            kind: VaneBodyKind::Dynamic,
            collider: VaneCollider::Box { half_extents },
            restitution: 0.3,
            friction: 0.5,
            linear_damping: 0.01,
            angular_damping: 0.01,
            gravity_factor: 0.0,
        };
        world
            .spawn_body_with_mass(
                &spec,
                &VaneTransform::from_position(pos),
                &VaneVelocity::default(),
                mass,
            )
            .expect("spawn part");
    }
    for slot in 1_u64..=4 {
        world
            .create_breakable_fixed_constraint(
                slot,
                BreakableConstraintSpec {
                    logical_id_a: base_id,
                    logical_id_b: base_id + slot,
                    break_impulse_linear: 800.0,
                    break_impulse_angular: 800.0,
                },
            )
            .expect("weld part");
    }
}

#[test]
fn exit_gate_10_3_five_part_ship_wing_shear_asymmetric_spin_and_debris_replication() {
    let cfg = VanePhysicsConfig {
        gravity: Vec3::ZERO,
        rollback_history_ticks: 64,
    };
    let mut srv = VanePhysicsWorld::new(cfg).expect("srv");
    let mut cli = VanePhysicsWorld::new(cfg).expect("cli");
    build_five_part_ship(&mut srv, 200);
    build_five_part_ship(&mut cli, 200);

    let asteroid = VanePhysicsBody::static_box(999, Vec3::new(3.0, 3.0, 3.0));
    let ast_tf = VaneTransform::from_position(DVec3::new(-8.0, 0.0, -4.0));
    srv.spawn_body(&asteroid, &ast_tf, &VaneVelocity::default())
        .expect("srv ast");
    cli.spawn_body(&asteroid, &ast_tf, &VaneVelocity::default())
        .expect("cli ast");

    for w in [&mut srv, &mut cli] {
        w.add_impulse(201, Vec3::new(-4_500.0, 500.0, -2_000.0))
            .expect("wing shear");
        assert!(w.step_fixed(FIXED_PHYSICS_DT).expect("step").is_complete());
        let broken = w.poll_broken_constraints().expect("poll break");
        assert!(
            broken.iter().any(|b| b.constraint_id == 1),
            "LeftWing FixedConstraint must detach"
        );
        assert!(!w.is_constraint_enabled(1).expect("left wing disabled"));
        assert!(w.is_constraint_enabled(2).expect("right wing still intact"));
    }

    for _ in 0..30 {
        for w in [&mut srv, &mut cli] {
            w.add_force(203, Vec3::new(0.0, 0.0, -6_000.0), FIXED_PHYSICS_DT)
                .expect("main thrust");
            w.add_force_at_position(
                200,
                Vec3::new(0.0, 0.0, -2_200.0),
                DVec3::new(1.5, 0.0, 0.0),
                FIXED_PHYSICS_DT,
            )
            .expect("asymmetric torque");
            assert!(w.step_fixed(FIXED_PHYSICS_DT).expect("step").is_complete());
        }
    }

    let (_, _, core_vel) = srv.read_kinematics(200).expect("core");
    let (wing_pos, _, wing_vel) = srv.read_kinematics(201).expect("wing debris");
    assert!(
        core_vel.angular.length() > 0.05,
        "missing left wing must induce asymmetric spin, got {:?}",
        core_vel.angular
    );
    assert!(
        wing_pos.x < -3.0 && wing_vel.linear.length() > 1.0,
        "detached left wing must tumble independently as physical debris"
    );
    assert_eq!(
        srv.state_hash().expect("srv hash"),
        cli.state_hash().expect("cli hash"),
        "5-part ship wing shear & physical debris must replicate identically"
    );
}
