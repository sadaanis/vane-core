//! Real-time audio thread zero-allocation sanitizer test.
//!
//! Installs a custom `#[global_allocator]` counting every heap allocation on the active audio
//! render thread and asserts **strictly zero allocations** across 500 consecutive Firewheel DSP
//! blocks executing `SteamAudioNode` (Valve Steam Audio 4.8.x HRTF + `DirectEffect` + Ambisonics
//! AND pure-Rust fallback), `ParametricEqNode`, `BusCompressorNode`, `BusDuckingNode`,
//! `FreeverbNode`, `MasterBrickwallLimiterNode`, and `VaneLoudnessNode` (`ebur128` `HISTOGRAM`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use vane_audio::{SpatialBackendMode, SpatialParams, VaneOfflineGraph};

struct CountingAllocator;

thread_local! {
    static RT_GUARD_ARMED: Cell<bool> = const { Cell::new(false) };
}

static RT_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while atomically counting allocations on
// threads with `RT_GUARD_ARMED == true`.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if RT_GUARD_ARMED.with(Cell::get) {
            RT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding unchanged `layout` to `System::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if RT_GUARD_ARMED.with(Cell::get) {
            RT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding unchanged `ptr` and `layout` to `System::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if RT_GUARD_ARMED.with(Cell::get) {
            RT_ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: Forwarding unchanged arguments to `System::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[test]
#[expect(
    clippy::cast_precision_loss,
    reason = "Test waveform sample index fits cleanly in f32"
)]
fn audio_render_thread_performs_zero_heap_allocations() {
    const SAMPLE_RATE: u32 = 48_000;
    const BLOCK_FRAMES: usize = 512;

    let mut graph = VaneOfflineGraph::new(
        SAMPLE_RATE,
        BLOCK_FRAMES,
        SpatialBackendMode::SteamAudio,
        true,
    )
    .expect("construct full Firewheel + Steam Audio graph");

    graph.set_spatial_params(SpatialParams {
        direction: [0.6, 0.1, -0.8],
        distance_attenuation: 0.85,
        occlusion: 0.65,
        transmission: [0.4, 0.2, 0.08],
        air_absorption: [0.95, 0.9, 0.8],
        reflection_mix: 0.15,
        gain: 0.9,
    });
    graph.flush_control_events().expect("flush initial events");

    let mut in_buf = vec![0.0f32; BLOCK_FRAMES * 2];
    let mut out_buf = vec![0.0f32; BLOCK_FRAMES * 2];
    for i in 0..BLOCK_FRAMES {
        let s =
            (2.0 * core::f32::consts::PI * 440.0 * (i as f32) / (SAMPLE_RATE as f32)).sin() * 0.5;
        in_buf[i * 2] = s;
        in_buf[i * 2 + 1] = s;
    }

    // Warm-up 4 blocks so initial control patches drain into the processor.
    for _ in 0..4 {
        graph
            .process_interleaved_block(&in_buf, &mut out_buf)
            .expect("warmup block");
    }

    // Arm strict real-time zero-allocation guard for 250 Steam Audio blocks.
    RT_ALLOC_COUNT.store(0, Ordering::SeqCst);
    RT_GUARD_ARMED.with(|flag| flag.set(true));
    for _ in 0..250 {
        let res = graph.process_interleaved_block(&in_buf, &mut out_buf);
        assert!(res.is_ok());
    }
    RT_GUARD_ARMED.with(|flag| flag.set(false));
    let steam_audio_rt_allocs = RT_ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        steam_audio_rt_allocs, 0,
        "Steam Audio + Firewheel DSP render thread performed {steam_audio_rt_allocs} heap allocations (must be 0)"
    );

    // Switch to PureRustFallback + trigger bus ducking on control thread, then verify 0 RT allocs.
    graph.set_spatial_backend(SpatialBackendMode::PureRustFallback);
    graph.trigger_bus_duck(-12.0, 0.01, 0.2, 0.2);
    graph.flush_control_events().expect("flush fallback switch");

    RT_ALLOC_COUNT.store(0, Ordering::SeqCst);
    RT_GUARD_ARMED.with(|flag| flag.set(true));
    for _ in 0..250 {
        let res = graph.process_interleaved_block(&in_buf, &mut out_buf);
        assert!(res.is_ok());
    }
    RT_GUARD_ARMED.with(|flag| flag.set(false));
    let fallback_rt_allocs = RT_ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        fallback_rt_allocs, 0,
        "PureRustFallback + Ducking + Limiter + EBU R128 render thread performed {fallback_rt_allocs} heap allocations (must be 0)"
    );
}
