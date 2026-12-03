//! Lightweight 1 ms wall-clock epoch ticker thread for deterministic Wasmtime CPU interruption.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use wasmtime::Engine;

/// Background timer that increments a Wasmtime [`Engine`]'s epoch every `1 ms`.
///
/// Shuts down cleanly and joins the timer thread when dropped.
pub struct EpochTicker {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl EpochTicker {
    /// Spawns a dedicated `1 ms` epoch-increment thread bound to `engine`.
    ///
    /// # Panics
    /// Panics only if the operating system refuses to spawn the single host timer thread.
    pub fn spawn(engine: Engine) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("vane-wasm-epoch".to_owned())
            .spawn(move || {
                let interval = Duration::from_millis(1);
                while !stop_flag.load(Ordering::Relaxed) {
                    thread::sleep(interval);
                    engine.increment_epoch();
                }
            })
            .expect("failed to spawn vane-wasm-epoch timer thread");

        Self {
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for EpochTicker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
