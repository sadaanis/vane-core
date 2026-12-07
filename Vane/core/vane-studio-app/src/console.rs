//! Studio Console ring buffer & Bevy `0.20.1` `FallbackErrorHandler` fault-isolation bridge
//! ensuring playtest or ECS system failures log into the Studio Console rather than panicking the IDE.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};

use bevy::ecs::error::{BevyError, ErrorContext, FallbackErrorHandler};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

/// Console severity classification for Vane VANTAGE diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsoleSeverity {
    /// Informational lifecycle message.
    Info,
    /// Recoverable warning (asset fallback, budget threshold).
    Warn,
    /// Fault-isolated ECS / Wasm / Shader error.
    Error,
}

/// Single log line displayed inside the Vane VANTAGE Console drawer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsoleEntry {
    /// Severity level.
    pub severity: ConsoleSeverity,
    /// Originating subsystem or Bevy system name.
    pub source: String,
    /// Human-readable message.
    pub message: String,
}

static PENDING_FALLBACK_ERRORS: OnceLock<Mutex<VecDeque<ConsoleEntry>>> = OnceLock::new();

fn shared_error_queue() -> &'static Mutex<VecDeque<ConsoleEntry>> {
    PENDING_FALLBACK_ERRORS.get_or_init(|| Mutex::new(VecDeque::with_capacity(64)))
}

/// Global Bevy `FallbackErrorHandler` callback installed by [`install_studio_error_handler`].
/// Captures ECS system / observer errors without aborting the Studio process.
pub fn studio_fallback_error_handler(err: BevyError, ctx: ErrorContext) {
    let source = format!("{}:{}", ctx.kind(), ctx.name());
    let message = err.to_string();
    tracing::error!(%source, %message, "Studio fault-isolated Bevy error");
    if let Ok(mut queue) = shared_error_queue().lock() {
        if queue.len() >= 256 {
            queue.pop_front();
        }
        queue.push_back(ConsoleEntry {
            severity: ConsoleSeverity::Error,
            source,
            message,
        });
    }
}

/// Installs [`studio_fallback_error_handler`] as Bevy's active [`FallbackErrorHandler`] resource
/// and ensures [`StudioConsoleLog`] drains captured errors on every frame update.
pub fn install_studio_error_handler(app: &mut App) {
    app.init_resource::<StudioConsoleLog>();
    app.insert_resource(FallbackErrorHandler(studio_fallback_error_handler));
    app.add_systems(Last, drain_fallback_errors_system);
}

/// Drains queued fallback errors into [`StudioConsoleLog`].
pub fn drain_fallback_errors_system(mut console: ResMut<StudioConsoleLog>) {
    if let Ok(mut queue) = shared_error_queue().lock() {
        while let Some(entry) = queue.pop_front() {
            console.push_entry(entry);
        }
    }
}

/// Ring-buffered Studio Console log resource displayed in the bottom Console drawer.
#[derive(Resource, Debug, Clone)]
pub struct StudioConsoleLog {
    entries: VecDeque<ConsoleEntry>,
    max_entries: usize,
}

impl Default for StudioConsoleLog {
    fn default() -> Self {
        Self::with_capacity(512)
    }
}

impl StudioConsoleLog {
    /// Creates a ring buffer holding up to `max_entries` console lines.
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            max_entries: max_entries.max(16),
        }
    }

    /// Appends an entry, evicting the oldest entry if full.
    pub fn push_entry(&mut self, entry: ConsoleEntry) {
        if self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    /// Logs a structured line into the Console ring buffer.
    pub fn log(
        &mut self,
        severity: ConsoleSeverity,
        source: impl Into<String>,
        message: impl Into<String>,
    ) {
        self.push_entry(ConsoleEntry {
            severity,
            source: source.into(),
            message: message.into(),
        });
    }

    /// Returns all currently buffered console entries in chronological order.
    pub fn entries(&self) -> impl Iterator<Item = &ConsoleEntry> {
        self.entries.iter()
    }

    /// Drains any pending global Bevy [`FallbackErrorHandler`] records immediately.
    pub fn drain_pending_fallback_errors(&mut self) {
        if let Ok(mut queue) = shared_error_queue().lock() {
            while let Some(entry) = queue.pop_front() {
                self.push_entry(entry);
            }
        }
    }

    /// Returns total count of recorded errors (`ConsoleSeverity::Error`).
    pub fn error_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| e.severity == ConsoleSeverity::Error)
            .count()
    }

    /// Clears all buffered entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
