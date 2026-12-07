//! Deterministic command-pattern Studio Undo/Redo stack with atomic batch transactions
//! shared across Studio UI actions and Phase 15 embedded Vane MCP transactions.

use std::collections::VecDeque;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

/// Single reversible editor or MCP state mutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoEntry {
    /// Logical target identifier (e.g. `"entity:42.transform.x"` or `"grading.exposure_ev"`).
    pub target_key: String,
    /// Value encoded as canonical JSON prior to mutation.
    pub before_json: serde_json::Value,
    /// Value encoded as canonical JSON after mutation.
    pub after_json: serde_json::Value,
}

/// Atomic group of one or more [`UndoEntry`] mutations committed as a single undo step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UndoTransaction {
    /// Human-readable action summary shown in Studio Edit menu and MCP Audit drawer.
    pub label: String,
    /// Actor originating this transaction (e.g. `"studio-user"` or `"vane-mcp:terrain_sculpt"`).
    pub actor: String,
    /// Ordered mutations executed within this transaction.
    pub entries: Vec<UndoEntry>,
}

/// Bounded Studio Undo/Redo history resource supporting atomic multi-op transactions.
#[derive(Resource, Debug, Clone)]
pub struct StudioUndoStack {
    undo_stack: VecDeque<UndoTransaction>,
    redo_stack: VecDeque<UndoTransaction>,
    max_history: usize,
    active_tx: Option<UndoTransaction>,
}

impl Default for StudioUndoStack {
    fn default() -> Self {
        Self::with_capacity(256)
    }
}

impl StudioUndoStack {
    /// Creates a stack retaining up to `max_history` committed transactions.
    pub fn with_capacity(max_history: usize) -> Self {
        Self {
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            max_history: max_history.max(1),
            active_tx: None,
        }
    }

    /// Begins an open atomic transaction; subsequent [`Self::record_entry`] calls batch into it
    /// until [`Self::commit_transaction`] or [`Self::abort_transaction`] is called.
    pub fn begin_transaction(&mut self, label: impl Into<String>, actor: impl Into<String>) {
        self.active_tx = Some(UndoTransaction {
            label: label.into(),
            actor: actor.into(),
            entries: Vec::new(),
        });
    }

    /// Records a single mutation either into the currently open atomic transaction or as its own
    /// standalone single-entry transaction.
    pub fn record_entry(&mut self, entry: UndoEntry) {
        if let Some(tx) = &mut self.active_tx {
            tx.entries.push(entry);
        } else {
            self.push_committed(UndoTransaction {
                label: entry.target_key.clone(),
                actor: "studio-user".to_owned(),
                entries: vec![entry],
            });
        }
    }

    /// Commits the open atomic transaction (no-op if empty) and clears redo history.
    pub fn commit_transaction(&mut self) -> Option<UndoTransaction> {
        let tx = self.active_tx.take()?;
        if tx.entries.is_empty() {
            return None;
        }
        let cloned = tx.clone();
        self.push_committed(tx);
        Some(cloned)
    }

    /// Discards the currently open uncommitted transaction and returns its staged entries in
    /// reverse order so callers can immediately revert partial mutations.
    pub fn abort_transaction(&mut self) -> Vec<UndoEntry> {
        let Some(mut tx) = self.active_tx.take() else {
            return Vec::new();
        };
        tx.entries.reverse();
        tx.entries
    }

    fn push_committed(&mut self, tx: UndoTransaction) {
        self.redo_stack.clear();
        if self.undo_stack.len() >= self.max_history {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(tx);
    }

    /// Pops the most recent transaction for reverting, moving it onto the redo stack and returning
    /// its entries in reverse chronological order.
    pub fn pop_undo(&mut self) -> Option<(String, Vec<UndoEntry>)> {
        let tx = self.undo_stack.pop_back()?;
        let label = tx.label.clone();
        let mut reverted = tx.entries.clone();
        reverted.reverse();
        self.redo_stack.push_back(tx);
        Some((label, reverted))
    }

    /// Re-applies the most recently undone transaction and returns its entries in forward order.
    pub fn pop_redo(&mut self) -> Option<(String, Vec<UndoEntry>)> {
        let tx = self.redo_stack.pop_back()?;
        let label = tx.label.clone();
        let forward = tx.entries.clone();
        self.undo_stack.push_back(tx);
        Some((label, forward))
    }

    /// Number of transactions currently available to undo.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// Number of transactions currently available to redo.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// Lists committed transaction labels from oldest to newest.
    pub fn history_labels(&self) -> Vec<&str> {
        self.undo_stack.iter().map(|t| t.label.as_str()).collect()
    }
}
