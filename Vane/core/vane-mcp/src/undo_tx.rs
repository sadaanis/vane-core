//! Atomic Studio Undo transaction guard & audit logger for Vane MCP tool calls.

use vane_studio_app::{
    McpAuditRecord, StudioMcpAuditState, StudioUndoStack, UndoEntry, UndoTransaction,
};

/// Helper scoping a multi-step MCP action into a single atomic [`UndoTransaction`]
/// and recording an auditable [`McpAuditRecord`] inside [`StudioMcpAuditState`].
pub struct McpUndoGuard;

impl McpUndoGuard {
    /// Executes `op` inside an open atomic transaction (`label`, `actor`), commits on `Ok`,
    /// aborts & returns staged rollback entries on `Err`, and appends an audit record.
    ///
    /// # Errors
    /// Propagates the error returned by `op` after rolling back any staged partial undo entries.
    pub fn run_atomic<T, E>(
        undo: &mut StudioUndoStack,
        audit: &mut StudioMcpAuditState,
        tool_name: &str,
        caller: &str,
        summary: String,
        op: impl FnOnce(&mut StudioUndoStack) -> Result<T, E>,
    ) -> Result<(T, Option<UndoTransaction>), E> {
        undo.begin_transaction(format!("mcp:{tool_name}"), format!("vane-mcp:{caller}"));
        match op(undo) {
            Ok(val) => {
                let committed = undo.commit_transaction();
                audit.record_call(McpAuditRecord {
                    tool_name: tool_name.to_owned(),
                    caller: caller.to_owned(),
                    summary,
                    succeeded: true,
                    undo_tx_label: committed.as_ref().map(|t| t.label.clone()),
                });
                Ok((val, committed))
            }
            Err(err) => {
                let _aborted: Vec<UndoEntry> = undo.abort_transaction();
                audit.record_call(McpAuditRecord {
                    tool_name: tool_name.to_owned(),
                    caller: caller.to_owned(),
                    summary,
                    succeeded: false,
                    undo_tx_label: None,
                });
                Err(err)
            }
        }
    }
}
