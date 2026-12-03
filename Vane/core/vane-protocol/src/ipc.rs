//! Framed binary IPC protocol (`[u32 frame_len][u16 msg_type][u16 flags][payload]`, max 4 MiB)
//! used between the unprivileged outer Supervisor and the OS-jailed Worker process.

use std::io::{Read, Write};

use thiserror::Error;

/// Fixed 8-byte binary header length (`u32 frame_len + u16 msg_type + u16 flags`).
pub const IPC_HEADER_LEN: usize = 8;

/// Hard maximum IPC payload size (`4 MiB`) enforced on both Supervisor and Worker.
pub const MAX_IPC_FRAME_BYTES: usize = 4 * 1024 * 1024;

/// Errors returned when encoding or decoding an [`IpcFrame`].
#[derive(Debug, Error)]
pub enum IpcError {
    /// Payload size exceeds the hard `4 MiB` ceiling.
    #[error("ipc frame payload size {0} exceeds max {MAX_IPC_FRAME_BYTES} bytes")]
    FrameTooLarge(usize),
    /// Unknown message type discriminant.
    #[error("unknown ipc message type: 0x{0:04X}")]
    UnknownMessageType(u16),
    /// Underlying stream I/O failure.
    #[error("ipc transport i/o error: {0}")]
    Io(#[from] std::io::Error),
}

/// Discriminant identifying Supervisor <-> Worker IPC frame payloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum IpcMessageType {
    /// Supervisor -> Worker: initialize world with seed and module metadata.
    InitWorld = 0x0001,
    /// Worker -> Supervisor: worker booted, locked down, and ready for ticks.
    WorkerReady = 0x0002,
    /// Supervisor -> Worker: step simulation tick with batched client inputs.
    StepTick = 0x0003,
    /// Worker -> Supervisor: authoritative tick output, command buffer, and snapshots.
    TickResult = 0x0004,
    /// Supervisor -> Worker: request rollback state capture for an entity.
    SaveRollback = 0x0005,
    /// Supervisor -> Worker: restore rollback state bytes for an entity.
    LoadRollback = 0x0006,
    /// Bidirectional: quota-enforced server `redb`/`fjall` KV storage request or response.
    StorageRpc = 0x0007,
    /// Supervisor -> Worker: clean shutdown command.
    Shutdown = 0x00FF,
}

impl TryFrom<u16> for IpcMessageType {
    type Error = IpcError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0x0001 => Ok(Self::InitWorld),
            0x0002 => Ok(Self::WorkerReady),
            0x0003 => Ok(Self::StepTick),
            0x0004 => Ok(Self::TickResult),
            0x0005 => Ok(Self::SaveRollback),
            0x0006 => Ok(Self::LoadRollback),
            0x0007 => Ok(Self::StorageRpc),
            0x00FF => Ok(Self::Shutdown),
            other => Err(IpcError::UnknownMessageType(other)),
        }
    }
}

/// Single length-prefixed Supervisor/Worker binary IPC frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcFrame {
    /// Frame message type.
    pub msg_type: IpcMessageType,
    /// Protocol flags (compression, urgency, ack).
    pub flags: u16,
    /// Raw payload bytes (strictly `<= MAX_IPC_FRAME_BYTES`).
    pub payload: Vec<u8>,
}

impl IpcFrame {
    /// Constructs a validated [`IpcFrame`].
    ///
    /// # Errors
    /// Returns [`IpcError::FrameTooLarge`] if `payload.len() > MAX_IPC_FRAME_BYTES`.
    pub fn try_new(
        msg_type: IpcMessageType,
        flags: u16,
        payload: Vec<u8>,
    ) -> Result<Self, IpcError> {
        if payload.len() > MAX_IPC_FRAME_BYTES {
            return Err(IpcError::FrameTooLarge(payload.len()));
        }
        Ok(Self {
            msg_type,
            flags,
            payload,
        })
    }

    /// Writes the framed message into `writer` in little-endian wire order.
    ///
    /// # Errors
    /// Returns [`IpcError`] if the payload exceeds `4 MiB` or the writer fails.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<(), IpcError> {
        let len = self.payload.len();
        if len > MAX_IPC_FRAME_BYTES {
            return Err(IpcError::FrameTooLarge(len));
        }
        let Ok(len_u32) = u32::try_from(len) else {
            return Err(IpcError::FrameTooLarge(len));
        };
        let mut header = [0u8; IPC_HEADER_LEN];
        header[0..4].copy_from_slice(&len_u32.to_le_bytes());
        header[4..6].copy_from_slice(&(self.msg_type as u16).to_le_bytes());
        header[6..8].copy_from_slice(&self.flags.to_le_bytes());
        writer.write_all(&header)?;
        writer.write_all(&self.payload)?;
        Ok(())
    }

    /// Reads and validates a single framed message from `reader`.
    ///
    /// # Errors
    /// Returns [`IpcError`] on oversized frames, unknown opcodes, or stream EOF/I/O failures.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self, IpcError> {
        let mut header = [0u8; IPC_HEADER_LEN];
        reader.read_exact(&mut header)?;
        let len = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        if len > MAX_IPC_FRAME_BYTES {
            return Err(IpcError::FrameTooLarge(len));
        }
        let raw_type = u16::from_le_bytes([header[4], header[5]]);
        let msg_type = IpcMessageType::try_from(raw_type)?;
        let flags = u16::from_le_bytes([header[6], header[7]]);
        let mut payload = vec![0u8; len];
        reader.read_exact(&mut payload)?;
        Ok(Self {
            msg_type,
            flags,
            payload,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn ipc_frame_roundtrip_and_size_limit() {
        let frame =
            IpcFrame::try_new(IpcMessageType::StepTick, 0x0001, b"tick-42".to_vec()).unwrap();
        let mut buf = Vec::new();
        frame.write_to(&mut buf).unwrap();
        assert_eq!(buf.len(), IPC_HEADER_LEN + 7);

        let decoded = IpcFrame::read_from(&mut Cursor::new(&buf)).unwrap();
        assert_eq!(decoded, frame);

        let oversized = vec![0u8; MAX_IPC_FRAME_BYTES + 1];
        assert!(matches!(
            IpcFrame::try_new(IpcMessageType::TickResult, 0, oversized),
            Err(IpcError::FrameTooLarge(_))
        ));
    }
}
