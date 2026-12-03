//! Framed CBOR-over-`IpcFrame` transport helper over any `Read + Write` OS pipe or socketpair.

use std::io::{Read, Write};

use serde::Serialize;
use serde::de::DeserializeOwned;
use vane_protocol::{IpcFrame, IpcMessageType};

use crate::SandboxError;

/// Wraps a synchronous bidirectional OS IPC descriptor (`socketpair` or Win32 Named Pipe).
pub struct FramedIpcStream<S> {
    stream: S,
}

impl<S: Read + Write> FramedIpcStream<S> {
    /// Wraps an open bidirectional stream.
    pub fn new(stream: S) -> Self {
        Self { stream }
    }

    /// Serializes `value` as CBOR inside an [`IpcFrame`] (`<= 4 MiB`) and flushes it.
    ///
    /// # Errors
    /// Returns [`SandboxError`] on CBOR encoding failure, `> 4 MiB` frame, or pipe write error.
    pub fn send_cbor<T: Serialize>(
        &mut self,
        msg_type: IpcMessageType,
        flags: u16,
        value: &T,
    ) -> Result<(), SandboxError> {
        let mut payload = Vec::with_capacity(256);
        ciborium::into_writer(value, &mut payload)
            .map_err(|err| SandboxError::Codec(err.to_string()))?;
        let frame = IpcFrame::try_new(msg_type, flags, payload)?;
        frame.write_to(&mut self.stream)?;
        self.stream.flush().map_err(vane_protocol::IpcError::from)?;
        Ok(())
    }

    /// Reads the next raw [`IpcFrame`] from the peer.
    ///
    /// # Errors
    /// Returns [`SandboxError::Ipc`] on EOF, malformed header, or frame `> 4 MiB`.
    pub fn recv_frame(&mut self) -> Result<IpcFrame, SandboxError> {
        Ok(IpcFrame::read_from(&mut self.stream)?)
    }

    /// Reads the next frame, asserts its `expected` message type, and decodes its CBOR payload.
    ///
    /// # Errors
    /// Returns [`SandboxError`] on unexpected frame type, CBOR decode failure, or EOF.
    pub fn recv_cbor<T: DeserializeOwned>(
        &mut self,
        expected: IpcMessageType,
    ) -> Result<T, SandboxError> {
        let frame = self.recv_frame()?;
        if frame.msg_type != expected {
            return Err(SandboxError::Codec(format!(
                "unexpected ipc frame type: expected {expected:?}, got {:?}",
                frame.msg_type
            )));
        }
        decode_cbor(&frame.payload)
    }
}

/// Decodes a CBOR payload slice into `T`.
///
/// # Errors
/// Returns [`SandboxError::Codec`] if CBOR deserialization fails.
pub fn decode_cbor<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, SandboxError> {
    ciborium::from_reader(bytes).map_err(|err| SandboxError::Codec(err.to_string()))
}
