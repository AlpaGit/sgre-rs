//! Error types for Squirrel 2.2.4 bytecode loading and VM execution.

use std::fmt;

use thiserror::Error;

/// Errors produced while decoding a Squirrel 2.2.4 binary closure stream.
#[derive(Debug, Error)]
pub enum BytecodeError {
    /// Unexpected end of input while reading the bytecode stream.
    #[error("unexpected end of bytecode stream at offset {offset} (needed {needed} bytes)")]
    UnexpectedEof { offset: usize, needed: usize },

    /// Missing or mismatched 16-bit stream tag (`0xFAFA`).
    #[error("invalid bytecode stream tag: expected 0xFAFA, got 0x{0:04X}")]
    InvalidStreamTag(u16),

    /// Stream was written with the opposite endianness (`0x52495153`).
    #[error("invalid endian closure stream")]
    InvalidEndian,

    /// Missing or mismatched closure header (`0x53514952`, `"RIQS"`).
    #[error("invalid closure header: expected 0x53514952, got 0x{0:08X}")]
    InvalidHeader(u32),

    /// Unsupported character size (only `sizeof(SQChar) == 1` is supported).
    #[error("unsupported SQChar size {0} (expected 1)")]
    UnsupportedCharSize(u32),

    /// Missing expected section marker (`PART` or `TAIL`).
    #[error("missing expected tag 0x{expected:08X} at offset {offset}, got 0x{actual:08X}")]
    InvalidTag {
        offset: usize,
        expected: u32,
        actual: u32,
    },

    /// Unsupported literal object type tag in `ReadObject`.
    #[error("unsupported serialized object type tag 0x{tag:08X} at offset {offset}")]
    UnsupportedObjectTag { offset: usize, tag: u32 },

    /// Invalid outer variable type code.
    #[error("invalid outer variable type {raw} at offset {offset}")]
    InvalidOuterVarType { offset: usize, raw: u32 },

    /// Invalid opcode byte outside `0x00..=0x3C`.
    #[error("invalid opcode 0x{opcode:02X} at instruction index {index}")]
    InvalidOpcode { index: usize, opcode: u8 },

    /// Negative or absurd count field in a function prototype.
    #[error("invalid count {value} for {field} at offset {offset}")]
    InvalidCount {
        offset: usize,
        field: &'static str,
        value: i32,
    },

    /// Non-UTF-8 string literal in bytecode stream.
    #[error("invalid UTF-8 string at offset {offset}: {source}")]
    InvalidUtf8 {
        offset: usize,
        #[source]
        source: std::str::Utf8Error,
    },

    /// Trailing unconsumed bytes after the `TAIL` marker.
    #[error("trailing {0} bytes after closure TAIL marker")]
    TrailingBytes(usize),
}

/// One frame in a VM stack trace attached to a runtime error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackFrameInfo {
    pub function: String,
    pub source: String,
    pub line: Option<i32>,
}

impl fmt::Display for StackFrameInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}", self.function, self.source)?;
        if let Some(line) = self.line {
            write!(f, ":{line}")?;
        }
        write!(f, ")")
    }
}

/// Runtime error returned by the Squirrel 2.2.4 VM.
#[derive(Debug, Error)]
pub enum VmError {
    /// Uncaught value thrown by Squirrel `throw` or raised by a runtime failure.
    #[error("squirrel runtime error: {message}")]
    Runtime {
        message: String,
        /// The raw thrown value formatted or kept via `Vm::last_error_value`.
        trace: Vec<StackFrameInfo>,
    },

    /// Call stack exceeded the configured maximum depth.
    #[error("call stack overflow (limit {limit})")]
    CallStackOverflow { limit: usize },

    /// Operand stack exceeded the configured maximum size.
    #[error("operand stack overflow (limit {limit})")]
    StackOverflow { limit: usize },

    /// Bytecode decoding failure when loading a script into the VM.
    #[error(transparent)]
    Bytecode(#[from] BytecodeError),
}

impl VmError {
    /// Creates a runtime error without a stack trace.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::Runtime {
            message: message.into(),
            trace: Vec::new(),
        }
    }

    /// Creates a runtime error with a captured stack trace.
    pub fn with_trace(message: impl Into<String>, trace: Vec<StackFrameInfo>) -> Self {
        Self::Runtime {
            message: message.into(),
            trace,
        }
    }
}
