//! Portable [`SaveStore`] for WebAssembly with deterministic JSON export/import and dirty-op
//! tracking for IndexedDB / `localStorage` persistence.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use m2_host::{Result as HostResult, SaveStore};
use thiserror::Error;

/// Current export envelope format identifier.
pub const SAVE_EXPORT_FORMAT: &str = "sgre-web-saves-v1";

/// Persistence operation emitted when the game writes or deletes a save slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SaveOp {
    Put {
        segment: String,
        file_id: String,
        /// Shared reference to immutable save payload (zero extra buffer copy).
        data: Arc<[u8]>,
    },
    Delete {
        segment: String,
        file_id: String,
    },
}

/// Errors returned when importing a save archive JSON payload.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SaveImportError {
    #[error("invalid JSON save payload: {0}")]
    InvalidJson(&'static str),
    #[error("unsupported save export format")]
    UnsupportedFormat,
    #[error("invalid base64 data in save entry")]
    InvalidBase64,
}

/// In-memory [`SaveStore`] backed by browser IndexedDB / `localStorage` synchronization.
///
/// Uses a `BTreeMap` so exported JSON backups always have deterministic key ordering.
#[derive(Default)]
pub struct WebSaveStore {
    blobs: BTreeMap<(String, String), Arc<[u8]>>,
    dirty_ops: Vec<SaveOp>,
}

impl WebSaveStore {
    /// Creates an empty [`WebSaveStore`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of stored save blobs.
    #[inline]
    pub fn len(&self) -> usize {
        self.blobs.len()
    }

    /// Returns `true` if no save blobs are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.blobs.is_empty()
    }

    /// Returns `true` if there are unpersisted save writes or deletes.
    #[inline]
    pub fn has_dirty_ops(&self) -> bool {
        !self.dirty_ops.is_empty()
    }

    /// Drains all pending persistence ops since the last flush.
    pub fn drain_dirty_ops(&mut self) -> Vec<SaveOp> {
        std::mem::take(&mut self.dirty_ops)
    }

    /// Drains pending persistence ops serialized as a JSON array for the JS persistence layer.
    pub fn drain_dirty_ops_json(&mut self) -> String {
        if self.dirty_ops.is_empty() {
            return String::from("[]");
        }
        let ops = std::mem::take(&mut self.dirty_ops);
        let mut out = String::with_capacity(ops.len() * 128 + 2);
        out.push('[');
        for (idx, op) in ops.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            match op {
                SaveOp::Put {
                    segment,
                    file_id,
                    data,
                } => {
                    out.push_str("{\"op\":\"put\",\"segment\":");
                    push_json_string(&mut out, segment);
                    out.push_str(",\"file_id\":");
                    push_json_string(&mut out, file_id);
                    out.push_str(",\"data_b64\":\"");
                    encode_base64_into(data, &mut out);
                    out.push_str("\"}");
                }
                SaveOp::Delete { segment, file_id } => {
                    out.push_str("{\"op\":\"delete\",\"segment\":");
                    push_json_string(&mut out, segment);
                    out.push_str(",\"file_id\":");
                    push_json_string(&mut out, file_id);
                    out.push('}');
                }
            }
        }
        out.push(']');
        out
    }

    /// Exports all stored save slots as a self-contained deterministic JSON string.
    pub fn export_json(&self) -> String {
        let mut out = String::with_capacity(self.blobs.len() * 256 + 64);
        out.push_str("{\"format\":\"");
        out.push_str(SAVE_EXPORT_FORMAT);
        out.push_str("\",\"entries\":[");
        for (idx, ((segment, file_id), data)) in self.blobs.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"segment\":");
            push_json_string(&mut out, segment);
            out.push_str(",\"file_id\":");
            push_json_string(&mut out, file_id);
            out.push_str(",\"data_b64\":\"");
            encode_base64_into(data, &mut out);
            out.push_str("\"}");
        }
        out.push_str("]}");
        out
    }

    /// Imports entries from a JSON string produced by [`Self::export_json`].
    ///
    /// When `mark_dirty` is `true`, imported entries are queued in `dirty_ops` so browser storage
    /// (IndexedDB / `localStorage`) is updated on the next flush.
    ///
    /// # Errors
    /// Returns [`SaveImportError`] if the JSON structure, format tag, or base64 payload is invalid.
    pub fn import_json(&mut self, json: &str, mark_dirty: bool) -> Result<usize, SaveImportError> {
        let trimmed = json.trim();
        if trimmed.is_empty() {
            return Ok(0);
        }
        let mut parser = JsonCursor::new(trimmed);
        let root_entries = parser.parse_save_envelope()?;
        let count = root_entries.len();
        for (segment, file_id, bytes) in root_entries {
            let arc: Arc<[u8]> = Arc::from(bytes.into_boxed_slice());
            if mark_dirty {
                self.dirty_ops.push(SaveOp::Put {
                    segment: segment.clone(),
                    file_id: file_id.clone(),
                    data: Arc::clone(&arc),
                });
            }
            self.blobs.insert((segment, file_id), arc);
        }
        Ok(count)
    }
}

impl SaveStore for WebSaveStore {
    fn load(&self, segment: &str, file_id: &str) -> HostResult<Option<Arc<[u8]>>> {
        Ok(self
            .blobs
            .get(&(segment.to_owned(), file_id.to_owned()))
            .map(Arc::clone))
    }

    fn save(&mut self, segment: &str, file_id: &str, data: &[u8]) -> HostResult<()> {
        let arc: Arc<[u8]> = Arc::from(data);
        let seg = segment.to_owned();
        let fid = file_id.to_owned();
        self.dirty_ops.push(SaveOp::Put {
            segment: seg.clone(),
            file_id: fid.clone(),
            data: Arc::clone(&arc),
        });
        self.blobs.insert((seg, fid), arc);
        Ok(())
    }

    fn delete(&mut self, segment: &str, file_id: &str) -> HostResult<()> {
        let key = (segment.to_owned(), file_id.to_owned());
        self.blobs.remove(&key);
        self.dirty_ops.push(SaveOp::Delete {
            segment: key.0,
            file_id: key.1,
        });
        Ok(())
    }

    fn exists(&self, segment: &str, file_id: &str) -> bool {
        self.blobs
            .contains_key(&(segment.to_owned(), file_id.to_owned()))
    }
}

/// Single-threaded shared handle to a [`WebSaveStore`] so both `m2_host::Host` and the browser
/// runtime can read, persist, export, and import saves without copying buffers.
#[derive(Clone, Default)]
pub struct SharedWebSaveStore {
    inner: Rc<RefCell<WebSaveStore>>,
}

impl SharedWebSaveStore {
    /// Creates a new shared handle wrapping `store`.
    pub fn new(store: WebSaveStore) -> Self {
        Self {
            inner: Rc::new(RefCell::new(store)),
        }
    }

    /// Returns a cloned `Rc` handle sharing the same underlying [`WebSaveStore`].
    #[inline]
    pub fn share(&self) -> Self {
        Self {
            inner: Rc::clone(&self.inner),
        }
    }

    /// Returns `true` if unpersisted save operations are pending.
    #[inline]
    pub fn has_dirty_ops(&self) -> bool {
        self.inner.borrow().has_dirty_ops()
    }

    /// Drains pending persistence operations serialized as JSON.
    pub fn drain_dirty_ops_json(&self) -> String {
        self.inner.borrow_mut().drain_dirty_ops_json()
    }

    /// Exports all stored saves as deterministic JSON.
    pub fn export_json(&self) -> String {
        self.inner.borrow().export_json()
    }

    /// Imports saves from a JSON payload exported by [`Self::export_json`].
    ///
    /// # Errors
    /// Propagates [`SaveImportError`] on invalid JSON, format tag, or base64 data.
    pub fn import_json(&self, json: &str, mark_dirty: bool) -> Result<usize, SaveImportError> {
        self.inner.borrow_mut().import_json(json, mark_dirty)
    }
}

impl SaveStore for SharedWebSaveStore {
    fn load(&self, segment: &str, file_id: &str) -> HostResult<Option<Arc<[u8]>>> {
        self.inner.borrow().load(segment, file_id)
    }

    fn save(&mut self, segment: &str, file_id: &str, data: &[u8]) -> HostResult<()> {
        self.inner.borrow_mut().save(segment, file_id, data)
    }

    fn delete(&mut self, segment: &str, file_id: &str) -> HostResult<()> {
        self.inner.borrow_mut().delete(segment, file_id)
    }

    fn exists(&self, segment: &str, file_id: &str) -> bool {
        self.inner.borrow().exists(segment, file_id)
    }
}

/// Appends a JSON-escaped quoted string to `out`.
pub(crate) fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encodes `input` as standard RFC 4648 base64 directly into `out`.
pub fn encode_base64_into(input: &[u8], out: &mut String) {
    out.reserve(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for chunk in &mut chunks {
        let n = (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(B64_TABLE[(n & 0x3f) as usize] as char);
    }
    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let n = u32::from(rem[0]) << 16;
            out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
            out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
            out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
            out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
}

/// Decodes standard RFC 4648 base64 into a freshly allocated `Vec<u8>`.
pub fn decode_base64(input: &str) -> Result<Vec<u8>, SaveImportError> {
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut pad = 0usize;

    for &b in bytes {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            quad[qlen] = 0;
            qlen += 1;
        } else {
            if pad > 0 {
                return Err(SaveImportError::InvalidBase64);
            }
            let val = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return Err(SaveImportError::InvalidBase64),
            };
            quad[qlen] = val;
            qlen += 1;
        }

        if qlen == 4 {
            let n = (u32::from(quad[0]) << 18)
                | (u32::from(quad[1]) << 12)
                | (u32::from(quad[2]) << 6)
                | u32::from(quad[3]);
            out.push(((n >> 16) & 0xff) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xff) as u8);
            }
            if pad == 0 {
                out.push((n & 0xff) as u8);
            }
            if pad > 2 {
                return Err(SaveImportError::InvalidBase64);
            }
            qlen = 0;
            pad = 0;
        }
    }

    if qlen != 0 {
        return Err(SaveImportError::InvalidBase64);
    }
    Ok(out)
}

struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s,
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), SaveImportError> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(SaveImportError::InvalidJson("unexpected token"))
        }
    }

    fn parse_string(&mut self) -> Result<String, SaveImportError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            // Fast O(N) scan of unescaped UTF-8 span directly from `&str` (no per-byte UTF-8 re-check).
            let span_start = self.pos;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b == b'"' || b == b'\\' {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > span_start {
                out.push_str(&self.src[span_start..self.pos]);
            }
            if self.pos >= self.bytes.len() {
                break;
            }
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or(SaveImportError::InvalidJson("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'u' => {
                            let hex = self
                                .bytes
                                .get(self.pos..self.pos + 4)
                                .ok_or(SaveImportError::InvalidJson("short unicode escape"))?;
                            self.pos += 4;
                            let hex_str = std::str::from_utf8(hex)
                                .map_err(|_| SaveImportError::InvalidJson("bad unicode escape"))?;
                            let code = u32::from_str_radix(hex_str, 16)
                                .map_err(|_| SaveImportError::InvalidJson("bad hex escape"))?;
                            let ch = char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER);
                            out.push(ch);
                        }
                        _ => return Err(SaveImportError::InvalidJson("unknown escape")),
                    }
                }
                _ => unreachable!("inner scan stops only on '\"' or '\\\\'"),
            }
        }
        Err(SaveImportError::InvalidJson("unterminated string"))
    }

    fn skip_value(&mut self) -> Result<(), SaveImportError> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(SaveImportError::InvalidJson("malformed object")),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(SaveImportError::InvalidJson("malformed array")),
                    }
                }
            }
            Some(_) => {
                while self.pos < self.bytes.len()
                    && !matches!(
                        self.bytes[self.pos],
                        b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t'
                    )
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(SaveImportError::InvalidJson("unexpected eof")),
        }
    }

    fn parse_save_envelope(&mut self) -> Result<Vec<(String, String, Vec<u8>)>, SaveImportError> {
        self.expect_byte(b'{')?;
        let mut format_ok = false;
        let mut entries = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Err(SaveImportError::UnsupportedFormat);
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "format" => {
                    let fmt = self.parse_string()?;
                    if fmt != SAVE_EXPORT_FORMAT {
                        return Err(SaveImportError::UnsupportedFormat);
                    }
                    format_ok = true;
                }
                "entries" => {
                    entries = self.parse_entries_array()?;
                }
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(SaveImportError::InvalidJson("expected ',' or '}'")),
            }
        }
        if !format_ok {
            return Err(SaveImportError::UnsupportedFormat);
        }
        Ok(entries)
    }

    fn parse_entries_array(&mut self) -> Result<Vec<(String, String, Vec<u8>)>, SaveImportError> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_entry_object()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(SaveImportError::InvalidJson("expected ',' or ']'")),
            }
        }
    }

    fn parse_entry_object(&mut self) -> Result<(String, String, Vec<u8>), SaveImportError> {
        self.expect_byte(b'{')?;
        let mut segment = None;
        let mut file_id = None;
        let mut data_b64 = None;
        if self.peek() == Some(b'}') {
            return Err(SaveImportError::InvalidJson("empty entry object"));
        }
        loop {
            let key = self.parse_string()?;
            self.expect_byte(b':')?;
            match key.as_str() {
                "segment" => segment = Some(self.parse_string()?),
                "file_id" => file_id = Some(self.parse_string()?),
                "data_b64" => data_b64 = Some(self.parse_string()?),
                _ => self.skip_value()?,
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(SaveImportError::InvalidJson("expected ',' or '}' in entry")),
            }
        }
        let seg = segment.ok_or(SaveImportError::InvalidJson("missing segment"))?;
        let fid = file_id.ok_or(SaveImportError::InvalidJson("missing file_id"))?;
        let b64 = data_b64.ok_or(SaveImportError::InvalidJson("missing data_b64"))?;
        let bytes = decode_base64(&b64)?;
        Ok((seg, fid, bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_store_crud_dirty_ops_and_json_roundtrip() {
        let mut store = WebSaveStore::new();
        assert!(store.is_empty());

        store.save("system", "global", &[0, 1, 2, 255]).unwrap();
        store.save("slot", "save_01", b"El Psy Kongroo").unwrap();
        assert_eq!(store.len(), 2);
        assert!(store.exists("slot", "save_01"));
        assert_eq!(
            store.load("slot", "save_01").unwrap().as_deref(),
            Some(b"El Psy Kongroo".as_slice())
        );

        let ops_json = store.drain_dirty_ops_json();
        assert!(ops_json.contains("\"op\":\"put\""));
        assert!(ops_json.contains("\"file_id\":\"save_01\""));
        assert!(!store.has_dirty_ops());

        let exported = store.export_json();
        assert!(exported.contains(SAVE_EXPORT_FORMAT));

        store.delete("slot", "save_01").unwrap();
        assert!(!store.exists("slot", "save_01"));
        assert_eq!(store.drain_dirty_ops().len(), 1);

        let mut restored = WebSaveStore::new();
        let imported = restored.import_json(&exported, true).unwrap();
        assert_eq!(imported, 2);
        assert_eq!(
            restored.load("system", "global").unwrap().as_deref(),
            Some([0u8, 1, 2, 255].as_slice())
        );
        assert_eq!(
            restored.load("slot", "save_01").unwrap().as_deref(),
            Some(b"El Psy Kongroo".as_slice())
        );
        assert!(restored.has_dirty_ops());
    }

    #[test]
    fn base64_roundtrip_all_padding_lengths() {
        for len in 0..=16usize {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let mut enc = String::new();
            encode_base64_into(&data, &mut enc);
            let dec = decode_base64(&enc).unwrap();
            assert_eq!(dec, data);
        }
        assert_eq!(decode_base64("!!!"), Err(SaveImportError::InvalidBase64));
    }

    #[test]
    fn import_rejects_wrong_format() {
        let mut store = WebSaveStore::new();
        assert_eq!(
            store.import_json("{\"format\":\"wrong\",\"entries\":[]}", false),
            Err(SaveImportError::UnsupportedFormat)
        );
    }

    #[test]
    fn import_large_save_is_linear_time() {
        let mut store = WebSaveStore::new();
        // Simulate a 1 MiB binary syssave (~1.33 MiB base64 JSON payload).
        let big: Vec<u8> = (0..(1024 * 1024)).map(|i| (i & 0xff) as u8).collect();
        store.save("syssave", "0", &big).unwrap();
        let exported = store.export_json();

        let t0 = std::time::Instant::now();
        let mut restored = WebSaveStore::new();
        let count = restored.import_json(&exported, false).unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(count, 1);
        assert_eq!(
            restored.load("syssave", "0").unwrap().unwrap().as_ref(),
            big.as_slice()
        );
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "importing a 1 MiB save took too long ({elapsed:?}), O(N^2) regression?"
        );
    }
}
