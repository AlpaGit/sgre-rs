//! Portable save storage (`SaveStore`), binary `Struct` / `StructValue` / `StructRaw`,
//! and `BackupManager` / `BackupSegment` / `AdvBackupManager` / `AdvBackupSegment`.
//!
//! Verified against `sgre_steam.exe`:
//! - `Struct` (`0x14023e510`): `getRoot`, `getRootSize`, `clear`, `purge`, `serialize`,
//!   `unserialize`, `dup`, `_cmp`.
//! - `StructValue` (`0x14023ef10`): `len`, `_get`, `_set`, `_nexti`, `_exist`, `_typeof`,
//!   `countFlags`, `andFlags`, `orFlags`, `getValue`, `storeBinary`, `restoreBinary`, `clear`.
//! - `StructRaw` (`0x14023ec50`).
//! - `BackupManager` (`0x14028b8b0`), `BackupSegment` (`0x14028c330`),
//!   `AdvBackupManager` (`0x14007a8a0`), `AdvBackupSegment` (`0x14007ba60`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use m2_archive::ValueRef;
use m2_squirrel::{ClassRef, NativeClassBuilder, SqClass, SqString, Table, Value, Vm, VmError};

use crate::error::Result;
use crate::psb_bridge::{BinaryData, PsbClasses, PsbObjectData, PsbValueData};

/// Platform-independent persistence backend for save segments (system data + save slots).
pub trait SaveStore {
    /// Loads a save blob by `(segment_id, file_id)`, returning `Ok(None)` if not yet created.
    ///
    /// # Errors
    /// Returns an error on storage I/O failure.
    fn load(&self, segment: &str, file_id: &str) -> Result<Option<Arc<[u8]>>>;

    /// Writes a save blob by `(segment_id, file_id)`.
    ///
    /// # Errors
    /// Returns an error on storage I/O failure.
    fn save(&mut self, segment: &str, file_id: &str, data: &[u8]) -> Result<()>;

    /// Deletes a save blob by `(segment_id, file_id)`.
    ///
    /// # Errors
    /// Returns an error on storage I/O failure.
    fn delete(&mut self, segment: &str, file_id: &str) -> Result<()>;

    /// Returns `true` if a save blob exists for `(segment_id, file_id)`.
    fn exists(&self, segment: &str, file_id: &str) -> bool;
}

/// Pure in-memory [`SaveStore`] for unit tests, headless runs, and WASM.
#[derive(Default)]
pub struct MemorySaveStore {
    blobs: HashMap<(String, String), Arc<[u8]>>,
}

impl MemorySaveStore {
    /// Creates an empty in-memory save store.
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
}

impl SaveStore for MemorySaveStore {
    fn load(&self, segment: &str, file_id: &str) -> Result<Option<Arc<[u8]>>> {
        Ok(self
            .blobs
            .get(&(segment.to_owned(), file_id.to_owned()))
            .map(Arc::clone))
    }

    fn save(&mut self, segment: &str, file_id: &str, data: &[u8]) -> Result<()> {
        self.blobs
            .insert((segment.to_owned(), file_id.to_owned()), Arc::from(data));
        Ok(())
    }

    fn delete(&mut self, segment: &str, file_id: &str) -> Result<()> {
        self.blobs.remove(&(segment.to_owned(), file_id.to_owned()));
        Ok(())
    }

    fn exists(&self, segment: &str, file_id: &str) -> bool {
        self.blobs
            .contains_key(&(segment.to_owned(), file_id.to_owned()))
    }
}

// ============================================================================
// Structured binary node model (`Struct` / `StructValue`)
// ============================================================================

/// Mutable schema-typed node stored inside an M2LIB `Struct`.
#[derive(Debug, Clone, PartialEq)]
pub enum StructNode {
    Bool(bool),
    Int(i32),
    Float(f32),
    String {
        value: String,
        max_bytes: usize,
    },
    Flags {
        bits: Vec<bool>,
    },
    Stream {
        bytes: Vec<u8>,
        max_bytes: usize,
    },
    Array(Vec<StructNode>),
    /// Preserves insertion order for deterministic `_nexti` and compact serialization.
    Table(Vec<(String, StructNode)>),
}

impl StructNode {
    /// Resets this node (and all children) to zero/default values while preserving schema.
    pub fn clear(&mut self) {
        match self {
            Self::Bool(b) => *b = false,
            Self::Int(i) => *i = 0,
            Self::Float(f) => *f = 0.0,
            Self::String { value, .. } => value.clear(),
            Self::Flags { bits } => bits.fill(false),
            Self::Stream { bytes, .. } => bytes.clear(),
            Self::Array(items) => {
                for item in items {
                    item.clear();
                }
            }
            Self::Table(entries) => {
                for (_, v) in entries {
                    v.clear();
                }
            }
        }
    }

    /// Approximate binary footprint in bytes (`getRootSize`).
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Bool(_) => 1,
            Self::Int(_) | Self::Float(_) => 4,
            Self::String { max_bytes, value } => (*max_bytes).max(value.len() + 1),
            Self::Flags { bits } => bits.len().div_ceil(8),
            Self::Stream { max_bytes, bytes } => (*max_bytes).max(bytes.len()),
            Self::Array(items) => items.iter().map(Self::byte_size).sum(),
            Self::Table(entries) => entries.iter().map(|(_, v)| v.byte_size()).sum(),
        }
    }

    /// Compact binary serialization (`Struct.serialize`).
    pub fn serialize_into(&self, out: &mut Vec<u8>) {
        match self {
            Self::Bool(b) => {
                out.push(1);
                out.push(u8::from(*b));
            }
            Self::Int(i) => {
                out.push(2);
                out.extend_from_slice(&i.to_le_bytes());
            }
            Self::Float(f) => {
                out.push(3);
                out.extend_from_slice(&f.to_le_bytes());
            }
            Self::String { value, .. } => {
                out.push(4);
                let b = value.as_bytes();
                out.extend_from_slice(&(b.len() as u32).to_le_bytes());
                out.extend_from_slice(b);
            }
            Self::Flags { bits } => {
                out.push(5);
                out.extend_from_slice(&(bits.len() as u32).to_le_bytes());
                let byte_len = bits.len().div_ceil(8);
                let start = out.len();
                out.resize(start + byte_len, 0);
                for (i, &bit) in bits.iter().enumerate() {
                    if bit {
                        out[start + (i >> 3)] |= 1 << (i & 7);
                    }
                }
            }
            Self::Stream { bytes, .. } => {
                out.push(6);
                out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
                out.extend_from_slice(bytes);
            }
            Self::Array(items) => {
                out.push(7);
                out.extend_from_slice(&(items.len() as u32).to_le_bytes());
                for item in items {
                    item.serialize_into(out);
                }
            }
            Self::Table(entries) => {
                out.push(8);
                out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
                for (k, v) in entries {
                    let kb = k.as_bytes();
                    out.extend_from_slice(&(kb.len() as u16).to_le_bytes());
                    out.extend_from_slice(kb);
                    v.serialize_into(out);
                }
            }
        }
    }

    /// Restores values from a compact binary stream produced by [`Self::serialize_into`].
    pub fn unserialize_from(&mut self, data: &[u8], pos: &mut usize) -> bool {
        let Some(&tag) = data.get(*pos) else {
            return false;
        };
        *pos += 1;
        match (tag, self) {
            (1, Self::Bool(b)) => {
                let Some(&v) = data.get(*pos) else {
                    return false;
                };
                *pos += 1;
                *b = v != 0;
                true
            }
            (2, Self::Int(i)) => {
                let Some(slice) = data.get(*pos..*pos + 4) else {
                    return false;
                };
                *pos += 4;
                *i = i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                true
            }
            (3, Self::Float(f)) => {
                let Some(slice) = data.get(*pos..*pos + 4) else {
                    return false;
                };
                *pos += 4;
                *f = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
                true
            }
            (4, Self::String { value, .. }) => {
                let Some(len) = read_u32_at(data, pos) else {
                    return false;
                };
                let Some(slice) = data.get(*pos..*pos + len as usize) else {
                    return false;
                };
                *pos += len as usize;
                *value = String::from_utf8_lossy(slice).into_owned();
                true
            }
            (5, Self::Flags { bits }) => {
                let Some(bit_count) = read_u32_at(data, pos) else {
                    return false;
                };
                let byte_len = (bit_count as usize).div_ceil(8);
                let Some(slice) = data.get(*pos..*pos + byte_len) else {
                    return false;
                };
                *pos += byte_len;
                let n = bits.len().min(bit_count as usize);
                bits.fill(false);
                for (i, slot) in bits.iter_mut().enumerate().take(n) {
                    *slot = (slice[i >> 3] & (1 << (i & 7))) != 0;
                }
                true
            }
            (6, Self::Stream { bytes, .. }) => {
                let Some(len) = read_u32_at(data, pos) else {
                    return false;
                };
                let Some(slice) = data.get(*pos..*pos + len as usize) else {
                    return false;
                };
                *pos += len as usize;
                bytes.clear();
                bytes.extend_from_slice(slice);
                true
            }
            (7, Self::Array(items)) => {
                let Some(count) = read_u32_at(data, pos) else {
                    return false;
                };
                for idx in 0..count as usize {
                    if let Some(slot) = items.get_mut(idx) {
                        if !slot.unserialize_from(data, pos) {
                            return false;
                        }
                    } else if !skip_serialized_node(data, pos) {
                        return false;
                    }
                }
                true
            }
            (8, Self::Table(entries)) => {
                let Some(count) = read_u32_at(data, pos) else {
                    return false;
                };
                for _ in 0..count {
                    let Some(klen_slice) = data.get(*pos..*pos + 2) else {
                        return false;
                    };
                    *pos += 2;
                    let klen = u16::from_le_bytes([klen_slice[0], klen_slice[1]]) as usize;
                    let Some(kslice) = data.get(*pos..*pos + klen) else {
                        return false;
                    };
                    *pos += klen;
                    let key = String::from_utf8_lossy(kslice);
                    if let Some((_, slot)) = entries.iter_mut().find(|(k, _)| k.as_str() == key) {
                        if !slot.unserialize_from(data, pos) {
                            return false;
                        }
                    } else if !skip_serialized_node(data, pos) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn get_by_path(&self, path: &[StructStep]) -> Option<&Self> {
        let mut cur = self;
        for step in path {
            cur = match (cur, step) {
                (Self::Table(entries), StructStep::Key(k)) => {
                    entries.iter().find(|(ek, _)| ek == k).map(|(_, v)| v)?
                }
                (Self::Array(items), StructStep::Index(i)) => items.get(*i)?,
                _ => return None,
            };
        }
        Some(cur)
    }

    fn get_by_path_mut(&mut self, path: &[StructStep]) -> Option<&mut Self> {
        let mut cur = self;
        for step in path {
            cur = match (cur, step) {
                (Self::Table(entries), StructStep::Key(k)) => {
                    entries.iter_mut().find(|(ek, _)| ek == k).map(|(_, v)| v)?
                }
                (Self::Array(items), StructStep::Index(i)) => items.get_mut(*i)?,
                _ => return None,
            };
        }
        Some(cur)
    }
}

fn read_u32_at(data: &[u8], pos: &mut usize) -> Option<u32> {
    let slice = data.get(*pos..*pos + 4)?;
    *pos += 4;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn skip_serialized_node(data: &[u8], pos: &mut usize) -> bool {
    let Some(&tag) = data.get(*pos) else {
        return false;
    };
    *pos += 1;
    match tag {
        1 => {
            *pos += 1;
            *pos <= data.len()
        }
        2 | 3 => {
            *pos += 4;
            *pos <= data.len()
        }
        4 | 6 => {
            let Some(len) = read_u32_at(data, pos) else {
                return false;
            };
            *pos += len as usize;
            *pos <= data.len()
        }
        5 => {
            let Some(bits) = read_u32_at(data, pos) else {
                return false;
            };
            *pos += (bits as usize).div_ceil(8);
            *pos <= data.len()
        }
        7 => {
            let Some(count) = read_u32_at(data, pos) else {
                return false;
            };
            (0..count).all(|_| skip_serialized_node(data, pos))
        }
        8 => {
            let Some(count) = read_u32_at(data, pos) else {
                return false;
            };
            for _ in 0..count {
                let Some(ks) = data.get(*pos..*pos + 2) else {
                    return false;
                };
                *pos += 2 + u16::from_le_bytes([ks[0], ks[1]]) as usize;
                if *pos > data.len() || !skip_serialized_node(data, pos) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Builds a [`StructNode`] tree from an M2LIB schema definition (PSB object or Squirrel Table).
///
/// Supports M2LIB `config/backup.psb` schema definitions:
/// - Type references by name into `types_dict` (e.g. `root`, `system`, `slot`, etc.)
/// - Primitive types (`bool`, `int8`/`uint8`/`int16`/`uint16`/`int32`/`uint32`/`integer`/`int`,
///   `float`/`float32`, `string`, `flags`/`bit`, `stream`/`binary`/`raw`)
/// - Arrays (`["int32", count]` or `{ type = "array", ... }` or fixed-size `[elem_spec, count]`)
/// - Objects / structs (`{ field = spec, ... }` or `[["field", spec], ...]`).
fn build_struct_from_value(schema: &Value, root_name: &str) -> StructNode {
    if let Some(inst) = schema.as_instance() {
        let guard = inst.borrow();
        if let Some(psb_val) = guard.userdata_ref::<PsbValueData>() {
            if let Ok((psb, cur)) = psb_val.resolve() {
                if let Some(root_obj) = cur.as_object() {
                    if let Ok(Some(root_spec)) = root_obj.get(root_name) {
                        return build_from_psb_spec(root_spec, Some(root_obj), psb, 0);
                    }
                    return build_from_psb_spec(cur, Some(root_obj), psb, 0);
                }
                return build_from_psb_spec(cur, None, psb, 0);
            }
        }
        if let Some(psb_obj) = guard.userdata_ref::<PsbObjectData>() {
            if let Ok(psb) = psb_obj.psb() {
                if let Ok(root) = psb.root() {
                    if let Some(root_obj) = root.as_object() {
                        if let Ok(Some(root_spec)) = root_obj.get(root_name) {
                            return build_from_psb_spec(root_spec, Some(root_obj), psb, 0);
                        }
                        return build_from_psb_spec(root, Some(root_obj), psb, 0);
                    }
                }
            }
        }
    }
    if let Some(tbl) = schema.as_table() {
        let root_spec = tbl
            .borrow()
            .raw_get_str(root_name)
            .unwrap_or_else(|| schema.clone());
        return build_from_sq_spec(&root_spec, Some(tbl), 0);
    }
    StructNode::Table(Vec::new())
}

fn build_from_psb_spec(
    spec: ValueRef<'_>,
    defs: Option<m2_archive::ObjectRef<'_>>,
    psb: m2_archive::PsbRef<'_>,
    depth: usize,
) -> StructNode {
    if depth > 32 {
        return StructNode::Int(0);
    }
    match spec {
        ValueRef::String(s) => build_named_type(s, None, defs, psb, depth),
        ValueRef::List(list) => {
            // M2LIB backup schema uses lists in two ways:
            // 1) Type descriptor: ["uint32"], ["string", 64], ["flags", 1024], ["stream", 4096], ["TypeName", count]
            // 2) Struct member list: [["name", type_spec], ...] or ["name", type_spec, ...]
            if list.is_empty() {
                return StructNode::Array(Vec::new());
            }
            if let Ok(Some(first)) = list.get(0) {
                // M2LIB compiled backup.psb numeric type codes (verified at `sgre_steam.exe` `0x1404ef9d0`):
                //  1: bool/u8, 2: i8/u8, 3: i16, 4: i32, 5: f32
                //  6: [6, max_bytes] UTF-8 string, 7: [7, max_chars] wide string
                //  8: [8, "StructName"] nested struct
                //  9: [9, bit_count] bitflags, 10: [10, byte_len] binary stream
                // 11..=13: [code, count] scalar arrays (bool/int/float)
                // 14..=15: [code, max_len, count] string arrays
                // 16: [16, "StructName", count] nested struct array
                if let Some(code) = first.as_i64() {
                    let arg1_int = list
                        .get(1)
                        .ok()
                        .flatten()
                        .and_then(|v| v.as_i64())
                        .map(|n| n.max(0) as usize);
                    let arg1_str = list.get(1).ok().flatten().and_then(|v| v.as_str());
                    let arg2_int = list
                        .get(2)
                        .ok()
                        .flatten()
                        .and_then(|v| v.as_i64())
                        .map(|n| n.max(0) as usize);
                    match code {
                        1 => return StructNode::Bool(false),
                        2..=4 => return StructNode::Int(0),
                        5 => return StructNode::Float(0.0),
                        6 | 7 => {
                            return StructNode::String {
                                value: String::new(),
                                max_bytes: arg1_int.unwrap_or(256),
                            };
                        }
                        8 => {
                            if let Some(name) = arg1_str {
                                return build_named_type(name, None, defs, psb, depth + 1);
                            }
                            return StructNode::Table(Vec::new());
                        }
                        9 => {
                            return StructNode::Flags {
                                bits: vec![false; arg1_int.unwrap_or(32)],
                            };
                        }
                        10 => {
                            return StructNode::Stream {
                                bytes: Vec::new(),
                                max_bytes: arg1_int.unwrap_or(4096),
                            };
                        }
                        11 => {
                            return StructNode::Array(vec![
                                StructNode::Bool(false);
                                arg1_int.unwrap_or(0)
                            ]);
                        }
                        12 => {
                            return StructNode::Array(vec![
                                StructNode::Int(0);
                                arg1_int.unwrap_or(0)
                            ]);
                        }
                        13 => {
                            return StructNode::Array(vec![
                                StructNode::Float(0.0);
                                arg1_int.unwrap_or(0)
                            ]);
                        }
                        14 | 15 => {
                            let elem = StructNode::String {
                                value: String::new(),
                                max_bytes: arg1_int.unwrap_or(64),
                            };
                            return StructNode::Array(vec![elem; arg2_int.unwrap_or(0)]);
                        }
                        16 => {
                            let count = arg2_int.unwrap_or(0);
                            if let Some(name) = arg1_str {
                                return build_named_type(name, Some(count), defs, psb, depth + 1);
                            }
                            return StructNode::Array(Vec::new());
                        }
                        _ => {}
                    }
                }
                if let Some(first_str) = first.as_str() {
                    let count = list
                        .get(1)
                        .ok()
                        .flatten()
                        .and_then(|v| v.as_i64())
                        .map(|n| n.max(0) as usize);
                    // Check if it's a primitive type or a named struct type in `defs`
                    if is_primitive_type_name(first_str)
                        || defs.is_some_and(|d| matches!(d.get(first_str), Ok(Some(_))))
                    {
                        return build_named_type(first_str, count, defs, psb, depth);
                    }
                }
                // List of [field_name, field_spec] pairs -> Struct Table!
                if let Some(pair) = first.as_list() {
                    if pair.len() >= 2
                        && pair
                            .get(0)
                            .ok()
                            .flatten()
                            .and_then(|v| v.as_str())
                            .is_some()
                    {
                        let mut entries = Vec::with_capacity(list.len());
                        for item in list.iter().flatten() {
                            if let Some(p) = item.as_list() {
                                if let (Ok(Some(k)), Ok(Some(v))) = (p.get(0), p.get(1)) {
                                    if let Some(kstr) = k.as_str() {
                                        let node = if p.len() >= 3 {
                                            // [name, type, count]
                                            let cnt = p
                                                .get(2)
                                                .ok()
                                                .flatten()
                                                .and_then(|c| c.as_i64())
                                                .map(|n| n.max(0) as usize);
                                            if let Some(tname) = v.as_str() {
                                                build_named_type(tname, cnt, defs, psb, depth + 1)
                                            } else {
                                                let elem =
                                                    build_from_psb_spec(v, defs, psb, depth + 1);
                                                if let Some(n) = cnt {
                                                    StructNode::Array(vec![elem; n])
                                                } else {
                                                    elem
                                                }
                                            }
                                        } else {
                                            build_from_psb_spec(v, defs, psb, depth + 1)
                                        };
                                        entries.push((kstr.to_owned(), node));
                                    }
                                }
                            }
                        }
                        return StructNode::Table(entries);
                    }
                }
            }
            // Generic array of elements
            let mut arr = Vec::with_capacity(list.len());
            for item in list.iter().flatten() {
                arr.push(build_from_psb_spec(item, defs, psb, depth + 1));
            }
            StructNode::Array(arr)
        }
        ValueRef::Object(obj) => {
            // Check if this is a typed descriptor `{ type: "...", size/count/length: N, members: ... }`
            if let Ok(Some(ValueRef::String(tname))) = obj.get("type") {
                let count = obj
                    .get("count")
                    .ok()
                    .flatten()
                    .or_else(|| obj.get("size").ok().flatten())
                    .or_else(|| obj.get("length").ok().flatten())
                    .and_then(|v| v.as_i64())
                    .map(|n| n.max(0) as usize);
                if tname == "array" {
                    let n = count.unwrap_or(0);
                    let elem = obj
                        .get("element")
                        .ok()
                        .flatten()
                        .or_else(|| obj.get("value").ok().flatten())
                        .map_or(StructNode::Int(0), |e| {
                            build_from_psb_spec(e, defs, psb, depth + 1)
                        });
                    return StructNode::Array(vec![elem; n]);
                }
                if is_primitive_type_name(tname)
                    || defs.is_some_and(|d| matches!(d.get(tname), Ok(Some(_))))
                {
                    return build_named_type(tname, count, defs, psb, depth + 1);
                }
            }
            let mut entries = Vec::with_capacity(obj.len());
            let _ = obj.for_each_entry(|k, v| {
                entries.push((k.to_owned(), build_from_psb_spec(v, defs, psb, depth + 1)));
                Ok(())
            });
            StructNode::Table(entries)
        }
        ValueRef::Bool(b) => StructNode::Bool(b),
        ValueRef::Int(i) => StructNode::Int(i as i32),
        ValueRef::Float(f) => StructNode::Float(f),
        ValueRef::Double(d) => StructNode::Float(d as f32),
        ValueRef::Null | ValueRef::Resource(_) | ValueRef::ExtraResource(_) => StructNode::Int(0),
    }
}

fn is_primitive_type_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "bool"
            | "boolean"
            | "bit"
            | "flag"
            | "flags"
            | "int"
            | "integer"
            | "int8"
            | "uint8"
            | "sint8"
            | "byte"
            | "char"
            | "uchar"
            | "int16"
            | "uint16"
            | "sint16"
            | "short"
            | "ushort"
            | "int32"
            | "uint32"
            | "sint32"
            | "long"
            | "ulong"
            | "int64"
            | "uint64"
            | "float"
            | "float32"
            | "double"
            | "string"
            | "str"
            | "stream"
            | "binary"
            | "raw"
            | "bytes"
    )
}

fn build_named_type(
    name: &str,
    count: Option<usize>,
    defs: Option<m2_archive::ObjectRef<'_>>,
    psb: m2_archive::PsbRef<'_>,
    depth: usize,
) -> StructNode {
    match name.to_ascii_lowercase().as_str() {
        "flags" | "flag" | "bit" => StructNode::Flags {
            bits: vec![false; count.unwrap_or(32)],
        },
        "string" | "str" => StructNode::String {
            value: String::new(),
            max_bytes: count.unwrap_or(256),
        },
        "stream" | "binary" | "raw" | "bytes" => StructNode::Stream {
            bytes: Vec::new(),
            max_bytes: count.unwrap_or(4096),
        },
        "bool" | "boolean" => match count {
            Some(n) => StructNode::Array(vec![StructNode::Bool(false); n]),
            None => StructNode::Bool(false),
        },
        "float" | "float32" | "double" => match count {
            Some(n) => StructNode::Array(vec![StructNode::Float(0.0); n]),
            None => StructNode::Float(0.0),
        },
        "int" | "integer" | "int8" | "uint8" | "sint8" | "byte" | "char" | "uchar" | "int16"
        | "uint16" | "sint16" | "short" | "ushort" | "int32" | "uint32" | "sint32" | "long"
        | "ulong" | "int64" | "uint64" => match count {
            Some(n) => StructNode::Array(vec![StructNode::Int(0); n]),
            None => StructNode::Int(0),
        },
        _ => {
            if let Some(d) = defs {
                if let Ok(Some(spec)) = d.get(name) {
                    let elem = build_from_psb_spec(spec, defs, psb, depth + 1);
                    return match count {
                        Some(n) => StructNode::Array(vec![elem; n]),
                        None => elem,
                    };
                }
            }
            StructNode::Table(Vec::new())
        }
    }
}

fn build_from_sq_spec(spec: &Value, defs: Option<&Rc<RefCell<Table>>>, depth: usize) -> StructNode {
    if depth > 32 {
        return StructNode::Int(0);
    }
    match spec {
        Value::Bool(b) => StructNode::Bool(*b),
        Value::Int(i) => StructNode::Int(*i),
        Value::Float(f) => StructNode::Float(*f),
        Value::String(s) => build_named_sq_type(s.as_str(), None, defs, depth),
        Value::Array(arr) => {
            let guard = arr.borrow();
            if let Some(first_str) = guard.first().and_then(Value::as_str) {
                let cnt = guard
                    .get(1)
                    .and_then(Value::to_numeric_i32)
                    .map(|n| n.max(0) as usize);
                if is_primitive_type_name(first_str)
                    || defs.is_some_and(|d| d.borrow().raw_get_str(first_str).is_some())
                {
                    return build_named_sq_type(first_str, cnt, defs, depth + 1);
                }
            }
            // Pair list [["k", spec], ...]
            if let Some(Value::Array(first_pair)) = guard.first() {
                if first_pair.borrow().len() >= 2 && first_pair.borrow()[0].as_str().is_some() {
                    let mut entries = Vec::with_capacity(guard.len());
                    for item in guard.iter() {
                        if let Value::Array(p) = item {
                            let pg = p.borrow();
                            if let Some(k) = pg.first().and_then(Value::as_str) {
                                let node = if pg.len() >= 3 {
                                    let cnt = pg[2].to_numeric_i32().map(|n| n.max(0) as usize);
                                    if let Some(tn) = pg[1].as_str() {
                                        build_named_sq_type(tn, cnt, defs, depth + 1)
                                    } else {
                                        let elem = build_from_sq_spec(&pg[1], defs, depth + 1);
                                        cnt.map_or(elem.clone(), |n| {
                                            StructNode::Array(vec![elem; n])
                                        })
                                    }
                                } else if let Some(v) = pg.get(1) {
                                    build_from_sq_spec(v, defs, depth + 1)
                                } else {
                                    StructNode::Int(0)
                                };
                                entries.push((k.to_owned(), node));
                            }
                        }
                    }
                    return StructNode::Table(entries);
                }
            }
            StructNode::Array(
                guard
                    .iter()
                    .map(|v| build_from_sq_spec(v, defs, depth + 1))
                    .collect(),
            )
        }
        Value::Table(t) => {
            let entries: Vec<(String, StructNode)> = t
                .borrow()
                .iter()
                .filter_map(|(k, v)| {
                    let ks = k.as_str()?.to_owned();
                    Some((ks, build_from_sq_spec(&v.real_val(), defs, depth + 1)))
                })
                .collect();
            StructNode::Table(entries)
        }
        _ => StructNode::Int(0),
    }
}

fn build_named_sq_type(
    name: &str,
    count: Option<usize>,
    defs: Option<&Rc<RefCell<Table>>>,
    depth: usize,
) -> StructNode {
    match name.to_ascii_lowercase().as_str() {
        "flags" | "flag" | "bit" => StructNode::Flags {
            bits: vec![false; count.unwrap_or(32)],
        },
        "string" | "str" => StructNode::String {
            value: String::new(),
            max_bytes: count.unwrap_or(256),
        },
        "stream" | "binary" | "raw" | "bytes" => StructNode::Stream {
            bytes: Vec::new(),
            max_bytes: count.unwrap_or(4096),
        },
        "bool" | "boolean" => match count {
            Some(n) => StructNode::Array(vec![StructNode::Bool(false); n]),
            None => StructNode::Bool(false),
        },
        "float" | "float32" | "double" => match count {
            Some(n) => StructNode::Array(vec![StructNode::Float(0.0); n]),
            None => StructNode::Float(0.0),
        },
        "int" | "integer" | "int8" | "uint8" | "sint8" | "byte" | "char" | "uchar" | "int16"
        | "uint16" | "sint16" | "short" | "ushort" | "int32" | "uint32" | "sint32" | "long"
        | "ulong" | "int64" | "uint64" => match count {
            Some(n) => StructNode::Array(vec![StructNode::Int(0); n]),
            None => StructNode::Int(0),
        },
        _ => {
            if let Some(d) = defs {
                if let Some(spec) = d.borrow().raw_get_str(name) {
                    let elem = build_from_sq_spec(&spec, defs, depth + 1);
                    return match count {
                        Some(n) => StructNode::Array(vec![elem; n]),
                        None => elem,
                    };
                }
            }
            StructNode::Table(Vec::new())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StructStep {
    Key(String),
    Index(usize),
}

/// Shared backing store for a Squirrel `Struct` instance.
pub struct StructData {
    pub root: Rc<RefCell<StructNode>>,
}

/// Shared path handle for a Squirrel `StructValue` instance.
struct StructValueData {
    root: Rc<RefCell<StructNode>>,
    path: Vec<StructStep>,
}

/// Shared userdata for `BackupSegment` / `AdvBackupSegment`.
#[derive(Clone)]
struct SegmentData {
    segment_id: String,
    struct_root: Option<Rc<RefCell<StructNode>>>,
    max_file_num: i32,
    file_id: String,
    last_file_id: String,
    record_file_id: String,
    dialog_name: String,
    comment: String,
    detail: String,
    no_duplicate: bool,
    no_check_owner: bool,
    no_confirm: bool,
    notice_complete: bool,
    list_auto_close: bool,
    list_icon_res: Value,
    list_motion_res: Value,
    list_font_res: Value,
    running: bool,
    success: bool,
    nofile: bool,
    broken: bool,
    nospace: bool,
    crypted: bool,
    offline: bool,
    canceled: bool,
}

impl SegmentData {
    fn new(
        segment_id: String,
        struct_root: Option<Rc<RefCell<StructNode>>>,
        max_files: i32,
    ) -> Self {
        Self {
            segment_id,
            struct_root,
            max_file_num: max_files,
            file_id: String::from("0"),
            last_file_id: String::from("0"),
            record_file_id: String::new(),
            dialog_name: String::new(),
            comment: String::new(),
            detail: String::new(),
            no_duplicate: false,
            no_check_owner: false,
            no_confirm: false,
            notice_complete: false,
            list_auto_close: true,
            list_icon_res: Value::Null,
            list_motion_res: Value::Null,
            list_font_res: Value::Null,
            running: false,
            success: true,
            nofile: false,
            broken: false,
            nospace: false,
            crypted: false,
            offline: false,
            canceled: false,
        }
    }

    fn effective_file_id(&self, override_arg: Option<&Value>) -> String {
        if let Some(v) = override_arg {
            if let Some(s) = v.as_str() {
                return s.to_owned();
            }
            if let Some(i) = v.to_numeric_i32() {
                return i.to_string();
            }
        }
        self.file_id.clone()
    }
}

/// Shared userdata for `BackupManager` / `AdvBackupManager`.
struct ManagerData {
    title: String,
    title_id: String,
    secure_file_id: String,
    dialog_name: String,
    enable_meta_data: bool,
    running: bool,
    init_success: bool,
    success: bool,
    nofile: bool,
    broken: bool,
    nospace: bool,
    offline: bool,
    segments: Vec<(String, Value)>,
}

impl Default for ManagerData {
    fn default() -> Self {
        Self {
            title: String::new(),
            title_id: String::new(),
            secure_file_id: String::new(),
            dialog_name: String::new(),
            enable_meta_data: false,
            running: false,
            init_success: true,
            success: true,
            nofile: false,
            broken: false,
            nospace: false,
            offline: false,
            segments: Vec::new(),
        }
    }
}

/// Registers `Struct`, `StructValue`, `StructRaw`, `BackupManager`, `BackupSegment`,
/// `AdvBackupManager`, and `AdvBackupSegment` classes into `vm`.
pub fn register_backup_classes(
    vm: &mut Vm,
    store: Rc<RefCell<Box<dyn SaveStore>>>,
    psb_classes: PsbClasses,
) {
    let sv_cls_slot: Rc<RefCell<Option<ClassRef>>> = Rc::new(RefCell::new(None));
    let struct_cls_slot: Rc<RefCell<Option<ClassRef>>> = Rc::new(RefCell::new(None));

    // Helper: wrap a StructNode path into a Squirrel Value (primitive directly, container as StructValue).
    let wrap_node = |sv_slot: &Rc<RefCell<Option<ClassRef>>>,
                     root: &Rc<RefCell<StructNode>>,
                     path: Vec<StructStep>,
                     node: &StructNode|
     -> Value {
        match node {
            StructNode::Bool(b) => Value::Bool(*b),
            StructNode::Int(i) => Value::Int(*i),
            StructNode::Float(f) => Value::Float(*f),
            StructNode::String { value, .. } => Value::string(value),
            StructNode::Flags { .. }
            | StructNode::Stream { .. }
            | StructNode::Array(_)
            | StructNode::Table(_) => {
                if let Some(cls) = sv_slot.borrow().as_ref() {
                    let inst = SqClass::create_instance(cls);
                    inst.borrow_mut().set_userdata(StructValueData {
                        root: Rc::clone(root),
                        path,
                    });
                    Value::Instance(inst)
                } else {
                    Value::Null
                }
            }
        }
    };

    // 1. StructValue (`0x14023ef10`)
    let sv_get_slot = Rc::clone(&sv_cls_slot);
    let sv_getval_slot = Rc::clone(&sv_cls_slot);
    let psb_restore = psb_classes.clone();
    let struct_value_cls = NativeClassBuilder::new()
        .method("len", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.len requires instance"))?;
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let len = root.get_by_path(&sv.path).map_or(0, |n| match n {
                StructNode::Array(a) => a.len(),
                StructNode::Table(t) => t.len(),
                StructNode::Flags { bits } => bits.len(),
                StructNode::Stream { bytes, max_bytes } => (*max_bytes).max(bytes.len()),
                StructNode::String { value, .. } => value.len(),
                _ => 0,
            });
            Ok(Value::Int(len as i32))
        })
        .method("_get", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue._get requires instance"))?
                .clone();
            let key = args.get_or_null(vm, 0).clone();
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let Some(cur) = root.get_by_path(&sv.path) else {
                return Err(vm.throw_null());
            };
            match cur {
                StructNode::Table(entries) => {
                    let Some(k) = key.as_str() else {
                        return Err(vm.throw_null());
                    };
                    let Some((_, child)) = entries.iter().find(|(ek, _)| ek == k) else {
                        return Err(vm.throw_null());
                    };
                    let mut p = sv.path.clone();
                    p.push(StructStep::Key(k.to_owned()));
                    Ok(wrap_node(&sv_get_slot, &sv.root, p, child))
                }
                StructNode::Array(items) => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Err(vm.throw_null());
                    };
                    if idx < 0 || idx as usize >= items.len() {
                        return Err(vm.throw_null());
                    }
                    let mut p = sv.path.clone();
                    p.push(StructStep::Index(idx as usize));
                    Ok(wrap_node(&sv_get_slot, &sv.root, p, &items[idx as usize]))
                }
                StructNode::Flags { bits } => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Err(vm.throw_null());
                    };
                    if idx < 0 || idx as usize >= bits.len() {
                        return Err(vm.throw_null());
                    }
                    Ok(Value::Bool(bits[idx as usize]))
                }
                _ => Err(vm.throw_null()),
            }
        })
        .method("_set", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue._set requires instance"))?
                .clone();
            let key = args.get_or_null(vm, 0).clone();
            let val = args.get_or_null(vm, 1).clone();
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let mut root = sv.root.borrow_mut();
            let Some(cur) = root.get_by_path_mut(&sv.path) else {
                return Err(vm.throw_null());
            };
            match cur {
                StructNode::Table(entries) => {
                    let Some(k) = key.as_str() else {
                        return Err(vm.throw_null());
                    };
                    if let Some((_, child)) = entries.iter_mut().find(|(ek, _)| ek == k) {
                        assign_sq_to_node(child, &val);
                        Ok(val)
                    } else {
                        // Allow dynamic field extension if schema was empty/dynamic.
                        entries.push((k.to_owned(), sq_to_dynamic_node(&val)));
                        Ok(val)
                    }
                }
                StructNode::Array(items) => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Err(vm.throw_null());
                    };
                    if idx < 0 || idx as usize >= items.len() {
                        return Err(vm.throw_null());
                    }
                    assign_sq_to_node(&mut items[idx as usize], &val);
                    Ok(val)
                }
                StructNode::Flags { bits } => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Err(vm.throw_null());
                    };
                    if idx < 0 || idx as usize >= bits.len() {
                        return Err(vm.throw_null());
                    }
                    bits[idx as usize] = val.is_truthy();
                    Ok(val)
                }
                _ => Err(vm.throw_null()),
            }
        })
        .method("_exist", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue._exist requires instance"))?;
            let key = args.get_or_null(vm, 0);
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let exists = root.get_by_path(&sv.path).is_some_and(|cur| match cur {
                StructNode::Table(entries) => key
                    .as_str()
                    .is_some_and(|k| entries.iter().any(|(ek, _)| ek == k)),
                StructNode::Array(items) => key
                    .to_numeric_i32()
                    .is_some_and(|i| i >= 0 && (i as usize) < items.len()),
                StructNode::Flags { bits } => key
                    .to_numeric_i32()
                    .is_some_and(|i| i >= 0 && (i as usize) < bits.len()),
                _ => false,
            });
            Ok(Value::Bool(exists))
        })
        .method("_nexti", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue._nexti requires instance"))?;
            let prev = args.get_or_null(vm, 0);
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let Some(cur) = root.get_by_path(&sv.path) else {
                return Ok(Value::Null);
            };
            match cur {
                StructNode::Table(entries) => {
                    if matches!(prev, Value::Null) {
                        return Ok(entries
                            .first()
                            .map_or(Value::Null, |(k, _)| Value::string(k)));
                    }
                    let Some(ps) = prev.as_str() else {
                        return Ok(Value::Null);
                    };
                    if let Some(pos) = entries.iter().position(|(k, _)| k == ps) {
                        Ok(entries
                            .get(pos + 1)
                            .map_or(Value::Null, |(k, _)| Value::string(k)))
                    } else {
                        Ok(Value::Null)
                    }
                }
                StructNode::Array(items) => {
                    let next = if matches!(prev, Value::Null) {
                        0
                    } else {
                        prev.to_numeric_i32().unwrap_or(-1) + 1
                    };
                    if next >= 0 && (next as usize) < items.len() {
                        Ok(Value::Int(next))
                    } else {
                        Ok(Value::Null)
                    }
                }
                StructNode::Flags { bits } => {
                    let next = if matches!(prev, Value::Null) {
                        0
                    } else {
                        prev.to_numeric_i32().unwrap_or(-1) + 1
                    };
                    if next >= 0 && (next as usize) < bits.len() {
                        Ok(Value::Int(next))
                    } else {
                        Ok(Value::Null)
                    }
                }
                _ => Ok(Value::Null),
            }
        })
        .method("_typeof", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue._typeof requires instance"))?;
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let name = root.get_by_path(&sv.path).map_or("null", |cur| match cur {
                StructNode::Table(_) => "table",
                StructNode::Array(_) | StructNode::Flags { .. } => "array",
                StructNode::Bool(_) => "bool",
                StructNode::Int(_) => "integer",
                StructNode::Float(_) => "float",
                StructNode::String { .. } => "string",
                StructNode::Stream { .. } => "stream",
            });
            Ok(Value::string(name))
        })
        .method("countFlags", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.countFlags requires instance"))?;
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let count = match root.get_by_path(&sv.path) {
                Some(StructNode::Flags { bits }) => bits.iter().filter(|&&b| b).count() as i32,
                _ => 0,
            };
            Ok(Value::Int(count))
        })
        .method("andFlags", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.andFlags requires instance"))?
                .clone();
            let other_val = args.get_or_null(vm, 0).clone();
            let other_bits = extract_flags(&other_val);
            if let Some(ob) = other_bits {
                let guard = inst.borrow();
                if let Some(sv) = guard.userdata_ref::<StructValueData>() {
                    let mut root = sv.root.borrow_mut();
                    if let Some(StructNode::Flags { bits }) = root.get_by_path_mut(&sv.path) {
                        for (a, b) in bits.iter_mut().zip(ob.iter()) {
                            *a &= *b;
                        }
                    }
                }
            }
            Ok(Value::Null)
        })
        .method("orFlags", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.orFlags requires instance"))?
                .clone();
            let other_val = args.get_or_null(vm, 0).clone();
            let other_bits = extract_flags(&other_val);
            if let Some(ob) = other_bits {
                let guard = inst.borrow();
                if let Some(sv) = guard.userdata_ref::<StructValueData>() {
                    let mut root = sv.root.borrow_mut();
                    if let Some(StructNode::Flags { bits }) = root.get_by_path_mut(&sv.path) {
                        for (a, b) in bits.iter_mut().zip(ob.iter()) {
                            *a |= *b;
                        }
                    }
                }
            }
            Ok(Value::Null)
        })
        .method("getValue", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.getValue requires instance"))?;
            let key = args.get_or_null(vm, 0);
            let guard = inst.borrow();
            let sv = guard
                .userdata_ref::<StructValueData>()
                .ok_or_else(|| VmError::runtime("StructValue userdata missing"))?;
            let root = sv.root.borrow();
            let Some(cur) = root.get_by_path(&sv.path) else {
                return Ok(Value::Null);
            };
            match cur {
                StructNode::Table(entries) => {
                    let Some(k) = key.as_str() else {
                        return Ok(Value::Null);
                    };
                    let Some((_, child)) = entries.iter().find(|(ek, _)| ek == k) else {
                        return Ok(Value::Null);
                    };
                    let mut p = sv.path.clone();
                    p.push(StructStep::Key(k.to_owned()));
                    Ok(wrap_node(&sv_getval_slot, &sv.root, p, child))
                }
                StructNode::Array(items) => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Ok(Value::Null);
                    };
                    if idx < 0 || idx as usize >= items.len() {
                        return Ok(Value::Null);
                    }
                    let mut p = sv.path.clone();
                    p.push(StructStep::Index(idx as usize));
                    Ok(wrap_node(
                        &sv_getval_slot,
                        &sv.root,
                        p,
                        &items[idx as usize],
                    ))
                }
                StructNode::Flags { bits } => {
                    let Some(idx) = key.to_numeric_i32() else {
                        return Ok(Value::Null);
                    };
                    Ok(bits
                        .get(idx as usize)
                        .map_or(Value::Null, |&b| Value::Bool(b)))
                }
                _ => Ok(Value::Null),
            }
        })
        .method("storeBinary", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.storeBinary requires instance"))?
                .clone();
            let bin_arg = args.get_or_null(vm, 0).clone();
            let data_bytes: Vec<u8> = if let Some(bi) = bin_arg.as_instance() {
                bi.borrow()
                    .userdata_ref::<BinaryData>()
                    .map(|b| b.as_slice().to_vec())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let guard = inst.borrow();
            if let Some(sv) = guard.userdata_ref::<StructValueData>() {
                let mut root = sv.root.borrow_mut();
                if let Some(StructNode::Stream { bytes, .. }) = root.get_by_path_mut(&sv.path) {
                    *bytes = data_bytes;
                }
            }
            Ok(Value::Null)
        })
        .method("restoreBinary", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.restoreBinary requires instance"))?;
            let guard = inst.borrow();
            let Some(sv) = guard.userdata_ref::<StructValueData>() else {
                return Ok(Value::Null);
            };
            let root = sv.root.borrow();
            if let Some(StructNode::Stream { bytes, .. }) = root.get_by_path(&sv.path) {
                return Ok(psb_restore.wrap_binary(Arc::from(bytes.as_slice())));
            }
            Ok(Value::Null)
        })
        .method("clear", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("StructValue.clear requires instance"))?;
            let guard = inst.borrow();
            if let Some(sv) = guard.userdata_ref::<StructValueData>() {
                if let Some(node) = sv.root.borrow_mut().get_by_path_mut(&sv.path) {
                    node.clear();
                }
            }
            Ok(Value::Null)
        })
        .build();

    *sv_cls_slot.borrow_mut() = Some(Rc::clone(&struct_value_cls));

    // 2. Struct (`0x14023e510`)
    let sv_for_root = Rc::clone(&sv_cls_slot);
    let sc_for_dup = Rc::clone(&struct_cls_slot);
    let psb_ser = psb_classes.clone();
    let struct_cls = NativeClassBuilder::new()
        .userdata(|| StructData {
            root: Rc::new(RefCell::new(StructNode::Table(Vec::new()))),
        })
        .method("constructor", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct constructor requires instance"))?
                .clone();
            if let Some(schema) = args.get(vm, 0).cloned() {
                let root_name = args
                    .get(vm, 1)
                    .and_then(Value::as_str)
                    .unwrap_or("root")
                    .to_owned();
                let node = build_struct_from_value(&schema, &root_name);
                inst.borrow_mut().set_userdata(StructData {
                    root: Rc::new(RefCell::new(node)),
                });
            }
            Ok(Value::Null)
        })
        .method("getRoot", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct.getRoot requires instance"))?;
            let guard = inst.borrow();
            let sd = guard
                .userdata_ref::<StructData>()
                .ok_or_else(|| VmError::runtime("Struct userdata missing"))?;
            let sv_cls = sv_for_root
                .borrow()
                .as_ref()
                .ok_or_else(|| VmError::runtime("StructValue uninitialized"))?
                .clone();
            let sv = SqClass::create_instance(&sv_cls);
            sv.borrow_mut().set_userdata(StructValueData {
                root: Rc::clone(&sd.root),
                path: Vec::new(),
            });
            Ok(Value::Instance(sv))
        })
        .method("getRootSize", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct.getRootSize requires instance"))?;
            let sz = inst
                .borrow()
                .userdata_ref::<StructData>()
                .map_or(0, |s| s.root.borrow().byte_size() as i32);
            Ok(Value::Int(sz))
        })
        .method("clear", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct.clear requires instance"))?;
            if let Some(s) = inst.borrow().userdata_ref::<StructData>() {
                s.root.borrow_mut().clear();
            }
            Ok(Value::Null)
        })
        .method("purge", |_, _| Ok(Value::Null))
        .method("serialize", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct.serialize requires instance"))?;
            let mut out = Vec::new();
            if let Some(s) = inst.borrow().userdata_ref::<StructData>() {
                s.root.borrow().serialize_into(&mut out);
            }
            Ok(psb_ser.wrap_binary(Arc::from(out.into_boxed_slice())))
        })
        .method("unserialize", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct.unserialize requires instance"))?
                .clone();
            let bin = args.get_or_null(vm, 0).clone();
            let bytes: Option<Arc<[u8]>> = bin.as_instance().and_then(|bi| {
                bi.borrow()
                    .userdata_ref::<BinaryData>()
                    .map(|b| Arc::from(b.as_slice()))
            });
            let ok = if let Some(b) = bytes {
                let mut pos = 0;
                inst.borrow()
                    .userdata_ref::<StructData>()
                    .is_some_and(|s| s.root.borrow_mut().unserialize_from(&b, &mut pos))
            } else {
                false
            };
            Ok(Value::Bool(ok))
        })
        .method("dup", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("Struct.dup requires instance"))?;
            let cloned_node = inst
                .borrow()
                .userdata_ref::<StructData>()
                .map(|s| s.root.borrow().clone())
                .unwrap_or_else(|| StructNode::Table(Vec::new()));
            let cls = sc_for_dup
                .borrow()
                .as_ref()
                .ok_or_else(|| VmError::runtime("Struct class missing"))?
                .clone();
            let dup = SqClass::create_instance(&cls);
            dup.borrow_mut().set_userdata(StructData {
                root: Rc::new(RefCell::new(cloned_node)),
            });
            Ok(Value::Instance(dup))
        })
        .method("_cmp", |vm, args| {
            let a = args.this(vm).as_instance().and_then(|i| {
                i.borrow()
                    .userdata_ref::<StructData>()
                    .map(|s| s.root.borrow().clone())
            });
            let b = args.get_or_null(vm, 0).as_instance().and_then(|i| {
                i.borrow()
                    .userdata_ref::<StructData>()
                    .map(|s| s.root.borrow().clone())
            });
            Ok(Value::Int(if a == b { 0 } else { 1 }))
        })
        .build();

    *struct_cls_slot.borrow_mut() = Some(Rc::clone(&struct_cls));

    // 3. StructRaw (`0x14023ec50`)
    let struct_raw_cls = NativeClassBuilder::new()
        .method("constructor", |_, _| Ok(Value::Null))
        .build();

    // 4. BackupSegment + AdvBackupSegment (`0x14028c330` / `0x14007ba60`)
    let seg_cls = build_segment_class(Rc::clone(&store));
    let adv_seg_cls = build_segment_class(Rc::clone(&store));

    // 5. BackupManager + AdvBackupManager (`0x14028b8b0` / `0x14007a8a0`)
    let mgr_cls = build_manager_class(Rc::clone(&store), Rc::clone(&seg_cls));
    let adv_mgr_cls = build_manager_class(Rc::clone(&store), Rc::clone(&adv_seg_cls));

    vm.register_class("Struct", struct_cls);
    vm.register_class("StructValue", struct_value_cls);
    vm.register_class("StructRaw", struct_raw_cls);
    vm.register_class("BackupSegment", seg_cls);
    vm.register_class("BackupManager", mgr_cls);
    vm.register_class("AdvBackupSegment", adv_seg_cls);
    vm.register_class("AdvBackupManager", adv_mgr_cls);

    // Register `LOGIN_CLOUD_RESULT` enum in consttable (`0x14028b8b0`).
    let cloud_tbl = Table::new_ref();
    {
        let mut ct = cloud_tbl.borrow_mut();
        ct.insert_str("NONE", Value::Int(0));
        ct.insert_str("SUCCESS", Value::Int(1));
        ct.insert_str("FAILED", Value::Int(2));
        ct.insert_str("CANCELED", Value::Int(3));
    }
    vm.const_table()
        .borrow_mut()
        .insert_str("LOGIN_CLOUD_RESULT", Value::Table(Rc::clone(&cloud_tbl)));
    vm.set_global("LOGIN_CLOUD_RESULT", Value::Table(cloud_tbl));
}

fn build_segment_class(store: Rc<RefCell<Box<dyn SaveStore>>>) -> ClassRef {
    let do_load = {
        let store = Rc::clone(&store);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| -> std::result::Result<Value, VmError> {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("BackupSegment load requires instance"))?
                .clone();
            let arg0 = args.get(vm, 0).cloned();
            let mut guard = inst.borrow_mut();
            let Some(seg) = guard.userdata_mut::<SegmentData>() else {
                return Ok(Value::Bool(false));
            };
            let fid = seg.effective_file_id(arg0.as_ref());
            seg.last_file_id = fid.clone();
            seg.running = false;
            seg.broken = false;
            seg.nospace = false;
            seg.canceled = false;
            match store.borrow().load(&seg.segment_id, &fid) {
                Ok(Some(blob)) => {
                    if let Some(root) = &seg.struct_root {
                        let mut pos = 0;
                        let ok = root.borrow_mut().unserialize_from(&blob, &mut pos);
                        seg.success = ok;
                        seg.nofile = false;
                        seg.broken = !ok;
                    } else {
                        seg.success = true;
                        seg.nofile = false;
                    }
                    Ok(Value::Bool(seg.success))
                }
                Ok(None) => {
                    seg.success = false;
                    seg.nofile = true;
                    Ok(Value::Bool(false))
                }
                Err(_) => {
                    seg.success = false;
                    seg.broken = true;
                    Ok(Value::Bool(false))
                }
            }
        }
    };

    let do_save = {
        let store = Rc::clone(&store);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| -> std::result::Result<Value, VmError> {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("BackupSegment save requires instance"))?
                .clone();
            let arg0 = args.get(vm, 0).cloned();
            let mut guard = inst.borrow_mut();
            let Some(seg) = guard.userdata_mut::<SegmentData>() else {
                return Ok(Value::Bool(false));
            };
            let fid = seg.effective_file_id(arg0.as_ref());
            seg.last_file_id = fid.clone();
            seg.running = false;
            seg.nofile = false;
            seg.broken = false;
            seg.nospace = false;
            seg.canceled = false;
            let mut buf = Vec::new();
            if let Some(root) = &seg.struct_root {
                root.borrow().serialize_into(&mut buf);
            }
            let ok = store.borrow_mut().save(&seg.segment_id, &fid, &buf).is_ok();
            seg.success = ok;
            Ok(Value::Bool(ok))
        }
    };

    let do_delete = {
        let store = Rc::clone(&store);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| -> std::result::Result<Value, VmError> {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("BackupSegment delete requires instance"))?
                .clone();
            let arg0 = args.get(vm, 0).cloned();
            let mut guard = inst.borrow_mut();
            let Some(seg) = guard.userdata_mut::<SegmentData>() else {
                return Ok(Value::Bool(false));
            };
            let fid = seg.effective_file_id(arg0.as_ref());
            seg.last_file_id = fid.clone();
            seg.running = false;
            let ok = store.borrow_mut().delete(&seg.segment_id, &fid).is_ok();
            seg.success = ok;
            Ok(Value::Bool(ok))
        }
    };

    let do_exists = {
        let store = Rc::clone(&store);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| -> std::result::Result<Value, VmError> {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("BackupSegment existentcheck requires instance"))?
                .clone();
            let arg0 = args.get(vm, 0).cloned();
            let mut guard = inst.borrow_mut();
            let Some(seg) = guard.userdata_mut::<SegmentData>() else {
                return Ok(Value::Bool(false));
            };
            let fid = seg.effective_file_id(arg0.as_ref());
            let ex = store.borrow().exists(&seg.segment_id, &fid);
            seg.running = false;
            seg.success = ex;
            seg.nofile = !ex;
            Ok(Value::Bool(ex))
        }
    };

    let load_rc = Rc::new(do_load);
    let save_rc = Rc::new(do_save);
    let del_rc = Rc::new(do_delete);

    let mk_load = || {
        let f = Rc::clone(&load_rc);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| f(vm, args)
    };
    let mk_save = || {
        let f = Rc::clone(&save_rc);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| f(vm, args)
    };
    let mk_del = || {
        let f = Rc::clone(&del_rc);
        move |vm: &mut Vm, args: m2_squirrel::NativeArgs| f(vm, args)
    };

    NativeClassBuilder::new()
        .userdata(|| SegmentData::new(String::from("default"), None, 100))
        .method("constructor", |_, _| Ok(Value::Null))
        .method("autoload", mk_load())
        .method("singleload", mk_load())
        .method("listload", mk_load())
        .method("hostload", mk_load())
        .method("autosave", mk_save())
        .method("singlesave", mk_save())
        .method("listsave", mk_save())
        .method("hostsave", mk_save())
        .method("autodelete", mk_del())
        .method("singledelete", mk_del())
        .method("listdelete", mk_del())
        .method("existentcheck", do_exists)
        .method("getRunning", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.running),
            ))
        })
        .method("getSuccess", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.success),
            ))
        })
        .method("getMaxFileNum", |vm, args| {
            Ok(Value::Int(
                seg_ref(args.this(vm)).map_or(100, |s| s.max_file_num),
            ))
        })
        .method("getSegmentId", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.segment_id),
            )))
        })
        .method("setFileId", |vm, args| {
            let v = value_to_id_string(args.get_or_null(vm, 0));
            seg_mut(args.this(vm), |s| s.file_id = v);
            Ok(Value::Null)
        })
        .method("getFileId", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.file_id),
            )))
        })
        .method("getFileIdLastOperate", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.last_file_id),
            )))
        })
        .method("setRecordFileId", |vm, args| {
            let v = value_to_id_string(args.get_or_null(vm, 0));
            seg_mut(args.this(vm), |s| s.record_file_id = v);
            Ok(Value::Null)
        })
        .method("getRecordFileId", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.record_file_id),
            )))
        })
        .method("setDialogName", |vm, args| {
            let v = value_to_id_string(args.get_or_null(vm, 0));
            seg_mut(args.this(vm), |s| s.dialog_name = v);
            Ok(Value::Null)
        })
        .method("getDialogName", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.dialog_name),
            )))
        })
        .method("setComment", |vm, args| {
            let v = value_to_id_string(args.get_or_null(vm, 0));
            seg_mut(args.this(vm), |s| s.comment = v);
            Ok(Value::Null)
        })
        .method("getComment", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.comment),
            )))
        })
        .method("setDetail", |vm, args| {
            let v = value_to_id_string(args.get_or_null(vm, 0));
            seg_mut(args.this(vm), |s| s.detail = v);
            Ok(Value::Null)
        })
        .method("getDetail", |vm, args| {
            Ok(Value::String(SqString::from_string(
                seg_ref(args.this(vm)).map_or_else(String::new, |s| s.detail),
            )))
        })
        .method("setNoDuplicate", |vm, args| {
            let b = args.bool(vm, 0);
            seg_mut(args.this(vm), |s| s.no_duplicate = b);
            Ok(Value::Null)
        })
        .method("getNoDuplicate", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.no_duplicate),
            ))
        })
        .method("setNoCheckOwner", |vm, args| {
            let b = args.bool(vm, 0);
            seg_mut(args.this(vm), |s| s.no_check_owner = b);
            Ok(Value::Null)
        })
        .method("getNoCheckOwner", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.no_check_owner),
            ))
        })
        .method("setNoConfirm", |vm, args| {
            let b = args.bool(vm, 0);
            seg_mut(args.this(vm), |s| s.no_confirm = b);
            Ok(Value::Null)
        })
        .method("getNoConfirm", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.no_confirm),
            ))
        })
        .method("setNoticeComplete", |vm, args| {
            let b = args.bool(vm, 0);
            seg_mut(args.this(vm), |s| s.notice_complete = b);
            Ok(Value::Null)
        })
        .method("getNoticeComplete", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.notice_complete),
            ))
        })
        .method("getNospace", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.nospace),
            ))
        })
        .method("getBroken", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.broken),
            ))
        })
        .method("getNofile", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.nofile),
            ))
        })
        .method("getNoMedia", |_, _| Ok(Value::Bool(false)))
        .method("getCrypted", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.crypted),
            ))
        })
        .method("getOffline", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.offline),
            ))
        })
        .method("getCanceled", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.canceled),
            ))
        })
        .method("setIcon", |_, _| Ok(Value::Null))
        .method("setListIconResource", |vm, args| {
            let v = args.get_or_null(vm, 0).clone();
            seg_mut(args.this(vm), |s| s.list_icon_res = v);
            Ok(Value::Null)
        })
        .method("getListIconResource", |vm, args| {
            Ok(seg_ref(args.this(vm)).map_or(Value::Null, |s| s.list_icon_res))
        })
        .method("setListMotionResource", |vm, args| {
            let v = args.get_or_null(vm, 0).clone();
            seg_mut(args.this(vm), |s| s.list_motion_res = v);
            Ok(Value::Null)
        })
        .method("getListMotionResource", |vm, args| {
            Ok(seg_ref(args.this(vm)).map_or(Value::Null, |s| s.list_motion_res))
        })
        .method("setListFontResource", |vm, args| {
            let v = args.get_or_null(vm, 0).clone();
            seg_mut(args.this(vm), |s| s.list_font_res = v);
            Ok(Value::Null)
        })
        .method("getListFontResource", |vm, args| {
            Ok(seg_ref(args.this(vm)).map_or(Value::Null, |s| s.list_font_res))
        })
        .method("setListAutoClose", |vm, args| {
            let b = args.bool(vm, 0);
            seg_mut(args.this(vm), |s| s.list_auto_close = b);
            Ok(Value::Null)
        })
        .method("getListAutoClose", |vm, args| {
            Ok(Value::Bool(
                seg_ref(args.this(vm)).is_some_and(|s| s.list_auto_close),
            ))
        })
        .build()
}

fn build_manager_class(store: Rc<RefCell<Box<dyn SaveStore>>>, seg_cls: ClassRef) -> ClassRef {
    let store_exist = Rc::clone(&store);
    let store_load = Rc::clone(&store);
    let store_save = Rc::clone(&store);
    NativeClassBuilder::new()
        .userdata(ManagerData::default)
        .method("constructor", |_, _| Ok(Value::Null))
        .method("addSegment", move |vm, args| {
            // addSegment(struct_obj, max_file_num?, segment_id?) or addSegment(segment_id, struct_obj, max_file_num?)
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("BackupManager.addSegment requires instance"))?
                .clone();
            let a0 = args.get(vm, 0).cloned();
            let a1 = args.get(vm, 1).cloned();
            let a2 = args.get(vm, 2).cloned();

            let (seg_id, struct_root, max_files) =
                if let Some(s) = a0.as_ref().and_then(Value::as_str) {
                    let sr = a1.as_ref().and_then(extract_struct_root);
                    let mf = a2.as_ref().and_then(Value::to_numeric_i32).unwrap_or(100);
                    (s.to_owned(), sr, mf)
                } else {
                    let sr = a0.as_ref().and_then(extract_struct_root);
                    let mf = a1.as_ref().and_then(Value::to_numeric_i32).unwrap_or(100);
                    let id = a2
                        .as_ref()
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            let idx = inst
                                .borrow()
                                .userdata_ref::<ManagerData>()
                                .map_or(0, |m| m.segments.len());
                            idx.to_string()
                        });
                    (id, sr, mf)
                };

            let seg_inst = SqClass::create_instance(&seg_cls);
            seg_inst.borrow_mut().set_userdata(SegmentData::new(
                seg_id.clone(),
                struct_root,
                max_files,
            ));
            let seg_val = Value::Instance(seg_inst);
            let mut guard = inst.borrow_mut();
            if let Some(m) = guard.userdata_mut::<ManagerData>() {
                m.segments.push((seg_id, seg_val.clone()));
            }
            Ok(seg_val)
        })
        .method("getSegment", |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("BackupManager.getSegment requires instance"))?;
            let key = args.get_or_null(vm, 0);
            let guard = inst.borrow();
            let Some(m) = guard.userdata_ref::<ManagerData>() else {
                return Ok(Value::Null);
            };
            if let Some(idx) = key.to_numeric_i32() {
                return Ok(m
                    .segments
                    .get(idx as usize)
                    .map_or(Value::Null, |(_, v)| v.clone()));
            }
            if let Some(name) = key.as_str() {
                return Ok(m
                    .segments
                    .iter()
                    .find(|(k, _)| k == name)
                    .map_or(Value::Null, |(_, v)| v.clone()));
            }
            Ok(Value::Null)
        })
        .method("init", |vm, args| {
            mgr_mut(args.this(vm), |m| {
                m.running = false;
                m.init_success = true;
                m.success = true;
            });
            Ok(Value::Bool(true))
        })
        .method("getRunning", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.running)))
        })
        .method("getSuccess", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.success)))
        })
        .method("getInitSuccess", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.init_success)))
        })
        .method("setTitle", |vm, args| {
            let s = value_to_id_string(args.get_or_null(vm, 0));
            mgr_mut(args.this(vm), |m| m.title = s);
            Ok(Value::Null)
        })
        .method("getTitle", |vm, args| {
            Ok(Value::String(SqString::from_string(mgr_str(
                args.this(vm),
                |m| &m.title,
            ))))
        })
        .method("setTitleId", |vm, args| {
            let s = value_to_id_string(args.get_or_null(vm, 0));
            mgr_mut(args.this(vm), |m| m.title_id = s);
            Ok(Value::Null)
        })
        .method("getTitleId", |vm, args| {
            Ok(Value::String(SqString::from_string(mgr_str(
                args.this(vm),
                |m| &m.title_id,
            ))))
        })
        .method("setSecureFileId", |vm, args| {
            let s = value_to_id_string(args.get_or_null(vm, 0));
            mgr_mut(args.this(vm), |m| m.secure_file_id = s);
            Ok(Value::Null)
        })
        .method("getSecureFileId", |vm, args| {
            Ok(Value::String(SqString::from_string(mgr_str(
                args.this(vm),
                |m| &m.secure_file_id,
            ))))
        })
        .method("setDialogName", |vm, args| {
            let s = value_to_id_string(args.get_or_null(vm, 0));
            mgr_mut(args.this(vm), |m| m.dialog_name = s);
            Ok(Value::Null)
        })
        .method("getDialogName", |vm, args| {
            Ok(Value::String(SqString::from_string(mgr_str(
                args.this(vm),
                |m| &m.dialog_name,
            ))))
        })
        .method("setEnableMetaData", |vm, args| {
            let b = args.bool(vm, 0);
            mgr_mut(args.this(vm), |m| m.enable_meta_data = b);
            Ok(Value::Null)
        })
        .method("getEnableMetaData", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.enable_meta_data)))
        })
        .method("isExistTitleSavedata", move |vm, args| {
            let inst = args.this(vm).as_instance();
            let exists = inst.is_some_and(|i| {
                i.borrow().userdata_ref::<ManagerData>().is_some_and(|m| {
                    m.segments
                        .iter()
                        .any(|(id, _)| store_exist.borrow().exists(id, "0"))
                })
            });
            Ok(Value::Bool(exists))
        })
        .method("autoload", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("AdvBackupManager.autoload requires instance"))?
                .clone();
            let segs: Vec<Value> = inst
                .borrow()
                .userdata_ref::<ManagerData>()
                .map(|m| m.segments.iter().map(|(_, v)| v.clone()).collect())
                .unwrap_or_default();
            let mut any_found = false;
            for seg_v in &segs {
                if let Some(si) = seg_v.as_instance() {
                    let mut g = si.borrow_mut();
                    if let Some(sd) = g.userdata_mut::<SegmentData>() {
                        if let Ok(Some(blob)) =
                            store_load.borrow().load(&sd.segment_id, &sd.file_id)
                        {
                            if let Some(root) = &sd.struct_root {
                                let mut pos = 0;
                                let _ = root.borrow_mut().unserialize_from(&blob, &mut pos);
                            }
                            sd.success = true;
                            sd.nofile = false;
                            any_found = true;
                        } else {
                            sd.success = false;
                            sd.nofile = true;
                        }
                    }
                }
            }
            mgr_mut(&Value::Instance(inst), |m| {
                m.running = false;
                m.success = any_found;
                m.nofile = !any_found;
            });
            Ok(Value::Bool(any_found))
        })
        .method("autosave", move |vm, args| {
            let inst = args
                .this(vm)
                .as_instance()
                .ok_or_else(|| VmError::runtime("AdvBackupManager.autosave requires instance"))?
                .clone();
            let segs: Vec<Value> = inst
                .borrow()
                .userdata_ref::<ManagerData>()
                .map(|m| m.segments.iter().map(|(_, v)| v.clone()).collect())
                .unwrap_or_default();
            for seg_v in &segs {
                if let Some(si) = seg_v.as_instance() {
                    let mut g = si.borrow_mut();
                    if let Some(sd) = g.userdata_mut::<SegmentData>() {
                        let mut buf = Vec::new();
                        if let Some(root) = &sd.struct_root {
                            root.borrow().serialize_into(&mut buf);
                        }
                        let ok = store_save
                            .borrow_mut()
                            .save(&sd.segment_id, &sd.file_id, &buf)
                            .is_ok();
                        sd.success = ok;
                        sd.nofile = false;
                    }
                }
            }
            mgr_mut(&Value::Instance(inst), |m| {
                m.running = false;
                m.success = true;
                m.nofile = false;
            });
            Ok(Value::Bool(true))
        })
        .method("getNospace", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.nospace)))
        })
        .method("getBroken", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.broken)))
        })
        .method("getNofile", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.nofile)))
        })
        .method("getOffline", |vm, args| {
            Ok(Value::Bool(mgr_get(args.this(vm), |m| m.offline)))
        })
        .build()
}

fn extract_struct_root(val: &Value) -> Option<Rc<RefCell<StructNode>>> {
    let inst = val.as_instance()?;
    let guard = inst.borrow();
    if let Some(sd) = guard.userdata_ref::<StructData>() {
        return Some(Rc::clone(&sd.root));
    }
    if let Some(sv) = guard.userdata_ref::<StructValueData>() {
        return Some(Rc::clone(&sv.root));
    }
    None
}

fn extract_flags(val: &Value) -> Option<Vec<bool>> {
    let inst = val.as_instance()?;
    let guard = inst.borrow();
    let sv = guard.userdata_ref::<StructValueData>()?;
    let root = sv.root.borrow();
    if let Some(StructNode::Flags { bits }) = root.get_by_path(&sv.path) {
        Some(bits.clone())
    } else {
        None
    }
}

fn assign_sq_to_node(node: &mut StructNode, val: &Value) {
    match node {
        StructNode::Bool(b) => *b = val.is_truthy(),
        StructNode::Int(i) => *i = val.to_numeric_i32().unwrap_or(0),
        StructNode::Float(f) => *f = val.to_numeric_f32().unwrap_or(0.0),
        StructNode::String { value, max_bytes } => {
            let s = match val {
                Value::Null => String::new(),
                Value::String(st) => st.as_str().to_owned(),
                other => other.default_to_string(),
            };
            if s.len() <= *max_bytes || *max_bytes == 0 {
                *value = s;
            } else {
                let mut end = *max_bytes;
                while end > 0 && !s.is_char_boundary(end) {
                    end -= 1;
                }
                *value = s[..end].to_owned();
            }
        }
        StructNode::Flags { bits } => {
            if let Some(ob) = extract_flags(val) {
                let n = bits.len().min(ob.len());
                bits[..n].copy_from_slice(&ob[..n]);
            }
        }
        StructNode::Stream { bytes, .. } => {
            if let Some(bi) = val.as_instance() {
                if let Some(b) = bi.borrow().userdata_ref::<BinaryData>() {
                    bytes.clear();
                    bytes.extend_from_slice(b.as_slice());
                }
            }
        }
        StructNode::Array(items) => {
            if let Some(arr) = val.as_array() {
                let guard = arr.borrow();
                for (dst, src) in items.iter_mut().zip(guard.iter()) {
                    assign_sq_to_node(dst, src);
                }
            }
        }
        StructNode::Table(entries) => {
            if let Some(tbl) = val.as_table() {
                let guard = tbl.borrow();
                for (k, dst) in entries.iter_mut() {
                    if let Some(src) = guard.raw_get_str(k) {
                        assign_sq_to_node(dst, &src);
                    }
                }
            }
        }
    }
}

fn sq_to_dynamic_node(val: &Value) -> StructNode {
    match val {
        Value::Bool(b) => StructNode::Bool(*b),
        Value::Int(i) => StructNode::Int(*i),
        Value::Float(f) => StructNode::Float(*f),
        Value::String(s) => StructNode::String {
            value: s.as_str().to_owned(),
            max_bytes: 0,
        },
        _ => StructNode::Int(0),
    }
}

fn value_to_id_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.as_str().to_owned(),
        Value::Int(i) => i.to_string(),
        Value::Null => String::new(),
        other => other.default_to_string(),
    }
}

fn seg_ref(v: &Value) -> Option<SegmentData> {
    v.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<SegmentData>().cloned())
}

fn seg_mut(v: &Value, f: impl FnOnce(&mut SegmentData)) {
    if let Some(inst) = v.as_instance() {
        if let Some(s) = inst.borrow_mut().userdata_mut::<SegmentData>() {
            f(s);
        }
    }
}

fn mgr_get(v: &Value, f: impl FnOnce(&ManagerData) -> bool) -> bool {
    v.as_instance()
        .and_then(|i| i.borrow().userdata_ref::<ManagerData>().map(f))
        .unwrap_or(false)
}

fn mgr_str(v: &Value, f: impl FnOnce(&ManagerData) -> &str) -> String {
    v.as_instance()
        .and_then(|i| {
            i.borrow()
                .userdata_ref::<ManagerData>()
                .map(|m| f(m).to_owned())
        })
        .unwrap_or_default()
}

fn mgr_mut(v: &Value, f: impl FnOnce(&mut ManagerData)) {
    if let Some(inst) = v.as_instance() {
        if let Some(m) = inst.borrow_mut().userdata_mut::<ManagerData>() {
            f(m);
        }
    }
}
