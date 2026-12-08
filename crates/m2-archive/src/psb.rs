//! Zero-copy parser for M2LIB binary PSB (`PSB\0`) versions 2, 3, and 4.
//!
//! Verified against `sgre_steam.exe`:
//! - `sub_1404d0330`: header layout for v2 (`0x28`), v3 (`0x2c`), and v4 (`0x38`, `extra_chunks`)
//! - `sub_1404ce7c0`, `sub_1404ceef0`, `sub_1404cfaf0`: double-array name trie (`tree`, `parent`, `tails`)
//! - `sub_1404d11d0`: packed unsigned integer arrays (`0x0c..=0x10`)
//! - `sub_1404cf230`, `sub_1404ca860`, `sub_1404cbac0`, `sub_1404cb830`, `sub_1404cb750`,
//!   `sub_1404d0530`, `sub_1404d04c0`, `sub_1404d06b0`: value tags `0x01..=0x25`
//!
//! All views ([`PsbRef`], [`ValueRef`], [`ListRef`], [`ObjectRef`]) borrow directly from the
//! underlying PSB byte slice with zero heap allocation for parsing, trie lookups, binary searches,
//! string slices, and resource chunk slices.

use crate::error::{Error, Result};

/// Four-byte magic signature at the start of every PSB buffer.
pub const MAGIC_PSB: [u8; 4] = *b"PSB\0";

/// Packed array of unsigned little-endian integers (`0x0c..=0x10`, `sub_1404d11d0`).
///
/// `Copy` because it is a lightweight slice view (pointer + length + element width).
#[derive(Debug, Copy, Clone)]
pub(crate) struct IntArrayRef<'a> {
    bytes: &'a [u8],
    count: usize,
    elem_width: u8,
}

impl<'a> IntArrayRef<'a> {
    const EMPTY: Self = Self {
        bytes: &[],
        count: 0,
        elem_width: 0,
    };

    fn parse(data: &'a [u8], offset: usize) -> Result<(Self, usize)> {
        let count_tag = *data
            .get(offset)
            .ok_or(Error::UnexpectedEof("psb int array count tag"))?;
        if !(0x0c..=0x10).contains(&count_tag) {
            return Err(Error::InvalidPsb("invalid int array count tag"));
        }
        let count_width = usize::from(count_tag - 0x0c);
        let count = read_uint_le(data, offset + 1, count_width)? as usize;

        let elem_tag_pos = offset + 1 + count_width;
        let elem_tag = *data
            .get(elem_tag_pos)
            .ok_or(Error::UnexpectedEof("psb int array element tag"))?;
        if !(0x0c..=0x10).contains(&elem_tag) {
            return Err(Error::InvalidPsb("invalid int array element tag"));
        }
        let elem_width = elem_tag - 0x0c;

        let body_start = elem_tag_pos + 1;
        let body_len = count
            .checked_mul(usize::from(elem_width))
            .ok_or(Error::InvalidPsb("int array byte size overflow"))?;
        let body_end = body_start
            .checked_add(body_len)
            .ok_or(Error::InvalidPsb("int array end offset overflow"))?;
        let bytes = data
            .get(body_start..body_end)
            .ok_or(Error::UnexpectedEof("psb int array body"))?;

        Ok((
            Self {
                bytes,
                count,
                elem_width,
            },
            body_end,
        ))
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<u32> {
        if index >= self.count {
            return None;
        }
        match self.elem_width {
            0 => Some(0),
            1 => Some(u32::from(self.bytes[index])),
            2 => {
                let off = index * 2;
                Some(u32::from(u16::from_le_bytes([
                    self.bytes[off],
                    self.bytes[off + 1],
                ])))
            }
            3 => {
                let off = index * 3;
                Some(
                    u32::from(self.bytes[off])
                        | (u32::from(self.bytes[off + 1]) << 8)
                        | (u32::from(self.bytes[off + 2]) << 16),
                )
            }
            4 => {
                let off = index * 4;
                Some(u32::from_le_bytes([
                    self.bytes[off],
                    self.bytes[off + 1],
                    self.bytes[off + 2],
                    self.bytes[off + 3],
                ]))
            }
            _ => None,
        }
    }

    /// Binary search over a sorted integer array (`sub_1404cf230`).
    #[inline]
    fn binary_search(&self, target: u32) -> Option<usize> {
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let val = self.get(mid)?;
            if val == target {
                return Some(mid);
            } else if val < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }
}

/// Zero-copy borrowed view over a parsed PSB v2, v3, or v4 binary buffer.
///
/// `Copy` because all fields are borrowed slices, small table headers, and offsets.
#[derive(Copy, Clone)]
pub struct PsbRef<'a> {
    data: &'a [u8],
    version: u16,
    flags: u16,
    name_tree: IntArrayRef<'a>,
    name_parents: IntArrayRef<'a>,
    name_tails: IntArrayRef<'a>,
    string_offsets: IntArrayRef<'a>,
    strings_data_offset: usize,
    chunk_offsets: IntArrayRef<'a>,
    chunk_lengths: IntArrayRef<'a>,
    chunk_data_offset: usize,
    extra_chunk_offsets: IntArrayRef<'a>,
    extra_chunk_lengths: IntArrayRef<'a>,
    extra_chunk_data_offset: usize,
    entries_offset: usize,
}

impl<'a> PsbRef<'a> {
    /// Parses and validates a PSB v2, v3, or v4 header and its top-level section tables without
    /// allocating or eagerly decoding values.
    ///
    /// # Errors
    /// Returns an error if the magic signature is invalid, the version is unsupported, or any
    /// header table lies out of bounds.
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 0x28 {
            return Err(Error::UnexpectedEof("psb header"));
        }
        let magic = [data[0], data[1], data[2], data[3]];
        if magic != MAGIC_PSB {
            return Err(Error::InvalidMagic {
                expected: "PSB\\0",
                found: magic,
            });
        }

        let version = u16::from_le_bytes([data[4], data[5]]);
        if !(2..=4).contains(&version) {
            return Err(Error::UnsupportedPsbVersion(version));
        }

        let header_size = match version {
            2 => 0x28,
            3 => 0x2c,
            4 => 0x38,
            _ => return Err(Error::UnsupportedPsbVersion(version)),
        };
        if data.len() < header_size {
            return Err(Error::UnexpectedEof("psb versioned header"));
        }

        let flags = if version >= 3 {
            u16::from_le_bytes([data[6], data[7]])
        } else {
            0
        };

        let names_offset = read_u32_le(data, 0x0c) as usize;
        let strings_offsets_off = read_u32_le(data, 0x10) as usize;
        let strings_data_offset = read_u32_le(data, 0x14) as usize;
        let chunk_offsets_off = read_u32_le(data, 0x18) as usize;
        let chunk_lengths_off = read_u32_le(data, 0x1c) as usize;
        let chunk_data_offset = read_u32_le(data, 0x20) as usize;
        let entries_offset = read_u32_le(data, 0x24) as usize;

        // Parse the three consecutive double-array name trie tables (`sub_1404ce7c0`).
        let (name_tree, name_parents, name_tails) = if names_offset != 0 {
            let (tree, next) = IntArrayRef::parse(data, names_offset)?;
            let (parents, next) = IntArrayRef::parse(data, next)?;
            let (tails, _) = IntArrayRef::parse(data, next)?;
            (tree, parents, tails)
        } else {
            (IntArrayRef::EMPTY, IntArrayRef::EMPTY, IntArrayRef::EMPTY)
        };

        let string_offsets = parse_optional_array(data, strings_offsets_off)?;
        let chunk_offsets = parse_optional_array(data, chunk_offsets_off)?;
        let chunk_lengths = parse_optional_array(data, chunk_lengths_off)?;
        if chunk_offsets.len() != chunk_lengths.len() {
            return Err(Error::InvalidPsb(
                "chunk_offsets and chunk_lengths length mismatch",
            ));
        }

        let (extra_chunk_offsets, extra_chunk_lengths, extra_chunk_data_offset) = if version >= 4 {
            let eco_off = read_u32_le(data, 0x2c) as usize;
            let ecl_off = read_u32_le(data, 0x30) as usize;
            let ecd_off = read_u32_le(data, 0x34) as usize;
            let offsets = parse_optional_array(data, eco_off)?;
            let lengths = parse_optional_array(data, ecl_off)?;
            if offsets.len() != lengths.len() {
                return Err(Error::InvalidPsb(
                    "extra_chunk_offsets and extra_chunk_lengths length mismatch",
                ));
            }
            (offsets, lengths, ecd_off)
        } else {
            (IntArrayRef::EMPTY, IntArrayRef::EMPTY, 0)
        };

        if entries_offset >= data.len() {
            return Err(Error::InvalidPsb("entries offset out of bounds"));
        }

        Ok(Self {
            data,
            version,
            flags,
            name_tree,
            name_parents,
            name_tails,
            string_offsets,
            strings_data_offset,
            chunk_offsets,
            chunk_lengths,
            chunk_data_offset,
            extra_chunk_offsets,
            extra_chunk_lengths,
            extra_chunk_data_offset,
            entries_offset,
        })
    }

    /// Returns the PSB format version (2, 3, or 4).
    #[inline]
    pub fn version(&self) -> u16 {
        self.version
    }

    /// Returns the 16-bit header flags field (0 for v2).
    #[inline]
    pub fn flags(&self) -> u16 {
        self.flags
    }

    /// Returns the underlying PSB byte slice.
    #[inline]
    pub fn raw_bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Parses and returns the root PSB value.
    ///
    /// # Errors
    /// Returns an error if the root value tag or structure is malformed.
    pub fn root(&self) -> Result<ValueRef<'a>> {
        self.parse_value_at(self.entries_offset)
    }

    /// Parses and returns the root value as an [`ObjectRef`].
    ///
    /// # Errors
    /// Returns an error if the root value is malformed or is not an object.
    pub fn root_object(&self) -> Result<ObjectRef<'a>> {
        match self.root()? {
            ValueRef::Object(obj) => Ok(obj),
            _ => Err(Error::InvalidPsb("root value is not an object")),
        }
    }

    /// Returns the number of interned key names in the name trie.
    #[inline]
    pub fn name_count(&self) -> usize {
        self.name_tails.len()
    }

    /// Looks up a key name's numeric ID directly in the compressed double-array trie without
    /// allocating or materializing any strings (`sub_1404ceef0`).
    pub fn find_name_id(&self, key: &str) -> Option<u32> {
        if self.name_tree.is_empty() || self.name_parents.is_empty() {
            return None;
        }
        let mut parent = 0usize;
        for b in key.bytes().chain(core::iter::once(0u8)) {
            let base = self.name_tree.get(parent)? as usize;
            let next = base.checked_add(usize::from(b))?;
            if self.name_parents.get(next)? as usize != parent {
                return None;
            }
            if b == 0 {
                return self.name_tree.get(next);
            }
            parent = next;
        }
        None
    }

    /// Reconstructs the key name for `id` into `out` (`sub_1404cfaf0`), reusing `out`'s buffer.
    ///
    /// Keys up to 256 bytes are decoded on the stack with zero temporary heap allocation.
    ///
    /// # Errors
    /// Returns an error if `id` is out of bounds, the trie contains a cycle, or the bytes are
    /// not valid UTF-8.
    pub fn resolve_name_into(&self, id: u32, out: &mut String) -> Result<()> {
        out.clear();
        let leaf = self
            .name_tails
            .get(id as usize)
            .ok_or(Error::InvalidPsb("name id out of bounds"))? as usize;
        let mut node =
            self.name_parents
                .get(leaf)
                .ok_or(Error::InvalidPsb("name tail node out of bounds"))? as usize;

        let max_steps = self.name_parents.len();
        let mut stack_buf = [0u8; 256];
        let mut stack_len = 0usize;
        let mut heap_buf: Vec<u8> = Vec::new();
        let mut steps = 0usize;

        while node != 0 {
            if steps >= max_steps {
                return Err(Error::InvalidPsb("cycle in name trie"));
            }
            steps += 1;

            let parent = self
                .name_parents
                .get(node)
                .ok_or(Error::InvalidPsb("name parent node out of bounds"))?
                as usize;
            let base = self
                .name_tree
                .get(parent)
                .ok_or(Error::InvalidPsb("name tree node out of bounds"))?
                as usize;
            let ch = node.wrapping_sub(base) as u8;

            if heap_buf.is_empty() && stack_len < stack_buf.len() {
                stack_buf[stack_len] = ch;
                stack_len += 1;
            } else {
                if heap_buf.is_empty() {
                    // Spill to heap only for unusually long (>256-byte) key names.
                    heap_buf.reserve(stack_len + 64);
                    heap_buf.extend_from_slice(&stack_buf[..stack_len]);
                }
                heap_buf.push(ch);
            }
            node = parent;
        }

        let bytes = if heap_buf.is_empty() {
            let slice = &mut stack_buf[..stack_len];
            slice.reverse();
            &*slice
        } else {
            heap_buf.reverse();
            &heap_buf
        };

        let s = std::str::from_utf8(bytes)?;
        out.push_str(s);
        Ok(())
    }

    /// Reconstructs and returns an owned key name for `id`.
    ///
    /// Prefer [`Self::resolve_name_into`] inside loops to reuse one `String` buffer.
    ///
    /// # Errors
    /// Returns an error if `id` is out of bounds or not valid UTF-8.
    pub fn resolve_name(&self, id: u32) -> Result<String> {
        // Allocates one `String` for callers that need an owned key; loop callers should use
        // `resolve_name_into`.
        let mut s = String::new();
        self.resolve_name_into(id, &mut s)?;
        Ok(s)
    }

    /// Returns the number of entries in the string table.
    #[inline]
    pub fn string_count(&self) -> usize {
        self.string_offsets.len()
    }

    /// Returns the UTF-8 string at `idx` in the string table (`sub_1404cbac0`) without copying.
    ///
    /// # Errors
    /// Returns an error if `idx` is out of bounds, the string is not NUL-terminated, or the bytes
    /// are not valid UTF-8.
    pub fn get_string(&self, idx: u32) -> Result<&'a str> {
        let rel = self
            .string_offsets
            .get(idx as usize)
            .ok_or(Error::InvalidPsb("string index out of bounds"))? as usize;
        let start = self
            .strings_data_offset
            .checked_add(rel)
            .ok_or(Error::InvalidPsb("string offset overflow"))?;
        let tail = self
            .data
            .get(start..)
            .ok_or(Error::InvalidPsb("string offset out of bounds"))?;
        let nul = tail
            .iter()
            .position(|&b| b == 0)
            .ok_or(Error::InvalidPsb("unterminated string in string table"))?;
        Ok(std::str::from_utf8(&tail[..nul])?)
    }

    /// Returns the number of binary chunks in `chunks`.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunk_offsets.len()
    }

    /// Returns the raw byte slice for `chunks[idx]` (`sub_1404cb830`) without copying.
    ///
    /// # Errors
    /// Returns an error if `idx` is out of bounds or the chunk range exceeds the PSB buffer.
    pub fn get_chunk(&self, idx: u32) -> Result<&'a [u8]> {
        let rel = self
            .chunk_offsets
            .get(idx as usize)
            .ok_or(Error::InvalidPsb("chunk index out of bounds"))? as usize;
        let len =
            self.chunk_lengths
                .get(idx as usize)
                .ok_or(Error::InvalidPsb("chunk length index out of bounds"))? as usize;
        let start = self
            .chunk_data_offset
            .checked_add(rel)
            .ok_or(Error::InvalidPsb("chunk offset overflow"))?;
        let end = start
            .checked_add(len)
            .ok_or(Error::InvalidPsb("chunk end overflow"))?;
        self.data
            .get(start..end)
            .ok_or(Error::InvalidPsb("chunk slice out of bounds"))
    }

    /// Returns the number of binary extra chunks in PSB v4 `extra_chunks` (0 for v2/v3).
    #[inline]
    pub fn extra_chunk_count(&self) -> usize {
        self.extra_chunk_offsets.len()
    }

    /// Returns the raw byte slice for PSB v4 `extra_chunks[idx]` (`sub_1404cb830`) without copying.
    ///
    /// # Errors
    /// Returns an error if `idx` is out of bounds or the extra chunk range exceeds the PSB buffer.
    pub fn get_extra_chunk(&self, idx: u32) -> Result<&'a [u8]> {
        let rel =
            self.extra_chunk_offsets
                .get(idx as usize)
                .ok_or(Error::InvalidPsb("extra chunk index out of bounds"))? as usize;
        let len = self
            .extra_chunk_lengths
            .get(idx as usize)
            .ok_or(Error::InvalidPsb("extra chunk length index out of bounds"))?
            as usize;
        let start = self
            .extra_chunk_data_offset
            .checked_add(rel)
            .ok_or(Error::InvalidPsb("extra chunk offset overflow"))?;
        let end = start
            .checked_add(len)
            .ok_or(Error::InvalidPsb("extra chunk end overflow"))?;
        self.data
            .get(start..end)
            .ok_or(Error::InvalidPsb("extra chunk slice out of bounds"))
    }

    pub(crate) fn parse_value_at(&self, offset: usize) -> Result<ValueRef<'a>> {
        let tag = *self
            .data
            .get(offset)
            .ok_or(Error::UnexpectedEof("psb value tag"))?;
        match tag {
            0x01 => Ok(ValueRef::Null),
            0x02 => Ok(ValueRef::Bool(true)),
            0x03 => Ok(ValueRef::Bool(false)),
            0x04 => Ok(ValueRef::Int(0)),
            0x05..=0x0c => {
                let width = usize::from(tag - 0x04);
                Ok(ValueRef::Int(read_signed_int_le(
                    self.data,
                    offset + 1,
                    width,
                )?))
            }
            0x15..=0x18 => {
                let width = usize::from(tag - 0x14);
                let idx = read_uint_le(self.data, offset + 1, width)?;
                let value = self.get_string(idx)?;
                Ok(ValueRef::String(value))
            }
            0x19..=0x1c => {
                let width = usize::from(tag - 0x18);
                let idx = read_uint_le(self.data, offset + 1, width)?;
                Ok(ValueRef::Resource(idx))
            }
            0x1d => Ok(ValueRef::Float(0.0)),
            0x1e => {
                let bytes = self
                    .data
                    .get(offset + 1..offset + 5)
                    .ok_or(Error::UnexpectedEof("psb f32"))?;
                Ok(ValueRef::Float(f32::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3],
                ])))
            }
            0x1f => {
                let bytes = self
                    .data
                    .get(offset + 1..offset + 9)
                    .ok_or(Error::UnexpectedEof("psb f64"))?;
                Ok(ValueRef::Double(f64::from_le_bytes([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ])))
            }
            0x20 => {
                let (offsets, values_base) = IntArrayRef::parse(self.data, offset + 1)?;
                Ok(ValueRef::List(ListRef {
                    psb: *self,
                    offsets,
                    values_base,
                }))
            }
            0x21 => {
                let (keys, after_keys) = IntArrayRef::parse(self.data, offset + 1)?;
                let (offsets, values_base) = IntArrayRef::parse(self.data, after_keys)?;
                if keys.len() != offsets.len() {
                    return Err(Error::InvalidPsb("object keys and offsets length mismatch"));
                }
                Ok(ValueRef::Object(ObjectRef {
                    psb: *self,
                    keys,
                    offsets,
                    values_base,
                }))
            }
            0x22..=0x25 => {
                let width = usize::from(tag - 0x21);
                let idx = read_uint_le(self.data, offset + 1, width)?;
                Ok(ValueRef::ExtraResource(idx))
            }
            other => Err(Error::InvalidPsbTag(other)),
        }
    }
}

impl std::fmt::Debug for PsbRef<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PsbRef")
            .field("version", &self.version)
            .field("flags", &self.flags)
            .field("len", &self.data.len())
            .field("names", &self.name_tails.len())
            .field("strings", &self.string_offsets.len())
            .field("chunks", &self.chunk_offsets.len())
            .field("extra_chunks", &self.extra_chunk_offsets.len())
            .finish()
    }
}

/// Zero-copy borrowed PSB value.
///
/// `Copy` because every variant holds either a primitive or a borrowed view into the PSB buffer.
#[derive(Debug, Copy, Clone)]
pub enum ValueRef<'a> {
    /// Null (`0x01`).
    Null,
    /// Boolean (`0x02` = true, `0x03` = false).
    Bool(bool),
    /// Signed integer (`0x04` = 0, `0x05..=0x0c` = 1..8-byte signed LE integer).
    Int(i64),
    /// 32-bit IEEE 754 float (`0x1d` = 0.0, `0x1e` = f32 LE).
    Float(f32),
    /// 64-bit IEEE 754 double (`0x1f` = f64 LE).
    Double(f64),
    /// Borrowed UTF-8 string from the string table (`0x15..=0x18`).
    String(&'a str),
    /// Index into `chunks` (`0x19..=0x1c`). Resolve bytes via [`PsbRef::get_chunk`].
    Resource(u32),
    /// Index into PSB v4 `extra_chunks` (`0x22..=0x25`). Resolve bytes via [`PsbRef::get_extra_chunk`].
    ExtraResource(u32),
    /// Borrowed list view (`0x20`).
    List(ListRef<'a>),
    /// Borrowed object/dictionary view (`0x21`).
    Object(ObjectRef<'a>),
}

impl<'a> ValueRef<'a> {
    /// Returns `true` if this value is [`ValueRef::Null`].
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns the boolean value if this is [`ValueRef::Bool`].
    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Returns the integer value if this is [`ValueRef::Int`].
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the non-negative integer value as `u64` if this is [`ValueRef::Int`] and `>= 0`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Int(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Returns the float value if this is [`ValueRef::Float`].
    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            _ => None,
        }
    }

    /// Returns the double value if this is [`ValueRef::Double`], or widens [`ValueRef::Float`]
    /// (M2 encodes `0.0` with the 0-byte float tag `0x1d`).
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Double(v) => Some(v),
            Self::Float(v) => Some(f64::from(v)),
            _ => None,
        }
    }

    /// Returns the borrowed string slice if this is [`ValueRef::String`].
    #[inline]
    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Returns the chunk index if this is [`ValueRef::Resource`].
    #[inline]
    pub fn as_resource(&self) -> Option<u32> {
        match *self {
            Self::Resource(idx) => Some(idx),
            _ => None,
        }
    }

    /// Returns the extra chunk index if this is [`ValueRef::ExtraResource`].
    #[inline]
    pub fn as_extra_resource(&self) -> Option<u32> {
        match *self {
            Self::ExtraResource(idx) => Some(idx),
            _ => None,
        }
    }

    /// Returns the list view if this is [`ValueRef::List`].
    #[inline]
    pub fn as_list(&self) -> Option<ListRef<'a>> {
        match *self {
            Self::List(list) => Some(list),
            _ => None,
        }
    }

    /// Returns the object view if this is [`ValueRef::Object`].
    #[inline]
    pub fn as_object(&self) -> Option<ObjectRef<'a>> {
        match *self {
            Self::Object(obj) => Some(obj),
            _ => None,
        }
    }

    /// Shorthand for object key lookup when this value is [`ValueRef::Object`].
    ///
    /// Returns `Ok(None)` if this value is not an object or the key is absent.
    ///
    /// # Errors
    /// Returns an error if the matched child value is malformed.
    pub fn get(&self, key: &str) -> Result<Option<ValueRef<'a>>> {
        match *self {
            Self::Object(obj) => obj.get(key),
            _ => Ok(None),
        }
    }

    /// Shorthand for list indexing when this value is [`ValueRef::List`].
    ///
    /// Returns `Ok(None)` if this value is not a list or `index` is out of bounds.
    ///
    /// # Errors
    /// Returns an error if the indexed child value is malformed.
    pub fn index(&self, index: usize) -> Result<Option<ValueRef<'a>>> {
        match *self {
            Self::List(list) => list.get(index),
            _ => Ok(None),
        }
    }
}

/// Zero-copy borrowed view over a PSB list (`0x20`).
///
/// `Copy` because it consists of a [`PsbRef`], an offset table view, and a base byte offset.
#[derive(Copy, Clone)]
pub struct ListRef<'a> {
    psb: PsbRef<'a>,
    offsets: IntArrayRef<'a>,
    values_base: usize,
}

impl std::fmt::Debug for ListRef<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListRef")
            .field("len", &self.offsets.len())
            .finish()
    }
}

impl<'a> ListRef<'a> {
    /// Returns the number of elements in the list.
    #[inline]
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// Returns `true` if the list has zero elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Parses and returns the element at `index`, or `Ok(None)` if `index >= self.len()`.
    ///
    /// # Errors
    /// Returns an error if the element offset overflows or the value is malformed.
    pub fn get(&self, index: usize) -> Result<Option<ValueRef<'a>>> {
        let Some(rel) = self.offsets.get(index) else {
            return Ok(None);
        };
        let pos = self
            .values_base
            .checked_add(rel as usize)
            .ok_or(Error::InvalidPsb("list element offset overflow"))?;
        self.psb.parse_value_at(pos).map(Some)
    }

    /// Returns an iterator over all elements of the list in order.
    #[inline]
    pub fn iter(&self) -> ListIter<'a> {
        ListIter {
            list: *self,
            index: 0,
        }
    }
}

/// Lazy iterator over a [`ListRef`].
pub struct ListIter<'a> {
    list: ListRef<'a>,
    index: usize,
}

impl<'a> Iterator for ListIter<'a> {
    type Item = Result<ValueRef<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.list.len() {
            return None;
        }
        let idx = self.index;
        self.index += 1;
        match self.list.get(idx) {
            Ok(Some(v)) => Some(Ok(v)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.list.len().saturating_sub(self.index);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ListIter<'_> {}

/// Zero-copy borrowed view over a PSB object / dictionary (`0x21`).
///
/// Key lookups run in `O(key.len() + log N)` directly against the double-array name trie and
/// sorted key ID table with zero heap allocations (`sub_1404cf230`).
///
/// `Copy` because it consists of a [`PsbRef`], two table views, and a base byte offset.
#[derive(Copy, Clone)]
pub struct ObjectRef<'a> {
    psb: PsbRef<'a>,
    keys: IntArrayRef<'a>,
    offsets: IntArrayRef<'a>,
    values_base: usize,
}

impl std::fmt::Debug for ObjectRef<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectRef")
            .field("len", &self.keys.len())
            .finish()
    }
}

impl<'a> ObjectRef<'a> {
    /// Returns the number of key-value pairs in this object.
    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Returns `true` if this object contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns the parent [`PsbRef`].
    #[inline]
    pub fn psb(&self) -> PsbRef<'a> {
        self.psb
    }

    /// Looks up `key` in this object with zero heap allocation (`sub_1404cf230`).
    ///
    /// # Errors
    /// Returns an error if the matched value is malformed.
    pub fn get(&self, key: &str) -> Result<Option<ValueRef<'a>>> {
        let Some(name_id) = self.psb.find_name_id(key) else {
            return Ok(None);
        };
        self.get_by_name_id(name_id)
    }

    /// Looks up a pre-resolved `name_id` via binary search over the sorted key array.
    ///
    /// # Errors
    /// Returns an error if the matched value is malformed.
    pub fn get_by_name_id(&self, name_id: u32) -> Result<Option<ValueRef<'a>>> {
        let Some(slot) = self.keys.binary_search(name_id) else {
            return Ok(None);
        };
        self.value_at_slot(slot).map(Some)
    }

    /// Returns `(name_id, value)` for the `slot`-th entry (`0..self.len()`).
    ///
    /// # Errors
    /// Returns an error if the entry value is malformed.
    pub fn entry_by_slot(&self, slot: usize) -> Result<Option<(u32, ValueRef<'a>)>> {
        let Some(name_id) = self.keys.get(slot) else {
            return Ok(None);
        };
        let value = self.value_at_slot(slot)?;
        Ok(Some((name_id, value)))
    }

    /// Iterates over all `(key, value)` pairs while reusing a single `String` scratch buffer
    /// across the entire object (zero per-entry heap allocations).
    ///
    /// # Errors
    /// Propagates any PSB decoding error or error returned by `f`.
    pub fn for_each_entry<F>(&self, mut f: F) -> Result<()>
    where
        F: FnMut(&str, ValueRef<'a>) -> Result<()>,
    {
        let mut key_buf = String::new();
        for slot in 0..self.keys.len() {
            let name_id = self
                .keys
                .get(slot)
                .ok_or(Error::InvalidPsb("object key slot out of bounds"))?;
            self.psb.resolve_name_into(name_id, &mut key_buf)?;
            let value = self.value_at_slot(slot)?;
            f(&key_buf, value)?;
        }
        Ok(())
    }

    /// Returns a zero-allocation iterator yielding `(name_id, ValueRef)` pairs.
    #[inline]
    pub fn iter_ids(&self) -> ObjectIdIter<'a> {
        ObjectIdIter {
            obj: *self,
            slot: 0,
        }
    }

    /// Returns an iterator yielding owned `(String, ValueRef)` pairs.
    ///
    /// For large objects (such as `voice_info.psb.m` with 14k entries), prefer
    /// [`Self::for_each_entry`] or [`Self::iter_ids`] + [`PsbRef::resolve_name_into`].
    #[inline]
    pub fn iter(&self) -> ObjectIter<'a> {
        ObjectIter {
            obj: *self,
            slot: 0,
        }
    }

    fn value_at_slot(&self, slot: usize) -> Result<ValueRef<'a>> {
        let rel = self
            .offsets
            .get(slot)
            .ok_or(Error::InvalidPsb("object value slot out of bounds"))?;
        let pos = self
            .values_base
            .checked_add(rel as usize)
            .ok_or(Error::InvalidPsb("object value offset overflow"))?;
        self.psb.parse_value_at(pos)
    }
}

/// Zero-allocation iterator yielding `(name_id, ValueRef)` entries from an [`ObjectRef`].
pub struct ObjectIdIter<'a> {
    obj: ObjectRef<'a>,
    slot: usize,
}

impl<'a> Iterator for ObjectIdIter<'a> {
    type Item = Result<(u32, ValueRef<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.slot >= self.obj.len() {
            return None;
        }
        let slot = self.slot;
        self.slot += 1;
        match self.obj.entry_by_slot(slot) {
            Ok(Some(pair)) => Some(Ok(pair)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.obj.len().saturating_sub(self.slot);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ObjectIdIter<'_> {}

/// Iterator yielding `(String, ValueRef)` entries from an [`ObjectRef`].
pub struct ObjectIter<'a> {
    obj: ObjectRef<'a>,
    slot: usize,
}

impl<'a> Iterator for ObjectIter<'a> {
    type Item = Result<(String, ValueRef<'a>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.slot >= self.obj.len() {
            return None;
        }
        let slot = self.slot;
        self.slot += 1;
        match self.obj.entry_by_slot(slot) {
            Ok(Some((id, val))) => match self.obj.psb.resolve_name(id) {
                Ok(name) => Some(Ok((name, val))),
                Err(e) => Some(Err(e)),
            },
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.obj.len().saturating_sub(self.slot);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for ObjectIter<'_> {}

fn parse_optional_array(data: &[u8], offset: usize) -> Result<IntArrayRef<'_>> {
    if offset == 0 {
        Ok(IntArrayRef::EMPTY)
    } else {
        Ok(IntArrayRef::parse(data, offset)?.0)
    }
}

#[inline]
fn read_u32_le(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

#[inline]
fn read_uint_le(data: &[u8], offset: usize, width: usize) -> Result<u32> {
    let bytes = data
        .get(offset..offset + width)
        .ok_or(Error::UnexpectedEof("psb unsigned integer"))?;
    Ok(match width {
        0 => 0,
        1 => u32::from(bytes[0]),
        2 => u32::from(u16::from_le_bytes([bytes[0], bytes[1]])),
        3 => u32::from(bytes[0]) | (u32::from(bytes[1]) << 8) | (u32::from(bytes[2]) << 16),
        4 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        _ => return Err(Error::InvalidPsb("unsigned integer width > 4")),
    })
}

#[inline]
fn read_signed_int_le(data: &[u8], offset: usize, width: usize) -> Result<i64> {
    let bytes = data
        .get(offset..offset + width)
        .ok_or(Error::UnexpectedEof("psb signed integer"))?;
    if width == 0 || width > 8 {
        return Err(Error::InvalidPsb("invalid signed integer width"));
    }
    let fill = if bytes[width - 1] & 0x80 != 0 {
        0xff
    } else {
        0x00
    };
    let mut buf = [fill; 8];
    buf[..width].copy_from_slice(bytes);
    Ok(i64::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to encode a packed `IntArray` (`0x0d..=0x10`) for synthetic PSB tests.
    fn write_int_array(out: &mut Vec<u8>, values: &[u32]) {
        let count = values.len() as u32;
        out.push(0x10);
        out.extend_from_slice(&count.to_le_bytes());
        out.push(0x10);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }

    /// Builds a valid double-array name trie (`tree`, `parents`, `tails`) for small test key sets.
    fn build_name_trie(names: &[&str]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        // Simple trie first, then allocate double-array slots.
        #[derive(Default)]
        struct Node {
            children: Vec<(u8, usize)>,
            leaf_id: Option<u32>,
        }
        let mut nodes = vec![Node::default()];
        for (id, name) in names.iter().enumerate() {
            let mut cur = 0usize;
            for b in name.bytes().chain(core::iter::once(0u8)) {
                if let Some(&(_, next)) = nodes[cur].children.iter().find(|&&(c, _)| c == b) {
                    cur = next;
                } else {
                    let next = nodes.len();
                    nodes.push(Node::default());
                    nodes[cur].children.push((b, next));
                    cur = next;
                }
            }
            nodes[cur].leaf_id = Some(id as u32);
        }

        let mut tree: Vec<u32> = vec![0];
        let mut parents: Vec<u32> = vec![0];
        let mut used: Vec<bool> = vec![true];
        let mut tails: Vec<u32> = vec![0; names.len()];
        let mut node_to_slot: Vec<usize> = vec![0; nodes.len()];

        // BFS placement
        let mut queue = std::collections::VecDeque::new();
        queue.push_back(0usize);
        while let Some(nid) = queue.pop_front() {
            let slot = node_to_slot[nid];
            if let Some(leaf_id) = nodes[nid].leaf_id {
                tree[slot] = leaf_id;
                tails[leaf_id as usize] = slot as u32;
                continue;
            }
            if nodes[nid].children.is_empty() {
                continue;
            }
            let mut base = 1usize;
            'search: loop {
                for &(b, _) in &nodes[nid].children {
                    let target = base + usize::from(b);
                    if target < used.len() && used[target] {
                        base += 1;
                        continue 'search;
                    }
                }
                break;
            }
            tree[slot] = base as u32;
            let children = nodes[nid].children.clone();
            for (b, child_nid) in children {
                let target = base + usize::from(b);
                if target >= used.len() {
                    let new_len = target + 1;
                    used.resize(new_len, false);
                    tree.resize(new_len, 0);
                    parents.resize(new_len, 0);
                }
                used[target] = true;
                parents[target] = slot as u32;
                node_to_slot[child_nid] = target;
                queue.push_back(child_nid);
            }
        }

        (tree, parents, tails)
    }

    #[test]
    fn parse_synthetic_psb_v4_with_all_value_types_and_extra_chunks() {
        let keys = [
            "big_i64", "bool_f", "bool_t", "dbl", "extra", "flt", "list", "neg_i8", "null_v",
            "res", "str_v",
        ];
        let (tree, parents, tails) = build_name_trie(&keys);

        let mut buf = vec![0u8; 0x38];
        buf[0..4].copy_from_slice(&MAGIC_PSB);
        buf[4..6].copy_from_slice(&4u16.to_le_bytes());
        buf[6..8].copy_from_slice(&0u16.to_le_bytes());

        // Names section
        let names_off = buf.len() as u32;
        write_int_array(&mut buf, &tree);
        write_int_array(&mut buf, &parents);
        write_int_array(&mut buf, &tails);

        // String table
        let strings_offsets_off = buf.len() as u32;
        write_int_array(&mut buf, &[0, 6]);
        let strings_data_off = buf.len() as u32;
        buf.extend_from_slice(b"hello\0world\0");

        // Chunks table
        let chunk_offsets_off = buf.len() as u32;
        write_int_array(&mut buf, &[0]);
        let chunk_lengths_off = buf.len() as u32;
        write_int_array(&mut buf, &[4]);
        let chunk_data_off = buf.len() as u32;
        buf.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);

        // Extra chunks table (v4)
        let extra_offsets_off = buf.len() as u32;
        write_int_array(&mut buf, &[0]);
        let extra_lengths_off = buf.len() as u32;
        write_int_array(&mut buf, &[5]);
        let extra_data_off = buf.len() as u32;
        buf.extend_from_slice(b"EXTRA");

        // Encode root object values in key_id order (0..11)
        let mut vals = Vec::new();
        let mut val_offsets = Vec::new();

        // 0: big_i64 (5-byte positive > 2 GiB, matching image_body.bin offsets)
        val_offsets.push(vals.len() as u32);
        vals.push(0x09);
        vals.extend_from_slice(&2_256_039_796i64.to_le_bytes()[..5]);

        // 1: bool_f
        val_offsets.push(vals.len() as u32);
        vals.push(0x03);

        // 2: bool_t
        val_offsets.push(vals.len() as u32);
        vals.push(0x02);

        // 3: dbl
        val_offsets.push(vals.len() as u32);
        vals.push(0x1f);
        vals.extend_from_slice(&3.5f64.to_le_bytes());

        // 4: extra (ExtraResource 0)
        val_offsets.push(vals.len() as u32);
        vals.push(0x22);
        vals.push(0);

        // 5: flt
        val_offsets.push(vals.len() as u32);
        vals.push(0x1e);
        vals.extend_from_slice(&1.25f32.to_le_bytes());

        // 6: list [0, "world"]
        val_offsets.push(vals.len() as u32);
        vals.push(0x20);
        write_int_array(&mut vals, &[0, 1]);
        vals.push(0x04); // Int(0)
        vals.push(0x15); // String(1)
        vals.push(1);

        // 7: neg_i8 (-42)
        val_offsets.push(vals.len() as u32);
        vals.push(0x05);
        vals.push((-42i8) as u8);

        // 8: null_v
        val_offsets.push(vals.len() as u32);
        vals.push(0x01);

        // 9: res (Resource 0)
        val_offsets.push(vals.len() as u32);
        vals.push(0x19);
        vals.push(0);

        // 10: str_v ("hello")
        val_offsets.push(vals.len() as u32);
        vals.push(0x15);
        vals.push(0);

        let entries_off = buf.len() as u32;
        buf.push(0x21);
        let key_ids: Vec<u32> = (0..keys.len() as u32).collect();
        write_int_array(&mut buf, &key_ids);
        write_int_array(&mut buf, &val_offsets);
        buf.extend_from_slice(&vals);

        // Patch header offsets
        buf[0x08..0x0c].copy_from_slice(&names_off.to_le_bytes());
        buf[0x0c..0x10].copy_from_slice(&names_off.to_le_bytes());
        buf[0x10..0x14].copy_from_slice(&strings_offsets_off.to_le_bytes());
        buf[0x14..0x18].copy_from_slice(&strings_data_off.to_le_bytes());
        buf[0x18..0x1c].copy_from_slice(&chunk_offsets_off.to_le_bytes());
        buf[0x1c..0x20].copy_from_slice(&chunk_lengths_off.to_le_bytes());
        buf[0x20..0x24].copy_from_slice(&chunk_data_off.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&entries_off.to_le_bytes());
        buf[0x2c..0x30].copy_from_slice(&extra_offsets_off.to_le_bytes());
        buf[0x30..0x34].copy_from_slice(&extra_lengths_off.to_le_bytes());
        buf[0x34..0x38].copy_from_slice(&extra_data_off.to_le_bytes());

        let psb = PsbRef::parse(&buf).unwrap();
        assert_eq!(psb.version(), 4);
        assert_eq!(psb.name_count(), keys.len());
        assert_eq!(psb.chunk_count(), 1);
        assert_eq!(psb.extra_chunk_count(), 1);

        let root = psb.root_object().unwrap();
        assert_eq!(root.len(), keys.len());
        assert_eq!(
            root.get("big_i64").unwrap().unwrap().as_u64(),
            Some(2_256_039_796)
        );
        assert_eq!(root.get("bool_t").unwrap().unwrap().as_bool(), Some(true));
        assert_eq!(root.get("bool_f").unwrap().unwrap().as_bool(), Some(false));
        assert_eq!(root.get("neg_i8").unwrap().unwrap().as_i64(), Some(-42));
        assert_eq!(root.get("flt").unwrap().unwrap().as_f32(), Some(1.25));
        assert_eq!(root.get("dbl").unwrap().unwrap().as_f64(), Some(3.5));
        assert!(root.get("null_v").unwrap().unwrap().is_null());
        assert_eq!(root.get("str_v").unwrap().unwrap().as_str(), Some("hello"));
        assert!(root.get("missing_key").unwrap().is_none());

        let res_idx = root.get("res").unwrap().unwrap().as_resource().unwrap();
        assert_eq!(psb.get_chunk(res_idx).unwrap(), &[0xde, 0xad, 0xbe, 0xef]);

        let extra_idx = root
            .get("extra")
            .unwrap()
            .unwrap()
            .as_extra_resource()
            .unwrap();
        assert_eq!(psb.get_extra_chunk(extra_idx).unwrap(), b"EXTRA");

        let list = root.get("list").unwrap().unwrap().as_list().unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list.get(0).unwrap().unwrap().as_i64(), Some(0));
        assert_eq!(list.get(1).unwrap().unwrap().as_str(), Some("world"));

        let mut seen = Vec::new();
        root.for_each_entry(|k, _| {
            seen.push(k.to_owned());
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, keys);
    }
}
