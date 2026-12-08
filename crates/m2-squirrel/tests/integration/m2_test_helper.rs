//! Minimal self-contained M2LIB `mzs\0`/`mdf\0` + PSB v3 reader used ONLY by integration tests
//! to read `script_info.psb.m` and `script_body.bin` from `SGRE_DIR` without depending on `m2-archive`.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

/// Extracts the M2 archive global key dynamically from `SGRE_DIR/sgre_steam.exe` (verified at
/// `0x140048590` where `"-outputlog"` at `0x1405c0248` is immediately followed by the key).
pub fn extract_global_key(sgre_dir: &Path) -> Result<String, String> {
    let exe_path = sgre_dir.join("sgre_steam.exe");
    let bytes = std::fs::read(&exe_path)
        .map_err(|e| format!("failed to read {}: {e}", exe_path.display()))?;
    let needle = b"-outputlog\0";
    let idx = bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .ok_or_else(|| "could not locate -outputlog marker in sgre_steam.exe".to_owned())?;
    let mut pos = idx + needle.len();
    while pos < bytes.len() && bytes[pos] == 0 {
        pos += 1;
    }
    let end = bytes[pos..]
        .iter()
        .position(|&b| b == 0)
        .map(|off| pos + off)
        .ok_or_else(|| "unterminated key string in sgre_steam.exe".to_owned())?;
    std::str::from_utf8(&bytes[pos..end])
        .map(str::to_owned)
        .map_err(|e| format!("invalid UTF-8 key: {e}"))
}

/// Decrypts and decompresses an M2 `mzs\0` (Zstd) or `mdf\0` (zlib) stream using the 131-byte
/// MD5 -> MT19937 keystream verified at `sgre_steam.exe` `0x140048590` / `0x1404d8570`.
pub fn decrypt_m2_stream(data: &[u8], global_key: &str, basename: &str) -> Result<Vec<u8>, String> {
    if data.len() < 8 {
        return Err("m2 stream too short".to_owned());
    }
    let magic = &data[0..4];
    let uncomp_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let key = derive_m2_key(global_key, basename, 131);

    let mut payload = data[8..].to_vec();
    for (i, b) in payload.iter_mut().enumerate() {
        *b ^= key[i % key.len()];
    }

    let out = match magic {
        b"mzs\0" => {
            let mut decoder = ruzstd::decoding::StreamingDecoder::new(payload.as_slice())
                .map_err(|e| format!("zstd init failed for {basename}: {e}"))?;
            let mut buf = Vec::with_capacity(uncomp_size);
            decoder
                .read_to_end(&mut buf)
                .map_err(|e| format!("zstd decode failed for {basename}: {e}"))?;
            buf
        }
        b"mdf\0" => {
            let mut decoder = flate2::read::ZlibDecoder::new(payload.as_slice());
            let mut buf = Vec::with_capacity(uncomp_size);
            decoder
                .read_to_end(&mut buf)
                .map_err(|e| format!("zlib decode failed for {basename}: {e}"))?;
            buf
        }
        _ => {
            return Err(format!("unknown m2 magic {:?} for {basename}", magic));
        }
    };

    if out.len() != uncomp_size {
        return Err(format!(
            "uncompressed size mismatch for {basename}: expected {uncomp_size}, got {}",
            out.len()
        ));
    }
    Ok(out)
}

fn derive_m2_key(global_key: &str, basename: &str, len: usize) -> Vec<u8> {
    let mut seed_input = String::with_capacity(global_key.len() + basename.len());
    seed_input.push_str(global_key);
    for ch in basename.chars() {
        seed_input.push(ch.to_ascii_lowercase());
    }
    let digest = md5_digest(seed_input.as_bytes());
    let init_key = [
        u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]),
        u32::from_le_bytes([digest[4], digest[5], digest[6], digest[7]]),
        u32::from_le_bytes([digest[8], digest[9], digest[10], digest[11]]),
        u32::from_le_bytes([digest[12], digest[13], digest[14], digest[15]]),
    ];
    let mut mt = Mt19937::from_array(&init_key);
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let word = mt.next_u32().to_le_bytes();
        for b in word {
            if out.len() < len {
                out.push(b);
            }
        }
    }
    out
}

/// Minimal RFC 1321 MD5 implementation for the test helper (zero extra crate dependencies).
fn md5_digest(msg: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];

    let mut padded = msg.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    padded.extend_from_slice(&bit_len.to_le_bytes());

    let (mut a0, mut b0, mut c0, mut d0) = (
        0x6745_2301u32,
        0xefcd_ab89u32,
        0x98ba_dcfeu32,
        0x1032_5476u32,
    );

    for chunk in padded.chunks_exact(64) {
        let mut m = [0u32; 16];
        for (i, w) in m.iter_mut().enumerate() {
            let o = i * 4;
            *w = u32::from_le_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&b0.to_le_bytes());
    out[8..12].copy_from_slice(&c0.to_le_bytes());
    out[12..16].copy_from_slice(&d0.to_le_bytes());
    out
}

/// Standard MT19937 (`init_by_array`, twist before tempering).
struct Mt19937 {
    mt: [u32; 624],
    idx: usize,
}

impl Mt19937 {
    fn from_array(init_key: &[u32]) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = 19_650_218;
        for i in 1..624 {
            mt[i] = 1_812_433_253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1usize;
        let mut j = 0usize;
        let k = 624.max(init_key.len());
        for _ in 0..k {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525u32)))
                .wrapping_add(init_key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941u32)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x8000_0000;
        Self { mt, idx: 624 }
    }

    fn twist(&mut self) {
        const MATRIX_A: u32 = 0x9908_b0df;
        const UPPER_MASK: u32 = 0x8000_0000;
        const LOWER_MASK: u32 = 0x7fff_ffff;
        for i in 0..624 {
            let y = (self.mt[i] & UPPER_MASK) | (self.mt[(i + 1) % 624] & LOWER_MASK);
            self.mt[i] =
                self.mt[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
        }
        self.idx = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.idx >= 624 {
            self.twist();
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
}

/// Decoded archive index from `script_info.psb.m`.
pub struct ScriptArchiveIndex {
    pub files: BTreeMap<String, (u64, u64)>,
    pub expire_suffixes: Vec<String>,
}

/// Minimal PSB v3 reader tailored for `script_info.psb.m` (`file_info` + `expire_suffix_list`).
pub fn parse_script_info_psb(data: &[u8]) -> Result<ScriptArchiveIndex, String> {
    if data.len() < 40 || &data[0..4] != b"PSB\0" {
        return Err("invalid PSB magic".to_owned());
    }
    let version = u16::from_le_bytes([data[4], data[5]]);
    if !(2..=4).contains(&version) {
        return Err(format!("unsupported PSB version {version}"));
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };
    let names_off = u32_at(12) as usize;
    let strings_off = u32_at(16) as usize;
    let strings_data_off = u32_at(20) as usize;
    let root_off = u32_at(36) as usize;

    let names = parse_psb_names(data, names_off)?;
    let strings = parse_psb_strings(data, strings_off, strings_data_off)?;

    let psb = PsbReader {
        data,
        names,
        strings,
    };
    let root = psb.read_value(root_off)?;
    let PsbVal::Obj(root_map) = root else {
        return Err("PSB root is not an object".to_owned());
    };

    let mut expire_suffixes = Vec::new();
    if let Some(PsbVal::Arr(arr)) = root_map.get("expire_suffix_list") {
        for v in arr {
            if let PsbVal::Str(s) = v {
                expire_suffixes.push(s.clone());
            }
        }
    }

    let mut files = BTreeMap::new();
    let Some(PsbVal::Obj(file_info)) = root_map.get("file_info") else {
        return Err("missing file_info in script_info.psb.m".to_owned());
    };
    for (name, val) in file_info {
        if let PsbVal::Arr(pair) = val {
            if pair.len() >= 2 {
                if let (PsbVal::Int(off), PsbVal::Int(sz)) = (&pair[0], &pair[1]) {
                    files.insert(name.clone(), (*off as u64, *sz as u64));
                }
            }
        }
    }

    Ok(ScriptArchiveIndex {
        files,
        expire_suffixes,
    })
}

enum PsbVal {
    Null,
    Int(i64),
    Str(String),
    Arr(Vec<PsbVal>),
    Obj(BTreeMap<String, PsbVal>),
}

struct PsbReader<'a> {
    data: &'a [u8],
    names: Vec<String>,
    strings: Vec<String>,
}

impl<'a> PsbReader<'a> {
    fn read_value(&self, off: usize) -> Result<PsbVal, String> {
        let tag = *self.data.get(off).ok_or("PSB EOF")?;
        match tag {
            0x01..=0x03 => Ok(PsbVal::Null),
            0x04 => Ok(PsbVal::Int(0)),
            0x05..=0x0C => {
                let n = (tag - 0x04) as usize;
                Ok(PsbVal::Int(read_signed_le(self.data, off + 1, n)?))
            }
            0x15..=0x18 => {
                let n = (tag - 0x14) as usize;
                let idx = read_unsigned_le(self.data, off + 1, n)? as usize;
                Ok(PsbVal::Str(
                    self.strings.get(idx).cloned().unwrap_or_default(),
                ))
            }
            0x20 => {
                let (offsets, data_start) = read_psb_int_array(self.data, off + 1)?;
                let mut items = Vec::with_capacity(offsets.len());
                for rel in offsets {
                    items.push(self.read_value(data_start + rel as usize)?);
                }
                Ok(PsbVal::Arr(items))
            }
            0x21 => {
                let (key_ids, next_off) = read_psb_int_array(self.data, off + 1)?;
                let (val_offs, data_start) = read_psb_int_array(self.data, next_off)?;
                let mut map = BTreeMap::new();
                for (kid, voff) in key_ids.into_iter().zip(val_offs) {
                    let key = self.names.get(kid as usize).cloned().unwrap_or_default();
                    let val = self.read_value(data_start + voff as usize)?;
                    map.insert(key, val);
                }
                Ok(PsbVal::Obj(map))
            }
            _ => Ok(PsbVal::Null),
        }
    }
}

fn read_unsigned_le(data: &[u8], off: usize, n: usize) -> Result<u64, String> {
    if off + n > data.len() {
        return Err("PSB unsigned EOF".to_owned());
    }
    let mut val = 0u64;
    for i in 0..n {
        val |= u64::from(data[off + i]) << (i * 8);
    }
    Ok(val)
}

fn read_signed_le(data: &[u8], off: usize, n: usize) -> Result<i64, String> {
    let raw = read_unsigned_le(data, off, n)?;
    let shift = 64usize.saturating_sub(n * 8);
    Ok(((raw << shift) as i64) >> shift)
}

fn read_psb_int_array(data: &[u8], off: usize) -> Result<(Vec<u64>, usize), String> {
    let count_tag = *data.get(off).ok_or("PSB int array EOF")?;
    if !(0x0D..=0x10).contains(&count_tag) {
        return Err(format!(
            "unexpected PSB int array count tag 0x{count_tag:02X}"
        ));
    }
    let count_bytes = (count_tag - 0x0C) as usize;
    let count = read_unsigned_le(data, off + 1, count_bytes)? as usize;
    let elem_tag_off = off + 1 + count_bytes;
    let elem_tag = *data.get(elem_tag_off).ok_or("PSB int array elem EOF")?;
    if !(0x0D..=0x14).contains(&elem_tag) {
        return Err(format!(
            "unexpected PSB int array elem tag 0x{elem_tag:02X}"
        ));
    }
    let elem_bytes = (elem_tag - 0x0C) as usize;
    let mut pos = elem_tag_off + 1;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(read_unsigned_le(data, pos, elem_bytes)?);
        pos += elem_bytes;
    }
    Ok((out, pos))
}

fn parse_psb_strings(
    data: &[u8],
    offsets_off: usize,
    data_off: usize,
) -> Result<Vec<String>, String> {
    let (offsets, _) = read_psb_int_array(data, offsets_off)?;
    let mut out = Vec::with_capacity(offsets.len());
    for rel in offsets {
        let start = data_off + rel as usize;
        let end = data[start..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| start + p)
            .ok_or("unterminated PSB string")?;
        out.push(String::from_utf8_lossy(&data[start..end]).into_owned());
    }
    Ok(out)
}

/// Decodes PSB v3 double-array trie for object property names (`names_off`).
fn parse_psb_names(data: &[u8], names_off: usize) -> Result<Vec<String>, String> {
    let (value_offsets, next1) = read_psb_int_array(data, names_off)?;
    let (tree, next2) = read_psb_int_array(data, next1)?;
    let (tails, _) = read_psb_int_array(data, next2)?;

    let mut out = Vec::with_capacity(tails.len());
    for &tail_idx in &tails {
        let mut bytes = Vec::new();
        let mut cur = tail_idx as usize;
        while cur != 0 {
            let parent = tree[cur] as usize;
            let ch = (cur - value_offsets[parent] as usize) as u8;
            if ch != 0 {
                bytes.push(ch);
            }
            cur = parent;
        }
        bytes.reverse();
        out.push(String::from_utf8_lossy(&bytes).into_owned());
    }
    Ok(out)
}
