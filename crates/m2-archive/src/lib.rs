//! Portable, zero-copy M2LIB archive, PSB, and streaming media decryption crate.
//!
//! Supports PC, `wasm32-unknown-unknown`, and `aarch64-linux-android` with zero C dependencies:
//! - [`crypto`]: MD5 + MT19937 key derivation (`derive_key`, `derive_key_into`) and `mzs\0` / `mdf\0`
//!   decryption + decompression ([`MzsDecoder`], [`decompress_m2`]).
//! - [`mkv`]: O(1)-seek streaming decryption for encrypted WebM files ([`MkvDecryptKey`],
//!   [`MkvDecryptReader`]).
//! - [`psb`]: Zero-copy PSB v2 / v3 / v4 binary parser ([`PsbRef`], [`ValueRef`], [`ListRef`],
//!   [`ObjectRef`]), including v4 `extra_chunks`.
//! - [`archive`]: Lazy `*_info.psb.m` index ([`ArchiveIndex`]) and direct-seek `*_body.bin`
//!   reader ([`ArchiveReader`]).

pub mod archive;
pub mod crypto;
pub mod error;
pub mod mkv;
pub mod psb;

pub use archive::{ArchiveEntryIter, ArchiveIndex, ArchiveReader, EntryInfo};
pub use crypto::{
    M2_KEY_LEN, M2Format, MAGIC_MDF, MAGIC_MZS, MKV_KEY_LEN, MzsDecoder, decompress_m2, derive_key,
    derive_key_into, inspect_format,
};
pub use error::{Error, Result};
pub use mkv::{MkvDecryptKey, MkvDecryptReader};
pub use psb::{
    ListIter, ListRef, MAGIC_PSB, ObjectIdIter, ObjectIter, ObjectRef, PsbRef, ValueRef,
};
