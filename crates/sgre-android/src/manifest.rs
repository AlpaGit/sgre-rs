//! Remote pack `manifest.json` and optional APK `version.json` parsing and URL resolution.
//!
//! Shared schema with `sgre-web` and the pack server:
//! - `/pack/manifest.json` describes the pack version, archive decryption seed, per-archive
//!   `(info, body, info_size, body_size, sha256)` entries, and decrypted WebM movie entries.
//! - Every archive and movie request appends `?v=<sha256>` so CDN/nginx `immutable` caching works
//!   while any updated archive invalidates immediately.

use std::collections::BTreeMap;

use m2_host::vfs::normalize_rel_path;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Relative manifest filename under the pack base URL.
pub const MANIFEST_FILENAME: &str = "manifest.json";

/// Errors returned when parsing a pack manifest or version descriptor.
#[derive(Debug, Error)]
pub enum ManifestError {
    #[error("invalid manifest JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("manifest missing required field: {0}")]
    MissingField(&'static str),
}

/// Top-level `/pack/manifest.json` document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackManifest {
    pub version: String,
    pub seed: String,
    #[serde(default)]
    pub archives: BTreeMap<String, ArchiveManifestEntry>,
    #[serde(default)]
    pub movies: BTreeMap<String, MovieManifestEntry>,
}

/// Metadata for a single `*_info.psb.m` / `*_body.bin` archive pair in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchiveManifestEntry {
    pub info: String,
    pub body: String,
    pub info_size: u64,
    pub body_size: u64,
    pub sha256: String,
}

/// Metadata for a single `movie/*.webm` entry in `manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MovieManifestEntry {
    pub path: String,
    #[serde(default = "default_decrypted")]
    pub decrypted: bool,
    pub size: u64,
    pub sha256: String,
}

const fn default_decrypted() -> bool {
    true
}

/// Optional `<site_root>/version.json` payload checked asynchronously on startup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApkVersionInfo {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub version_code: u32,
    #[serde(default)]
    pub apk_url: Option<String>,
}

impl PackManifest {
    /// Parses and validates a `/pack/manifest.json` JSON string.
    ///
    /// # Errors
    /// Returns [`ManifestError`] if the JSON is malformed or required fields (`version`, `seed`)
    /// are empty.
    pub fn parse(json: &str) -> Result<Self, ManifestError> {
        let parsed: Self = serde_json::from_str(json)?;
        if parsed.version.trim().is_empty() {
            return Err(ManifestError::MissingField("version"));
        }
        if parsed.seed.is_empty() {
            return Err(ManifestError::MissingField("seed"));
        }
        Ok(parsed)
    }

    /// Resolves an `(info_path, body_path)` request from [`m2_host::Vfs`] to its manifest key and
    /// [`ArchiveManifestEntry`].
    pub fn find_archive(
        &self,
        info_path: &str,
        body_path: &str,
    ) -> Option<(&str, &ArchiveManifestEntry)> {
        let norm_info = normalize_rel_path(info_path).to_ascii_lowercase();
        let norm_body = normalize_rel_path(body_path).to_ascii_lowercase();

        for (key, entry) in &self.archives {
            let entry_info = normalize_rel_path(&entry.info).to_ascii_lowercase();
            let entry_body = normalize_rel_path(&entry.body).to_ascii_lowercase();
            if entry_info == norm_info && entry_body == norm_body {
                return Some((key.as_str(), entry));
            }
        }
        // Fallback: match by derived archive key (e.g. "proton/sound_info.psb.m" -> "proton/sound").
        let derived = norm_info
            .strip_suffix("_info.psb.m")
            .or_else(|| norm_info.strip_suffix("_info.psb"));
        if let Some(key) = derived {
            if let Some((k, v)) = self
                .archives
                .iter()
                .find(|(k, _)| normalize_rel_path(k).eq_ignore_ascii_case(key))
            {
                return Some((k.as_str(), v));
            }
        }
        None
    }

    /// Resolves a movie path (such as `"movie/sg_titlebg.webm"` or `"sg_titlebg.webm"`) to its
    /// [`MovieManifestEntry`].
    pub fn find_movie(&self, rel_path: &str) -> Option<&MovieManifestEntry> {
        let norm = normalize_rel_path(rel_path);
        if let Some(entry) = self.movies.get(&norm) {
            return Some(entry);
        }
        let lower = norm.to_ascii_lowercase();
        if let Some(entry) = self.movies.get(&lower) {
            return Some(entry);
        }
        let with_prefix = if lower.starts_with("movie/") {
            lower.clone()
        } else {
            format!("movie/{lower}")
        };
        if let Some(entry) = self.movies.get(&with_prefix) {
            return Some(entry);
        }
        self.movies.values().find(|entry| {
            let ep = normalize_rel_path(&entry.path).to_ascii_lowercase();
            ep == lower || ep == with_prefix
        })
    }
}

/// Normalizes a pack base URL so it always ends with `'/'`.
pub fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.ends_with('/') {
        trimmed.to_owned()
    } else {
        let mut out = String::with_capacity(trimmed.len() + 1);
        out.push_str(trimmed);
        out.push('/');
        out
    }
}

/// Builds a cache-busted asset URL `<base_url><rel_path>?v=<sha256>` (omitting `?v=` if `sha256`
/// is empty).
pub fn versioned_url(base_url: &str, rel_path: &str, sha256: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let rel = rel_path.trim_start_matches('/');
    if sha256.is_empty() {
        format!("{base}/{rel}")
    } else {
        format!("{base}/{rel}?v={sha256}")
    }
}

/// Derives `<site_root>/version.json` from a pack base URL.
///
/// For `https://host.example/pack/` returns `https://host.example/version.json`.
/// For `https://host.example/sgre/pack` returns `https://host.example/sgre/version.json`.
pub fn version_json_url(pack_url: &str) -> Option<String> {
    let trimmed = pack_url.trim().trim_end_matches('/');
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return None;
    }
    let scheme_end = trimmed.find("://")? + 3;
    let rest = &trimmed[scheme_end..];
    if let Some(stripped) = trimmed.strip_suffix("/pack") {
        return Some(format!("{stripped}/version.json"));
    }
    if let Some(slash) = rest.rfind('/') {
        let parent = &trimmed[..scheme_end + slash];
        Some(format!("{parent}/version.json"))
    } else {
        Some(format!("{trimmed}/version.json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_MANIFEST: &str = r#"{
        "version": "a1b2c3d4e5f6",
        "seed": "TestSeed123",
        "archives": {
            "script": {
                "info": "script_info.psb.m",
                "body": "script_body.bin",
                "info_size": 2200,
                "body_size": 615424,
                "sha256": "1111aaaa"
            },
            "proton/sound": {
                "info": "proton/sound_info.psb.m",
                "body": "proton/sound_body.bin",
                "info_size": 12000,
                "body_size": 100000000,
                "sha256": "2222bbbb"
            }
        },
        "movies": {
            "movie/sg_titlebg.webm": {
                "path": "movie/sg_titlebg.webm",
                "decrypted": true,
                "size": 12345678,
                "sha256": "3333cccc"
            }
        }
    }"#;

    #[test]
    fn parses_manifest_and_resolves_archives_and_movies() {
        let m = PackManifest::parse(SAMPLE_MANIFEST).unwrap();
        assert_eq!(m.version, "a1b2c3d4e5f6");
        assert_eq!(m.seed, "TestSeed123");

        let (k1, a1) = m
            .find_archive("script_info.psb.m", "script_body.bin")
            .expect("script archive");
        assert_eq!(k1, "script");
        assert_eq!(a1.sha256, "1111aaaa");
        assert_eq!(a1.body_size, 615_424);

        let (k2, a2) = m
            .find_archive("proton\\sound_info.psb.m", "proton\\sound_body.bin")
            .expect("proton/sound archive");
        assert_eq!(k2, "proton/sound");
        assert_eq!(a2.sha256, "2222bbbb");

        let mv = m
            .find_movie("sg_titlebg.webm")
            .expect("movie without movie/ prefix");
        assert!(mv.decrypted);
        assert_eq!(mv.size, 12_345_678);
        assert_eq!(
            m.find_movie("movie/SG_TITLEBG.WEBM").unwrap().sha256,
            "3333cccc"
        );
    }

    #[test]
    fn rejects_empty_version_or_seed() {
        assert!(PackManifest::parse(r#"{"version":"","seed":"x"}"#).is_err());
        assert!(PackManifest::parse(r#"{"version":"v1","seed":""}"#).is_err());
    }

    #[test]
    fn builds_versioned_and_site_root_urls() {
        assert_eq!(
            versioned_url("https://cdn.example/pack/", "image_body.bin", "deadbeef"),
            "https://cdn.example/pack/image_body.bin?v=deadbeef"
        );
        assert_eq!(
            versioned_url("https://cdn.example/pack", "/script_info.psb.m", ""),
            "https://cdn.example/pack/script_info.psb.m"
        );
        assert_eq!(
            version_json_url("https://cdn.example/pack/"),
            Some("https://cdn.example/version.json".to_owned())
        );
        assert_eq!(
            version_json_url("https://cdn.example/sgre/pack"),
            Some("https://cdn.example/sgre/version.json".to_owned())
        );
        assert_eq!(
            version_json_url("https://cdn.example"),
            Some("https://cdn.example/version.json".to_owned())
        );
    }
}
