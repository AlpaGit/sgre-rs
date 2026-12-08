//! Atomic disk-backed [`m2_host::SaveStore`] implementation (`FileSaveStore`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use m2_host::{HostError, Result as HostResult, SaveStore};

/// Persistent disk save store writing each `(segment, file_id)` atomically via a temporary file
/// followed by rename.
pub struct FileSaveStore {
    root: PathBuf,
}

impl FileSaveStore {
    /// Creates a [`FileSaveStore`] rooted at `root` (directory created lazily on first save).
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self {
            root: root.as_ref().to_path_buf(),
        }
    }

    fn slot_path(&self, segment: &str, file_id: &str) -> PathBuf {
        let seg = sanitize_component(segment);
        let fid = sanitize_component(file_id);
        self.root.join(seg).join(format!("{fid}.sav"))
    }
}

impl SaveStore for FileSaveStore {
    fn load(&self, segment: &str, file_id: &str) -> HostResult<Option<Arc<[u8]>>> {
        let path = self.slot_path(segment, file_id);
        match fs::read(&path) {
            Ok(bytes) => Ok(Some(Arc::from(bytes.into_boxed_slice()))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(HostError::Io(e)),
        }
    }

    fn save(&mut self, segment: &str, file_id: &str, data: &[u8]) -> HostResult<()> {
        let path = self.slot_path(segment, file_id);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let pid = std::process::id();
        let tmp_name = format!(
            "{}.tmp.{pid}",
            path.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("slot.sav")
        );
        let tmp_path = path.with_file_name(tmp_name);

        {
            let mut f = fs::File::create(&tmp_path)?;
            f.write_all(data)?;
            f.sync_all()?;
        }

        if let Err(rename_err) = fs::rename(&tmp_path, &path) {
            // On Windows, replacing an existing file via `fs::rename` can fail with `AlreadyExists`
            // or `PermissionDenied` on certain filesystems; remove target and retry atomically.
            if path.exists() {
                let _ = fs::remove_file(&path);
                if let Err(e2) = fs::rename(&tmp_path, &path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(HostError::Io(e2));
                }
            } else {
                let _ = fs::remove_file(&tmp_path);
                return Err(HostError::Io(rename_err));
            }
        }
        Ok(())
    }

    fn delete(&mut self, segment: &str, file_id: &str) -> HostResult<()> {
        let path = self.slot_path(segment, file_id);
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(HostError::Io(e)),
        }
    }

    fn exists(&self, segment: &str, file_id: &str) -> bool {
        self.slot_path(segment, file_id).is_file()
    }
}

fn sanitize_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().max(1));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        out.push_str("default");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_save_load_overwrite_and_delete() {
        let tmp = std::env::temp_dir().join(format!("sgre_save_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let mut store = FileSaveStore::new(&tmp);

        assert!(!store.exists("system", "sys00"));
        assert!(store.load("system", "sys00").unwrap().is_none());

        store.save("system", "sys00", b"hello_sgre").unwrap();
        assert!(store.exists("system", "sys00"));
        assert_eq!(
            store.load("system", "sys00").unwrap().unwrap().as_ref(),
            b"hello_sgre"
        );

        // Overwrite existing file atomically.
        store.save("system", "sys00", b"updated_v2").unwrap();
        assert_eq!(
            store.load("system", "sys00").unwrap().unwrap().as_ref(),
            b"updated_v2"
        );

        store.delete("system", "sys00").unwrap();
        assert!(!store.exists("system", "sys00"));

        let _ = fs::remove_dir_all(&tmp);
    }
}
