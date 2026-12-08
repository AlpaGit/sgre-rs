//! Integration tests against a local STEINS;GATE RE:BOOT (`SGRE_DIR`) installation.
//!
//! All tests skip cleanly when `SGRE_DIR` is not set. Nothing inside `SGRE_DIR` is ever modified
//! or executed.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use m2_archive::{ArchiveReader, MkvDecryptReader, PsbRef};

/// Returns `<SGRE_DIR>/wind3d11data` if `SGRE_DIR` is set and exists, otherwise `None` so tests
/// skip cleanly on machines without the game installed.
fn sgre_data_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("SGRE_DIR")?;
    let data = PathBuf::from(dir).join("wind3d11data");
    if data.is_dir() { Some(data) } else { None }
}

/// Reads `SGRE_KEY` from env if set, otherwise extracts the archive seed read-only from
/// `SGRE_DIR/sgre_steam.exe` (`sub_140048590` @ `0x1405c0258`, immediately after `"-outputlog\0"`).
fn sgre_key() -> String {
    if let Ok(k) = std::env::var("SGRE_KEY")
        && !k.is_empty()
    {
        return k;
    }
    let root = PathBuf::from(
        std::env::var_os("SGRE_DIR").expect("SGRE_DIR must be set when calling sgre_key()"),
    );
    let exe = root.join("sgre_steam.exe");
    let bytes = std::fs::read(&exe)
        .unwrap_or_else(|e| panic!("failed to read {} (or set SGRE_KEY): {e}", exe.display()));
    let needle = b"-outputlog\0";
    let idx = bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("could not locate -outputlog marker in sgre_steam.exe");
    let mut pos = idx + needle.len();
    while pos < bytes.len() && bytes[pos] == 0 {
        pos += 1;
    }
    let end = bytes[pos..]
        .iter()
        .position(|&b| b == 0)
        .map(|off| pos + off)
        .expect("unterminated archive seed in sgre_steam.exe");
    std::str::from_utf8(&bytes[pos..end])
        .expect("UTF-8 archive seed")
        .to_owned()
}

fn open_archive(data_dir: &Path, prefix: &str, seed: &str) -> ArchiveReader<File> {
    let info = data_dir.join(format!("{prefix}_info.psb.m"));
    let body = data_dir.join(format!("{prefix}_body.bin"));
    ArchiveReader::open_file(&info, &body, seed)
        .unwrap_or_else(|e| panic!("failed to open archive `{prefix}`: {e}"))
}

#[test]
fn open_all_11_sgre_archives_and_validate_bounds() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping integration test");
        return;
    };
    let seed = sgre_key();

    let expected_archives = [
        ("config", 21usize),
        ("font", 12),
        ("image", 769),
        ("map", 0),
        ("motion", 137),
        ("scenario", 189),
        ("script", 72),
        ("sound", 672),
        ("voice", 14_475),
        ("proton/sound", 672),
        ("proton/voice", 14_475),
    ];

    for (prefix, expected_count) in expected_archives {
        let reader = open_archive(&data_dir, prefix, &seed);
        let body_len = data_dir
            .join(format!("{prefix}_body.bin"))
            .metadata()
            .unwrap()
            .len();
        let index = reader.index();
        let count = index.len();
        assert_eq!(count, expected_count, "archive `{prefix}` entry count");

        let mut checked = 0usize;
        index
            .for_each_entry(|name, info| {
                assert!(
                    info.offset.saturating_add(info.size) <= body_len,
                    "archive `{prefix}` entry `{name}` ({:?}) exceeds body len {body_len}",
                    info
                );
                checked += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(checked, count);

        eprintln!(
            "archive {prefix:<13}: {count:>6} entries, suffixes={:?}, body={} bytes",
            index.expire_suffixes(),
            body_len
        );
    }
}

#[test]
fn decompress_all_72_squirrel_scripts() {
    let Some(data_dir) = sgre_data_dir() else {
        return;
    };
    let seed = sgre_key();
    let mut reader = open_archive(&data_dir, "script", &seed);
    assert_eq!(reader.index().len(), 72);

    let entries: Vec<_> = reader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    let mut buf = Vec::new();
    let mut total_bytes = 0usize;
    for (name, info) in &entries {
        reader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap_or_else(|e| panic!("failed to decompress script `{name}`: {e}"));
        assert!(
            buf.starts_with(b"\xfa\xfaRIQS"),
            "script `{name}` does not start with Squirrel bytecode magic: {:02x?}",
            &buf[..buf.len().min(8)]
        );
        total_bytes += buf.len();
    }
    eprintln!(
        "script_body.bin: all {} scripts verified (\\xfa\\xfaRIQS), total {} bytes decompressed",
        entries.len(),
        total_bytes
    );
}

#[test]
fn parse_psb_v3_config_scenario_and_audio_archives() {
    let Some(data_dir) = sgre_data_dir() else {
        return;
    };
    let seed = sgre_key();
    let mut buf = Vec::new();

    // 1. config archive: inspect init entry
    {
        let mut reader = open_archive(&data_dir, "config", &seed);
        let init_name = reader
            .index()
            .iter()
            .filter_map(|r| r.ok())
            .map(|(n, _)| n)
            .find(|n| n.contains("init"))
            .expect("config archive should contain an init entry");
        reader.read_entry_into(&init_name, &mut buf).unwrap();
        let psb = PsbRef::parse(&buf).unwrap();
        assert_eq!(psb.version(), 3, "config `{init_name}` should be PSB v3");
        let root = psb.root_object().unwrap();
        assert!(!root.is_empty());
        eprintln!(
            "config `{init_name}`: PSB v{}, flags=0x{:04x}, {} root keys",
            psb.version(),
            psb.flags(),
            root.len()
        );
    }

    // 2. scenario archive: parse several .ks.scn.m entries
    {
        let mut reader = open_archive(&data_dir, "scenario", &seed);
        let scn_entries: Vec<_> = reader
            .index()
            .iter()
            .filter_map(|r| r.ok())
            .filter(|(n, _)| reader.index().decrypt_name(n).ends_with(".ks.scn.m"))
            .take(5)
            .collect();
        assert!(
            scn_entries.len() == 5,
            "scenario archive should contain .ks.scn.m entries (suffixes={:?})",
            reader.index().expire_suffixes()
        );
        for (name, info) in &scn_entries {
            reader
                .read_entry_by_info_into(name, *info, &mut buf)
                .unwrap();
            let psb = PsbRef::parse(&buf).unwrap();
            assert_eq!(psb.version(), 3, "scenario `{name}` should be PSB v3");
            let root = psb.root_object().unwrap();
            assert!(
                root.get("scenes").unwrap().is_some(),
                "scenario `{name}` missing `scenes`"
            );
        }
        eprintln!(
            "scenario: verified {} .ks.scn.m PSB v3 entries (first=`{}` -> `{}`)",
            scn_entries.len(),
            scn_entries[0].0,
            reader.index().decrypt_name(&scn_entries[0].0)
        );
    }

    // 3. proton/sound and proton/voice: verify plain PSB v3 sound_archive + MS-ADPCM / PCM fmt
    for prefix in ["proton/sound", "proton/voice"] {
        let mut reader = open_archive(&data_dir, prefix, &seed);
        let sample: Vec<_> = reader
            .index()
            .iter()
            .take(16)
            .collect::<m2_archive::Result<Vec<_>>>()
            .unwrap();
        assert!(!sample.is_empty());

        let mut adpcm_count = 0usize;
        let mut pcm_count = 0usize;
        let mut non_archive_count = 0usize;
        for (name, info) in &sample {
            reader
                .read_entry_by_info_into(name, *info, &mut buf)
                .unwrap();
            let psb = PsbRef::parse(&buf).unwrap();
            assert_eq!(psb.version(), 3, "{prefix} `{name}` should be PSB v3");
            let root = psb.root_object().unwrap();
            let id = root.get("id").unwrap().and_then(|v| v.as_str());
            if id != Some("sound_archive") {
                non_archive_count += 1;
                continue;
            }
            // Walk `voice` -> track -> `archData` -> `fmt` (or nested object holding `archData`).
            fn find_arch_fmt<'a>(
                val: m2_archive::ValueRef<'a>,
            ) -> Option<m2_archive::ValueRef<'a>> {
                match val {
                    m2_archive::ValueRef::Object(obj) => {
                        if let Ok(Some(m2_archive::ValueRef::Object(arch))) = obj.get("archData")
                            && let Ok(Some(fmt)) = arch.get("fmt")
                        {
                            return Some(fmt);
                        }
                        for (_, child) in obj.iter_ids().filter_map(|r| r.ok()) {
                            if let Some(found) = find_arch_fmt(child) {
                                return Some(found);
                            }
                        }
                        None
                    }
                    m2_archive::ValueRef::List(list) => {
                        for child in list.iter().filter_map(|r| r.ok()) {
                            if let Some(found) = find_arch_fmt(child) {
                                return Some(found);
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }

            let fmt_val = find_arch_fmt(m2_archive::ValueRef::Object(root))
                .unwrap_or_else(|| panic!("{prefix} `{name}` missing archData.fmt"));
            let fmt_idx = fmt_val
                .as_resource()
                .unwrap_or_else(|| panic!("{prefix} `{name}` archData.fmt is not a Resource"));
            let fmt_bytes = psb.get_chunk(fmt_idx).unwrap();
            assert!(fmt_bytes.len() >= 16, "WAVEFORMATEX too short");
            let format_tag = u16::from_le_bytes([fmt_bytes[0], fmt_bytes[1]]);
            match format_tag {
                0x0001 => pcm_count += 1,
                0x0002 => adpcm_count += 1,
                other => panic!(
                    "{prefix} `{name}` unexpected audio format tag 0x{other:04x} (expected PCM or MS-ADPCM)"
                ),
            }
        }
        assert!(
            adpcm_count + pcm_count >= 5,
            "{prefix}: expected at least 5 sound_archive entries, found {} (non_archive={non_archive_count})",
            adpcm_count + pcm_count
        );
        eprintln!(
            "{prefix}: verified {} PSB v3 sound_archive entries (MS-ADPCM={adpcm_count}, PCM={pcm_count}, other={non_archive_count})",
            adpcm_count + pcm_count
        );
    }
}

#[test]
fn parse_psb_v4_images_and_motions_and_measure_zstd_throughput() {
    let Some(data_dir) = sgre_data_dir() else {
        return;
    };
    let seed = sgre_key();
    let mut buf = Vec::new();

    // 1. image_body.bin: verify attention & ev_d001a (PSB v4 with chunks + extra_chunks)
    {
        let mut reader = open_archive(&data_dir, "image", &seed);
        let targets = ["attention", "ev_d001a"];
        for needle in targets {
            let (name, info) = reader
                .index()
                .iter()
                .filter_map(|r| r.ok())
                .find(|(n, _)| {
                    let base = n.rsplit('/').next().unwrap_or(n);
                    base == needle || base.starts_with(&format!("{needle}."))
                })
                .unwrap_or_else(|| panic!("image archive missing `{needle}`"));

            let t0 = Instant::now();
            reader
                .read_entry_by_info_into(&name, info, &mut buf)
                .unwrap();
            let dt = t0.elapsed();

            let psb = PsbRef::parse(&buf).unwrap();
            assert_eq!(psb.version(), 4, "image `{name}` should be PSB v4");
            let root = psb.root_object().unwrap();
            assert!(!root.is_empty());
            assert!(
                psb.chunk_count() > 0 || psb.extra_chunk_count() > 0,
                "image `{name}` should have texture chunks"
            );
            for idx in 0..psb.chunk_count() as u32 {
                assert!(!psb.get_chunk(idx).unwrap().is_empty());
            }
            for idx in 0..psb.extra_chunk_count() as u32 {
                assert!(!psb.get_extra_chunk(idx).unwrap().is_empty());
            }

            eprintln!(
                "image `{name}`: PSB v{}, comp={} B, uncomp={} B, chunks={}, extra_chunks={}, time={:.2?}",
                psb.version(),
                info.size,
                buf.len(),
                psb.chunk_count(),
                psb.extra_chunk_count(),
                dt
            );
        }
    }

    // 2. motion_body.bin: pick a large E-mote rig (~19 MB compressed) and a smaller UI motion
    {
        let mut reader = open_archive(&data_dir, "motion", &seed);
        let mut all_motions: Vec<_> = reader
            .index()
            .iter()
            .collect::<m2_archive::Result<Vec<_>>>()
            .unwrap();
        all_motions.sort_by_key(|(_, info)| info.size);

        // Largest entry (or one near ~19 MB) = full E-mote rig, plus a small UI motion.
        let largest = all_motions.last().cloned().unwrap();
        let near_19mb = all_motions
            .iter()
            .min_by_key(|(_, info)| info.size.abs_diff(19 * 1024 * 1024))
            .cloned()
            .unwrap();
        let ui_motion = all_motions
            .iter()
            .find(|(n, info)| info.size > 1024 && info.size < 2 * 1024 * 1024 && !n.is_empty())
            .cloned()
            .unwrap();

        let mut samples = vec![ui_motion, near_19mb];
        if largest.0 != samples[1].0 {
            samples.push(largest);
        }

        for (name, info) in samples {
            let t0 = Instant::now();
            reader
                .read_entry_by_info_into(&name, info, &mut buf)
                .unwrap();
            let dt = t0.elapsed();

            let psb = PsbRef::parse(&buf).unwrap();
            assert_eq!(psb.version(), 4, "motion `{name}` should be PSB v4");
            let root = psb.root_object().unwrap();
            assert!(!root.is_empty());

            // Verify every chunk and extra_chunk slice resolves cleanly.
            let mut extra_total = 0usize;
            for idx in 0..psb.extra_chunk_count() as u32 {
                extra_total += psb.get_extra_chunk(idx).unwrap().len();
            }

            let mb_uncomp = buf.len() as f64 / (1024.0 * 1024.0);
            let mb_comp = info.size as f64 / (1024.0 * 1024.0);
            let secs = dt.as_secs_f64();
            let throughput = if secs > 0.0 { mb_uncomp / secs } else { 0.0 };

            eprintln!(
                "motion `{name}`: PSB v{}, comp={mb_comp:.2} MiB -> uncomp={mb_uncomp:.2} MiB in {:.2?} ({throughput:.1} MiB/s out), chunks={}, extra_chunks={} ({} B)",
                psb.version(),
                dt,
                psb.chunk_count(),
                psb.extra_chunk_count(),
                extra_total
            );
        }
    }
}

#[test]
fn decrypt_all_85_webm_movie_headers_and_random_seek() {
    let Some(data_dir) = sgre_data_dir() else {
        return;
    };
    let seed = sgre_key();
    let movie_dir = data_dir.join("movie");

    let mut webm_files: Vec<PathBuf> = std::fs::read_dir(&movie_dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("webm"))
        .collect();
    webm_files.sort();
    assert_eq!(
        webm_files.len(),
        85,
        "expected 85 encrypted movie/*.webm files"
    );

    let ebml_magic = [0x1a, 0x45, 0xdf, 0xa3];
    for path in &webm_files {
        let filename = path.file_name().unwrap().to_str().unwrap();
        let file = File::open(path).unwrap();
        let mut reader = MkvDecryptReader::from_seed(file, &seed, filename);
        let mut header = [0u8; 32];
        reader.read_exact(&mut header).unwrap();
        assert_eq!(
            &header[..4],
            &ebml_magic,
            "movie `{filename}` decrypted header did not start with EBML magic: {:02x?}",
            &header[..8]
        );
    }

    // Verify random seeking past the 4096-byte key ring matches sequential decryption.
    let first_path = &webm_files[0];
    let first_name = first_path.file_name().unwrap().to_str().unwrap();
    let mut reader =
        MkvDecryptReader::from_seed(File::open(first_path).unwrap(), &seed, first_name);
    let mut seq = vec![0u8; 8192];
    reader.read_exact(&mut seq).unwrap();

    reader.seek(SeekFrom::Start(4090)).unwrap();
    let mut probe = [0u8; 128];
    reader.read_exact(&mut probe).unwrap();
    assert_eq!(&probe[..], &seq[4090..4090 + 128]);

    eprintln!(
        "movie/*.webm: all {}/{} headers verified (EBML 1A 45 DF A3) + seek check passed",
        webm_files.len(),
        webm_files.len()
    );
}
