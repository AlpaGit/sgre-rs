//! Integration tests against a local STEINS;GATE RE:BOOT (`SGRE_DIR`) installation.
//!
//! All tests skip cleanly when `SGRE_DIR` is not set. Nothing inside `SGRE_DIR` is ever modified
//! or executed.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use m2_archive::{ArchiveReader, PsbRef};
use m2_media::{
    AudioCodec, Error, FontResource, LoopMode, PsbImageSet, SoundArchive, SoundPsb, TileFormat,
    UnsupportedCodec, VectorFontFormat, WebmDemuxer, WebmPacket, WebmTrackKind, compute_rms,
    for_each_motion_atlas,
};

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
fn images_all_769_entries_and_bc7_l8_a8_rgba8_decode() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping image integration test");
        return;
    };
    let seed = sgre_key();
    let mut reader = open_archive(&data_dir, "image", &seed);
    let entries: Vec<_> = reader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(entries.len(), 769, "expected 769 entries in image_body.bin");

    let mut buf = Vec::new();
    let mut rgba = Vec::new();
    let mut format_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut empty_image_lists = 0usize;
    let mut non_empty_images = 0usize;
    let mut first_l8: Option<(String, m2_archive::EntryInfo)> = None;
    let mut first_a8: Option<(String, m2_archive::EntryInfo)> = None;
    let mut named_targets: BTreeMap<String, m2_archive::EntryInfo> = BTreeMap::new();

    for (name, info) in &entries {
        reader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap_or_else(|e| panic!("failed reading image `{name}`: {e}"));
        let set = PsbImageSet::parse_bytes(&buf)
            .unwrap_or_else(|e| panic!("failed parsing PSB image `{name}`: {e}"));

        if set.images().is_empty() {
            empty_image_lists += 1;
            continue;
        }
        non_empty_images += set.images().len();

        for img in set.images() {
            assert!(img.width > 0 && img.height > 0);
            assert!(!img.tiles().is_empty());
            for tile in img.tiles() {
                assert!(!tile.raw_bytes().is_empty());
                let key = match tile.format() {
                    TileFormat::Bc7 => "BC7",
                    TileFormat::L8 => {
                        if first_l8.is_none() {
                            first_l8 = Some((name.clone(), *info));
                        }
                        "L8"
                    }
                    TileFormat::A8 => {
                        if first_a8.is_none() {
                            first_a8 = Some((name.clone(), *info));
                        }
                        "A8"
                    }
                    TileFormat::Rgba8 => "RGBA8",
                };
                *format_counts.entry(key).or_insert(0) += 1;
            }
        }

        let base = name.rsplit('/').next().unwrap_or(name);
        if matches!(base, "attention" | "ev_d001a" | "bg01a" | "bg01a1") {
            named_targets.insert(name.clone(), *info);
        }
    }

    eprintln!(
        "image_body.bin: 769 entries parsed ({non_empty_images} images, {empty_image_lists} empty placeholders), tile formats={format_counts:?}"
    );
    assert_eq!(non_empty_images, 701);
    assert_eq!(empty_image_lists, 68);
    assert!(named_targets.contains_key("attention"));
    assert!(named_targets.contains_key("ev_d001a"));

    let mut decode_targets: Vec<(String, m2_archive::EntryInfo, &'static str)> = Vec::new();
    for key in ["attention", "ev_d001a"] {
        let info = named_targets[key];
        decode_targets.push((key.to_owned(), info, "BC7"));
    }
    if let Some((n, info)) = first_l8 {
        decode_targets.push((n, info, "L8"));
    }
    if let Some((n, info)) = first_a8 {
        decode_targets.push((n, info, "A8"));
    }

    for (name, info, label) in decode_targets {
        reader
            .read_entry_by_info_into(&name, info, &mut buf)
            .unwrap();
        let set = PsbImageSet::parse_bytes(&buf).unwrap();
        let img = set.first().unwrap();

        let t0 = Instant::now();
        img.decode_rgba8(&mut rgba).unwrap();
        let dt = t0.elapsed();

        assert_eq!(rgba.len(), (img.width as usize) * (img.height as usize) * 4);
        let non_zero_pixels = match label {
            "A8" => rgba.chunks_exact(4).filter(|px| px[3] != 0).count(),
            "L8" => rgba.chunks_exact(4).filter(|px| px[0] != 0).count(),
            _ => rgba
                .chunks_exact(4)
                .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0 || px[3] != 0)
                .count(),
        };
        assert!(
            non_zero_pixels > 0,
            "decoded image `{name}` ({label}) had no active pixels"
        );
        eprintln!(
            "decoded image `{name}` ({label}): {}x{} ({} tiles) -> {} RGBA8 bytes, non_zero_px={non_zero_pixels}, decode_time={dt:.2?}",
            img.width,
            img.height,
            img.tiles().len(),
            rgba.len()
        );
    }

    // Also verify motion atlas extraction on a sample of motion_body.bin entries.
    let mut mreader = open_archive(&data_dir, "motion", &seed);
    let mentries: Vec<_> = mreader
        .index()
        .iter()
        .take(5)
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    let mut motion_atlas_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (name, info) in &mentries {
        mreader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap();
        let psb = PsbRef::parse(&buf).unwrap();
        for_each_motion_atlas(psb, |_atlas_name, surface| {
            let k = match surface.format {
                TileFormat::Bc7 => "BC7",
                TileFormat::L8 => "L8",
                TileFormat::A8 => "A8",
                TileFormat::Rgba8 => "RGBA8",
            };
            *motion_atlas_counts.entry(k).or_insert(0) += 1;
            Ok(())
        })
        .unwrap();
    }
    assert!(!motion_atlas_counts.is_empty());
    eprintln!("motion_body.bin (5 sample rigs): atlases={motion_atlas_counts:?}");
}

#[test]
fn audio_all_proton_sound_200_proton_voice_and_streaming_decode() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping audio integration test");
        return;
    };
    let seed = sgre_key();
    let mut buf = Vec::new();

    // 1. Verify 100% of proton/sound (672 entries).
    let mut sreader = open_archive(&data_dir, "proton/sound", &seed);
    let sentries: Vec<_> = sreader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(sentries.len(), 672);

    let mut manifests = 0usize;
    let mut archives = 0usize;
    let mut total_voices = 0usize;
    let mut pcm_mono = 0usize;
    let mut pcm_stereo = 0usize;
    let mut adpcm_mono = 0usize;
    let mut adpcm_stereo = 0usize;
    let mut looped_tracks = 0usize;
    let mut first_pcm_entry: Option<(String, m2_archive::EntryInfo)> = None;
    let mut bgm_loop_entries: Vec<(String, m2_archive::EntryInfo)> = Vec::new();

    for (name, info) in &sentries {
        sreader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap();
        match SoundPsb::parse_bytes(&buf)
            .unwrap_or_else(|e| panic!("failed parsing proton/sound `{name}`: {e}"))
        {
            SoundPsb::Manifest(_) => manifests += 1,
            SoundPsb::Archive(arc) => {
                archives += 1;
                arc.for_each_voice(|_vname, voice| {
                    total_voices += 1;
                    assert!(voice.total_frames > 0);
                    match (voice.format.codec, voice.format.channels) {
                        (AudioCodec::Pcm16, 1) => {
                            pcm_mono += 1;
                            if first_pcm_entry.is_none() {
                                first_pcm_entry = Some((name.clone(), *info));
                            }
                        }
                        (AudioCodec::Pcm16, 2) => {
                            pcm_stereo += 1;
                            if first_pcm_entry.is_none() {
                                first_pcm_entry = Some((name.clone(), *info));
                            }
                        }
                        (AudioCodec::MsAdpcm { .. }, 1) => adpcm_mono += 1,
                        (AudioCodec::MsAdpcm { .. }, 2) => {
                            adpcm_stereo += 1;
                            if matches!(voice.loop_mode, LoopMode::Range(_))
                                && bgm_loop_entries.len() < 2
                            {
                                bgm_loop_entries.push((name.clone(), *info));
                            }
                        }
                        _ => unreachable!(),
                    }
                    if voice.loop_range.is_some() {
                        looped_tracks += 1;
                    }
                    Ok(())
                })
                .unwrap();
            }
        }
    }

    assert_eq!(manifests, 4);
    assert_eq!(archives, 668);
    assert_eq!(total_voices, 673);
    eprintln!(
        "proton/sound: 672/672 verified ({manifests} manifests, {archives} archives, {total_voices} voices: PCM16 mono={pcm_mono} stereo={pcm_stereo}, MS-ADPCM mono={adpcm_mono} stereo={adpcm_stereo}, looped={looped_tracks})"
    );

    // Decode stereo MS-ADPCM looped BGMs and verify RMS > 0, zero NaN/Inf, duration, and exact loop wrap.
    assert!(!bgm_loop_entries.is_empty());
    let mut pcm_buf = vec![0.0f32; 4096];
    for (name, info) in &bgm_loop_entries {
        sreader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap();
        let arc = SoundArchive::parse_bytes(&buf).unwrap();
        let voice = arc.first_voice().unwrap().unwrap();
        let lr = voice.loop_range.expect("BGM should have loop range");
        assert!(voice.duration_secs() > 10.0);

        let mut stream = voice.stream(true);
        // Decode first ~2 seconds in streaming chunks.
        let mut total_decoded = 0usize;
        let mut sum_sq = 0.0f64;
        let mut sample_count = 0usize;
        for _ in 0..48 {
            let frames = stream.read_f32(&mut pcm_buf);
            assert_eq!(frames, pcm_buf.len() / 2);
            for &s in &pcm_buf {
                assert!(s.is_finite(), "NaN/Inf in BGM `{name}`");
                sum_sq += f64::from(s) * f64::from(s);
                sample_count += 1;
            }
            total_decoded += frames;
        }
        let rms = (sum_sq / (sample_count as f64)).sqrt() as f32;
        assert!(rms > 0.001, "BGM `{name}` RMS too low: {rms}");

        // Verify exact loop wrap across `lr.end_frame -> lr.start_frame`.
        let pre = 256u64.min(lr.end_frame - lr.start_frame);
        let post = 256usize;
        stream.seek(lr.end_frame - pre);
        let mut wrap_buf = vec![0.0f32; (pre as usize + post) * 2];
        let got = stream.read_f32(&mut wrap_buf);
        assert_eq!(got, pre as usize + post);
        assert_eq!(stream.position_frames(), lr.start_frame + post as u64);

        // Compare the wrapped tail against seeking directly to `lr.start_frame`.
        let mut direct_buf = vec![0.0f32; post * 2];
        stream.seek(lr.start_frame);
        assert_eq!(stream.read_f32(&mut direct_buf), post);
        assert_eq!(&wrap_buf[(pre as usize) * 2..], &direct_buf[..]);

        eprintln!(
            "decoded BGM `{name}` (MS-ADPCM stereo {}Hz): dur={:.2}s, loop=[{}, {}), streamed {total_decoded} frames, rms={rms:.4}, wrap verified",
            voice.format.sample_rate,
            voice.duration_secs(),
            lr.start_frame,
            lr.end_frame
        );
    }

    // Decode a PCM 16-bit SE track.
    let (pcm_name, pcm_info) = first_pcm_entry.expect("expected at least one PCM16 track");
    sreader
        .read_entry_by_info_into(&pcm_name, pcm_info, &mut buf)
        .unwrap();
    let pcm_arc = SoundArchive::parse_bytes(&buf).unwrap();
    let pcm_voice = pcm_arc.first_voice().unwrap().unwrap();
    let mut pcm_stream = pcm_voice.stream(false);
    let mut pcm_all = Vec::new();
    let mut se_chunk = [0.0f32; 1024];
    let mut pcm_frames = 0u64;
    loop {
        let n = pcm_stream.read_f32(&mut se_chunk);
        if n == 0 {
            break;
        }
        let samples = &se_chunk[..n * usize::from(pcm_voice.format.channels)];
        assert!(samples.iter().all(|s| s.is_finite()));
        pcm_all.extend_from_slice(samples);
        pcm_frames += n as u64;
    }
    assert_eq!(pcm_frames, pcm_voice.total_frames);
    let pcm_rms = compute_rms(&pcm_all);
    assert!(
        pcm_rms > 0.0005,
        "PCM16 `{pcm_name}` RMS too low: {pcm_rms}"
    );
    eprintln!(
        "decoded SE `{pcm_name}` (PCM16 {}ch {}Hz): frames={pcm_frames}, dur={:.3}s, rms={pcm_rms:.4}",
        pcm_voice.format.channels,
        pcm_voice.format.sample_rate,
        pcm_voice.duration_secs()
    );

    // 2. Verify legacy `sound_body.bin` returns UnsupportedCodec::Xwma cleanly.
    let mut legacy_reader = open_archive(&data_dir, "sound", &seed);
    let legacy_sample: Vec<_> = legacy_reader
        .index()
        .iter()
        .take(20)
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    let mut xwma_errors = 0usize;
    for (name, info) in legacy_sample {
        legacy_reader
            .read_entry_by_info_into(&name, info, &mut buf)
            .unwrap();
        if let SoundPsb::Archive(arc) = SoundPsb::parse_bytes(&buf).unwrap()
            && let Err(Error::UnsupportedCodec(UnsupportedCodec::Xwma)) = arc.first_voice()
        {
            xwma_errors += 1;
        }
    }
    assert!(
        xwma_errors > 0,
        "expected legacy sound archive to trigger UnsupportedCodec::Xwma"
    );
    eprintln!(
        "legacy sound_body.bin: cleanly detected {xwma_errors} UnsupportedCodec::Xwma entries"
    );

    // 3. Verify 200 voices from proton/voice and stream-decode 5 mono voices with lip-sync RMS.
    let mut vreader = open_archive(&data_dir, "proton/voice", &seed);
    let ventries: Vec<_> = vreader
        .index()
        .iter()
        .take(200)
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(ventries.len(), 200);

    let mut voice_adpcm_mono = 0usize;
    let mut decoded_voices = 0usize;
    let mut voice_chunk = [0.0f32; 800]; // ~16.6ms window at 48 kHz (1/60s lip-sync frame)

    for (idx, (name, info)) in ventries.iter().enumerate() {
        vreader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap();
        let arc = SoundArchive::parse_bytes(&buf)
            .unwrap_or_else(|e| panic!("failed parsing proton/voice `{name}`: {e}"));
        let voice = arc.first_voice().unwrap().unwrap();
        assert_eq!(voice.format.channels, 1);
        assert!(matches!(voice.format.codec, AudioCodec::MsAdpcm { .. }));
        assert!(voice.total_frames > 0);
        voice_adpcm_mono += 1;

        if idx < 5 {
            let mut stream = voice.stream(false);
            let mut frames_total = 0u64;
            let mut max_window_rms = 0.0f32;
            loop {
                let (n, rms) = stream.read_f32_with_rms(&mut voice_chunk);
                if n == 0 {
                    break;
                }
                assert!(voice_chunk[..n].iter().all(|s| s.is_finite()));
                assert!(rms.is_finite());
                if rms > max_window_rms {
                    max_window_rms = rms;
                }
                frames_total += n as u64;
            }
            assert_eq!(frames_total, voice.total_frames);
            assert!(
                max_window_rms > 0.005,
                "voice `{name}` max lip-sync RMS too low: {max_window_rms}"
            );
            decoded_voices += 1;
            if idx == 0 {
                eprintln!(
                    "decoded voice `{name}` (MS-ADPCM mono {}Hz): frames={frames_total}, dur={:.2}s, peak_window_rms={max_window_rms:.4}",
                    voice.format.sample_rate,
                    voice.duration_secs()
                );
            }
        }
    }
    assert_eq!(voice_adpcm_mono, 200);
    assert_eq!(decoded_voices, 5);
    eprintln!(
        "proton/voice: 200/200 MS-ADPCM mono verified, {decoded_voices} fully decoded with lip-sync RMS"
    );
}

#[test]
fn fonts_10_vector_and_2_bitmap_a8_atlases() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping font integration test");
        return;
    };
    let seed = sgre_key();
    let mut reader = open_archive(&data_dir, "font", &seed);
    let entries: Vec<_> = reader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(entries.len(), 12);

    let mut buf = Vec::new();
    let mut rgba = Vec::new();
    let mut otf_count = 0usize;
    let mut ttf_count = 0usize;
    let mut bitmap_count = 0usize;

    for (name, info) in &entries {
        reader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap();
        match FontResource::parse(&buf)
            .unwrap_or_else(|e| panic!("failed parsing font `{name}`: {e}"))
        {
            FontResource::Vector(vf) => {
                assert!(vf.bytes.len() > 100_000);
                match vf.format {
                    VectorFontFormat::OpenType => otf_count += 1,
                    VectorFontFormat::TrueType => ttf_count += 1,
                }
            }
            FontResource::Bitmap(bf) => {
                bitmap_count += 1;
                assert_eq!(bf.glyph_count(), 4059, "bitmap font `{name}` glyph count");
                assert_eq!(bf.atlases().len(), 1);
                let atlas = &bf.atlases()[0];
                assert_eq!(atlas.format, TileFormat::A8);
                let non_zero_alpha = atlas.raw_bytes().iter().filter(|&&b| b != 0).count();
                assert!(
                    non_zero_alpha > 10_000,
                    "bitmap font `{name}` A8 atlas looks empty"
                );

                // Spot-check ASCII and Japanese glyphs + normalized UV coordinates.
                for ch in [' ', '!', 'A', '0', 'あ'] {
                    let g = bf
                        .glyph(ch)
                        .unwrap()
                        .unwrap_or_else(|| panic!("bitmap font `{name}` missing glyph '{ch}'"));
                    let uv = g.uv_rect(atlas.width, atlas.height);
                    assert!(
                        uv[0] >= 0.0 && uv[1] >= 0.0 && uv[2] <= 1.0 && uv[3] <= 1.0,
                        "glyph '{ch}' UV out of bounds: {uv:?}"
                    );
                }

                atlas.decode_rgba8_into(&mut rgba).unwrap();
                assert_eq!(
                    rgba.len(),
                    (atlas.width as usize) * (atlas.height as usize) * 4
                );
                eprintln!(
                    "bitmap font `{name}`: {} glyphs, atlas {}x{} {:?}, non_zero_alpha={non_zero_alpha}",
                    bf.glyph_count(),
                    atlas.width,
                    atlas.height,
                    atlas.format
                );
            }
        }
    }

    assert_eq!(otf_count, 6);
    assert_eq!(ttf_count, 4);
    assert_eq!(bitmap_count, 2);
    eprintln!(
        "font_body.bin: all 12 fonts verified (OTF={otf_count}, TTF={ttf_count}, Bitmap={bitmap_count})"
    );
}

#[test]
fn video_webm_demux_vp9_and_opus_via_mkv_decrypt_reader() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping video integration test");
        return;
    };
    let seed = sgre_key();
    let movie_dir = data_dir.join("movie");

    let cases = [
        ("op.webm", true),
        ("sg_titlebg.webm", true),
        ("timeleap_10_01a.webm", false),
    ];

    let mut packet = WebmPacket::default();
    for (filename, expect_audio) in cases {
        let path = movie_dir.join(filename);
        let file =
            File::open(&path).unwrap_or_else(|e| panic!("failed to open movie `{filename}`: {e}"));
        let mut demuxer = WebmDemuxer::open_encrypted(file, &seed, filename)
            .unwrap_or_else(|e| panic!("failed to demux `{filename}`: {e}"));

        let (vw, vh, fps) = {
            let vtrack = demuxer
                .video_track()
                .unwrap_or_else(|| panic!("`{filename}` missing video track"));
            assert_eq!(vtrack.codec_id, "V_VP9");
            assert_eq!((vtrack.width, vtrack.height), (1920, 1080));
            let fps = vtrack
                .fps
                .expect("VP9 track should have default_duration/fps");
            assert!(
                fps > 20.0 && fps < 65.0,
                "unexpected fps {fps} in `{filename}`"
            );
            (vtrack.width, vtrack.height, fps)
        };

        if expect_audio {
            let atrack = demuxer
                .audio_track()
                .unwrap_or_else(|| panic!("`{filename}` expected Opus audio track"));
            assert_eq!(atrack.codec_id, "A_OPUS");
            assert_eq!(atrack.channels, 2);
            assert!((atrack.sample_rate - 48_000.0).abs() < 1.0);
            assert!(
                atrack.codec_private.starts_with(b"OpusHead"),
                "`{filename}` Opus CodecPrivate should start with OpusHead"
            );
        } else {
            assert!(
                demuxer.audio_track().is_none(),
                "`{filename}` should be silent"
            );
        }

        let mut video_packets = 0usize;
        let mut audio_packets = 0usize;
        let mut keyframes = 0usize;
        let mut video_bytes = 0usize;
        let mut audio_bytes = 0usize;
        while demuxer.next_packet_into(&mut packet).unwrap() {
            assert!(!packet.data.is_empty());
            match packet.kind {
                WebmTrackKind::Video => {
                    video_packets += 1;
                    video_bytes += packet.data.len();
                    if packet.is_keyframe {
                        keyframes += 1;
                    }
                }
                WebmTrackKind::Audio => {
                    audio_packets += 1;
                    audio_bytes += packet.data.len();
                }
                WebmTrackKind::Other => {}
            }
        }
        assert!(video_packets >= 100);
        assert!(keyframes >= 1);
        if expect_audio {
            assert!(audio_packets >= 100);
        } else {
            assert_eq!(audio_packets, 0);
        }

        // Verify seek back to 2 seconds yields a valid packet.
        demuxer.seek_ns(2_000_000_000).unwrap();
        assert!(demuxer.next_packet_into(&mut packet).unwrap());
        assert!(!packet.data.is_empty());

        eprintln!(
            "movie `{filename}`: dur={:.2?}s, VP9 {vw}x{vh} @{fps:.2}fps ({video_packets} pkts, {keyframes} keyframes, {video_bytes} B), Opus ({audio_packets} pkts, {audio_bytes} B)",
            demuxer.duration_secs()
        );
    }
}
