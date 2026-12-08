//! Integration tests against a local STEINS;GATE RE:BOOT (`SGRE_DIR`) installation.
//!
//! All tests skip cleanly when `SGRE_DIR` is unset or empty. Nothing inside `SGRE_DIR` is ever
//! modified or executed.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use m2_archive::ArchiveReader;
use m2_audio::{
    AudioEngine, AudioMixer, LoadedSoundArchive, LoopBehavior, MixerConfig, OwnedAudioStream,
    PlayOptions,
};
use m2_media::{SoundArchive, compute_rms};

fn sgre_root_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("SGRE_DIR")?;
    if dir.is_empty() {
        return None;
    }
    let root = PathBuf::from(dir);
    if root.join("wind3d11data").is_dir() {
        Some(root)
    } else {
        None
    }
}

/// Reads `SGRE_KEY` from the environment if set, otherwise extracts the archive seed read-only
/// from `SGRE_DIR/sgre_steam.exe` (verified at `0x140048590`: immediately follows `"-outputlog\0"`).
/// Zero game keys are hardcoded in the repository.
fn resolve_sgre_seed(sgre_root: &Path) -> String {
    if let Ok(k) = std::env::var("SGRE_KEY")
        && !k.is_empty()
    {
        return k;
    }
    let exe = sgre_root.join("sgre_steam.exe");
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

fn load_named_sound_archive(
    reader: &mut ArchiveReader<File>,
    target_stem: &str,
) -> (String, Arc<[u8]>, Arc<LoadedSoundArchive>) {
    let entries: Vec<_> = reader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();

    let (entry_name, info) = entries
        .into_iter()
        .find(|(name, _)| {
            let base = name.rsplit('/').next().unwrap_or(name);
            let stem = base.split('.').next().unwrap_or(base);
            name == target_stem || base == target_stem || stem == target_stem
        })
        .unwrap_or_else(|| panic!("archive entry `{target_stem}` not found"));

    let mut raw = Vec::new();
    reader
        .read_entry_by_info_into(&entry_name, info, &mut raw)
        .unwrap_or_else(|e| panic!("failed reading `{entry_name}`: {e}"));
    let shared: Arc<[u8]> = Arc::from(raw);
    let loaded = LoadedSoundArchive::from_psb_bytes(target_stem, Arc::clone(&shared))
        .unwrap_or_else(|e| panic!("failed parsing `{target_stem}` (`{entry_name}`): {e}"));
    (entry_name, shared, loaded)
}

#[test]
fn sgre_proton_sound_and_voice_realtime_mix_and_benchmark() {
    let Some(sgre_root) = sgre_root_dir() else {
        eprintln!("SGRE_DIR not set; skipping SGRE audio mixer integration test");
        return;
    };
    let seed = resolve_sgre_seed(&sgre_root);
    let data_dir = sgre_root.join("wind3d11data");
    let mut sound_reader = open_archive(&data_dir, "proton/sound", &seed);
    let mut voice_reader = open_archive(&data_dir, "proton/voice", &seed);

    // 1. Load real SGRE sound & voice PSB v3 archives.
    let (_, bgm03_raw, bgm03) = load_named_sound_archive(&mut sound_reader, "bgm03");
    let (_, _, bgm04) = load_named_sound_archive(&mut sound_reader, "bgm04");
    let (_, _, se01_00l) = load_named_sound_archive(&mut sound_reader, "se01_00l");
    let (_, _, sgse004l) = load_named_sound_archive(&mut sound_reader, "sgse004l");
    let (_, krs_raw, krs_voice) = load_named_sound_archive(&mut voice_reader, "resg00_01_krs0000");

    let bgm03_track = bgm03.first_track().expect("bgm03 must have a track");
    let sgse004l_track = sgse004l.first_track().expect("sgse004l must have a track");
    let krs_track = krs_voice.first_track().expect("voice must have a track");

    eprintln!(
        "loaded bgm03 ({}ch {}Hz, loop={:?}), bgm04 ({}Hz), se01_00l ({}Hz), sgse004l ({}ch {}Hz, loop={:?}), resg00_01_krs0000 ({}ch {}Hz, {:.2}s)",
        bgm03_track.format().channels,
        bgm03_track.format().sample_rate,
        bgm03_track.loop_range(),
        bgm04.first_track().unwrap().format().sample_rate,
        se01_00l.first_track().unwrap().format().sample_rate,
        sgse004l_track.format().channels,
        sgse004l_track.format().sample_rate,
        sgse004l_track.loop_range(),
        krs_track.format().channels,
        krs_track.format().sample_rate,
        krs_track.duration_secs(),
    );

    // 2. Verify OwnedAudioStream produces bit-identical output to m2_media::AudioStream on real assets.
    for (label, raw, loaded) in [
        ("bgm03", &bgm03_raw, &bgm03),
        ("resg00_01_krs0000", &krs_raw, &krs_voice),
    ] {
        let parsed = SoundArchive::parse_bytes(raw).unwrap();
        let ref_voice = parsed.first_voice().unwrap().unwrap();
        let mut ref_stream = ref_voice.stream(true);

        let tr = loaded.first_track().unwrap();
        let mut own_stream = OwnedAudioStream::new(
            Arc::clone(raw),
            tr.data_range(),
            *tr.format(),
            tr.loop_range(),
            true,
        );
        let mut block_buf = vec![0i16; own_stream.required_block_buf_len()];
        let mut ref_pcm = vec![0.0f32; 2048 * 2];
        let mut own_pcm = vec![0.0f32; 2048 * 2];
        let ref_got = ref_stream.read_stereo_f32(&mut ref_pcm);
        let own_got = own_stream.read_stereo_f32(&mut own_pcm, &mut block_buf);
        assert_eq!(ref_got, own_got, "frame count mismatch on {label}");
        assert_eq!(
            &ref_pcm[..ref_got * 2],
            &own_pcm[..own_got * 2],
            "bit-exact mismatch vs m2_media::AudioStream on {label}"
        );
    }

    // 3. Mix simultaneously at 48 kHz stereo: bgm03 (looped, 47999 Hz) + sgse004l (looped) + voice (mono).
    const GROUP_BGM: i32 = 0;
    const GROUP_SE: i32 = 1;
    const GROUP_VOICE: i32 = 2;

    let mut mixer = AudioMixer::new(MixerConfig {
        sample_rate: 48_000,
        ..MixerConfig::default()
    })
    .unwrap();
    mixer.load_archive(Arc::clone(&bgm03));
    mixer.load_archive(Arc::clone(&bgm04));
    mixer.load_archive(Arc::clone(&se01_00l));
    mixer.load_archive(Arc::clone(&sgse004l));
    mixer.load_archive(Arc::clone(&krs_voice));

    let h_bgm = mixer
        .play_voice(
            "bgm03",
            "",
            PlayOptions {
                group: GROUP_BGM,
                volume: 0.7,
                loop_behavior: LoopBehavior::FromMetadata,
                ..PlayOptions::default()
            },
        )
        .unwrap();
    let h_se = mixer
        .play_voice(
            "sgse004l",
            "",
            PlayOptions {
                group: GROUP_SE,
                volume: 0.5,
                loop_behavior: LoopBehavior::Loop,
                ..PlayOptions::default()
            },
        )
        .unwrap();
    let h_voice = mixer
        .play_voice(
            "resg00_01_krs0000",
            "",
            PlayOptions {
                group: GROUP_VOICE,
                volume: 1.0,
                loop_behavior: LoopBehavior::OneShot,
                ..PlayOptions::default()
            },
        )
        .unwrap();

    // Render 4 seconds in 512-frame blocks (375 blocks = 192,000 stereo frames).
    const BLOCK_FRAMES: usize = 512;
    const NUM_BLOCKS: usize = 375;
    let mut block = [0.0f32; BLOCK_FRAMES * 2];

    let mut peak_voice_rms = 0.0f32;
    let mut peak_bgm_rms = 0.0f32;
    let mut peak_se_rms = 0.0f32;
    let mut total_sq = 0.0f64;
    let mut total_samples = 0usize;
    let mut block_times_ns = Vec::with_capacity(NUM_BLOCKS);

    for _ in 0..NUM_BLOCKS {
        let t0 = Instant::now();
        mixer.render_interleaved_f32(&mut block);
        block_times_ns.push(t0.elapsed().as_nanos());

        for &s in &block {
            assert!(s.is_finite(), "NaN/Inf encountered in mixed output");
            assert!(
                (-1.0..=1.0).contains(&s),
                "output sample outside [-1.0, 1.0]: {s}"
            );
            total_sq += f64::from(s) * f64::from(s);
            total_samples += 1;
        }
        peak_bgm_rms = peak_bgm_rms.max(mixer.group_rms(GROUP_BGM));
        peak_se_rms = peak_se_rms.max(mixer.group_rms(GROUP_SE));
        peak_voice_rms = peak_voice_rms.max(mixer.voice_rms(h_voice));
    }

    let overall_rms = (total_sq / (total_samples as f64)).sqrt() as f32;
    assert!(overall_rms > 0.01, "overall mix RMS too low: {overall_rms}");
    assert!(peak_bgm_rms > 0.01, "BGM group RMS too low: {peak_bgm_rms}");
    assert!(peak_se_rms > 0.001, "SE group RMS too low: {peak_se_rms}");
    assert!(
        peak_voice_rms > 0.01,
        "voice lip-sync peak RMS too low: {peak_voice_rms}"
    );
    assert!(
        mixer.is_voice_playing(h_bgm),
        "looped bgm03 must still be playing"
    );
    assert!(
        mixer.is_voice_playing(h_se),
        "looped sgse004l must still be playing"
    );

    block_times_ns.sort_unstable();
    let avg_us =
        (block_times_ns.iter().sum::<u128>() as f64) / (block_times_ns.len() as f64) / 1_000.0;
    let p50_us = (block_times_ns[block_times_ns.len() / 2] as f64) / 1_000.0;
    let p95_us = (block_times_ns[(block_times_ns.len() * 95) / 100] as f64) / 1_000.0;
    let min_us = (block_times_ns[0] as f64) / 1_000.0;

    eprintln!(
        "3-voice SGRE mix (4s @ 48kHz, 512f blocks): overall_rms={overall_rms:.4}, peak_bgm={peak_bgm_rms:.4}, peak_se={peak_se_rms:.4}, peak_voice={peak_voice_rms:.4}, cpu/512f: min={min_us:.2}us p50={p50_us:.2}us avg={avg_us:.2}us p95={p95_us:.2}us"
    );

    #[cfg(not(debug_assertions))]
    assert!(
        avg_us < 100.0,
        "release render budget exceeded: avg {avg_us:.2}us >= 100us per 512-frame block"
    );

    // 4. Verify exact loop wrap continuity on bgm03 (47999 Hz -> 48000 Hz) with no level drop.
    let lr = bgm03_track
        .loop_range()
        .expect("bgm03 must have loop range");
    let pre_frames = 4096u64.min(lr.end_frame - lr.start_frame);
    mixer.stop_all();
    let h_wrap = mixer
        .play_voice(
            "bgm03",
            "",
            PlayOptions {
                group: GROUP_BGM,
                volume: 1.0,
                loop_behavior: LoopBehavior::FromMetadata,
                start_frame: lr.end_frame - pre_frames,
                ..PlayOptions::default()
            },
        )
        .unwrap();

    let mut wrap_out = vec![0.0f32; 8192 * 2];
    mixer.render_interleaved_f32(&mut wrap_out);
    assert!(mixer.is_voice_playing(h_wrap));
    let pre_rms = compute_rms(&wrap_out[..4096 * 2]);
    let post_rms = compute_rms(&wrap_out[4096 * 2..]);
    assert!(
        pre_rms > 0.01 && post_rms > 0.01,
        "loop wrap dropped level: pre_rms={pre_rms}, post_rms={post_rms}"
    );
    let pos_after = mixer.voice_position_frames(h_wrap).unwrap();
    assert!(
        pos_after >= lr.start_frame && pos_after < lr.end_frame,
        "cursor did not wrap into loop body [{}, {}): pos={pos_after}",
        lr.start_frame,
        lr.end_frame
    );
    eprintln!(
        "bgm03 loop wrap verified [{}, {}): pre_rms={pre_rms:.4}, post_rms={post_rms:.4}, pos_after={pos_after}",
        lr.start_frame, lr.end_frame
    );

    // 5. Verify AudioEngine (controller + renderer) with bgm04 + se01_00l + fade_out_and_stop.
    let (mut ctrl, mut rend) = AudioEngine::create(MixerConfig::default()).unwrap();
    ctrl.load_archive(bgm04);
    ctrl.load_archive(se01_00l);
    let hb = ctrl
        .play_voice("bgm04", "", PlayOptions::default())
        .unwrap();
    let hs = ctrl
        .play_voice("se01_00l", "", PlayOptions::default().with_group(GROUP_SE))
        .unwrap();

    rend.render_interleaved_f32(&mut block);
    assert!(ctrl.is_voice_playing(hb));
    assert!(ctrl.is_voice_playing(hs));
    assert!(ctrl.master_rms() > 0.005);

    ctrl.fade_out_and_stop(hb, 15.0).unwrap();
    for _ in 0..3 {
        rend.render_interleaved_f32(&mut block);
    }
    ctrl.poll();
    assert!(
        !ctrl.is_voice_playing(hb),
        "bgm04 should have stopped after 15ms fade_out_and_stop"
    );
}
