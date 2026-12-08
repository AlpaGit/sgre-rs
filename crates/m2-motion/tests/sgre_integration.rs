//! Integration tests against a local STEINS;GATE RE:BOOT (`SGRE_DIR`) installation.
//!
//! All tests skip cleanly when `SGRE_DIR` is not set. Nothing inside `SGRE_DIR` is ever modified
//! or executed.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use m2_archive::{ArchiveReader, PsbRef};
use m2_media::for_each_motion_atlas;
use m2_motion::{
    BlendMode, DrawList, DrawPrimitive, MotionData, MotionKind, MotionPlayer, PlayFlags,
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

fn open_motion_archive(data_dir: &Path, seed: &str) -> ArchiveReader<File> {
    let info = data_dir.join("motion_info.psb.m");
    let body = data_dir.join("motion_body.bin");
    ArchiveReader::open_file(&info, &body, seed)
        .unwrap_or_else(|e| panic!("failed to open motion archive: {e}"))
}

fn assert_valid_draw_list(label: &str, dl: &DrawList, atlas_count: usize) {
    assert_eq!(
        dl.indices().len() % 3,
        0,
        "`{label}` index count must be a multiple of 3"
    );
    let vlen = dl.vertices().len() as u32;
    for (ci, cmd) in dl.commands().iter().enumerate() {
        if cmd.primitive == DrawPrimitive::StateOnly {
            continue;
        }
        assert!(
            cmd.atlas_index < atlas_count,
            "`{label}` cmd[{ci}] atlas_index {} out of bounds ({atlas_count})",
            cmd.atlas_index
        );
        assert!(
            cmd.vertex_start + cmd.vertex_count <= vlen,
            "`{label}` cmd[{ci}] vertex range out of bounds"
        );
        assert!(
            (cmd.index_start + cmd.index_count) as usize <= dl.indices().len(),
            "`{label}` cmd[{ci}] index range out of bounds"
        );
        for &c in &cmd.color_add {
            assert!(c.is_finite(), "`{label}` cmd[{ci}] non-finite color_add");
        }
    }
    for (ii, &idx) in dl.indices().iter().enumerate() {
        assert!(
            idx < vlen,
            "`{label}` index[{ii}]={idx} out of bounds ({vlen})"
        );
    }
    for (vi, v) in dl.vertices().iter().enumerate() {
        assert!(
            v.pos[0].is_finite() && v.pos[1].is_finite(),
            "`{label}` vertex[{vi}] non-finite pos: {:?}",
            v.pos
        );
        assert!(
            v.uv[0].is_finite()
                && v.uv[1].is_finite()
                && (0.0..=1.0).contains(&v.uv[0])
                && (0.0..=1.0).contains(&v.uv[1]),
            "`{label}` vertex[{vi}] UV out of [0, 1]: {:?}",
            v.uv
        );
        for ch in v.color {
            assert!(
                ch.is_finite(),
                "`{label}` vertex[{vi}] non-finite color: {:?}",
                v.color
            );
        }
    }
}

#[test]
fn parse_all_137_motion_entries_and_inventory() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping 137-entry motion parse test");
        return;
    };
    let seed = sgre_key();
    let mut reader = open_motion_archive(&data_dir, &seed);
    let entries: Vec<_> = reader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        entries.len(),
        137,
        "expected 137 entries in motion_body.bin"
    );

    let mut standard_count = 0usize;
    let mut emote_count = 0usize;
    let mut layer_type_counts: BTreeMap<i32, usize> = BTreeMap::new();
    let mut raw_bm_counts: BTreeMap<u16, usize> = BTreeMap::new();
    let mut decoded_bm_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut kf_kind_counts: BTreeMap<i32, usize> = BTreeMap::new();
    let mut total_atlases = 0usize;
    let mut total_icons = 0usize;
    let mut total_mesh_icons = 0usize;
    let mut total_mesh_verts = 0usize;
    let mut total_mesh_tris = 0usize;
    let mut total_easing_curves = 0usize;
    let mut total_bezier_patches = 0usize;
    let mut total_parse_ns = 0u128;

    let mut buf = Vec::new();
    for (name, info) in &entries {
        reader
            .read_entry_by_info_into(name, *info, &mut buf)
            .unwrap_or_else(|e| panic!("failed reading motion `{name}`: {e}"));

        let psb =
            PsbRef::parse(&buf).unwrap_or_else(|e| panic!("failed parsing PSB `{name}`: {e}"));

        let t0 = Instant::now();
        let data = MotionData::parse(psb)
            .unwrap_or_else(|e| panic!("failed parsing MotionData `{name}`: {e}"));
        total_parse_ns += t0.elapsed().as_nanos();

        // Verify AtlasRef indices stay 1:1 with `m2_media::for_each_motion_atlas`.
        let mut media_count = 0usize;
        for_each_motion_atlas(psb, |atlas_name, surface| {
            let aref = &data.atlases[media_count];
            assert_eq!(aref.name, atlas_name);
            assert_eq!(aref.media_index, media_count);
            assert_eq!(aref.width, surface.width);
            assert_eq!(aref.height, surface.height);
            assert_eq!(aref.format, surface.format);
            media_count += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(data.atlases.len(), media_count);

        match data.kind {
            MotionKind::Standard => {
                standard_count += 1;
                assert!(data.emote.is_none());
            }
            MotionKind::Emote => {
                emote_count += 1;
                let em = data.emote.as_ref().expect("emote metadata missing");
                assert!(!em.base_chara.is_empty());
                assert!(!em.base_motion.is_empty());
                assert!(!em.variables.is_empty());
            }
        }

        total_atlases += data.atlases.len();
        total_icons += data.icons.len();
        total_mesh_icons += data.icons.iter().filter(|i| i.mesh.is_some()).count();
        total_mesh_verts += data.mesh_vertices.len();
        total_mesh_tris += data.mesh_indices.len() / 3;
        total_easing_curves += data.easing_curves.len();
        total_bezier_patches += data.bezier_patches.len();

        for layer in &data.layers {
            *layer_type_counts.entry(layer.layer_type.raw()).or_default() += 1;
        }
        for kf in &data.keyframes {
            *kf_kind_counts.entry(kf.kind.raw()).or_default() += 1;
            if (kf.mask & (1 << 17)) != 0 {
                *raw_bm_counts.entry(kf.raw_bm).or_default() += 1;
                let key = match kf.blend {
                    BlendMode::Unknown(raw) => format!("Unknown({raw})"),
                    other => format!("{other:?}"),
                };
                *decoded_bm_counts.entry(key).or_default() += 1;
            }
        }
    }

    assert_eq!(standard_count, 97, "expected 97 standard motions");
    assert_eq!(emote_count, 40, "expected 40 E-mote 3.03 rigs");
    assert!(
        !decoded_bm_counts.keys().any(|k| k.starts_with("Unknown")),
        "unexpected unrecognised blend mode: {decoded_bm_counts:?}"
    );

    let total_parse_ms = total_parse_ns as f64 / 1_000_000.0;
    eprintln!(
        "motion_body.bin: 137/137 parsed in {total_parse_ms:.1} ms ({standard_count} Standard, {emote_count} E-mote 3.03)"
    );
    eprintln!(
        "  atlases={total_atlases}, icons={total_icons} ({total_mesh_icons} with extra_chunk mesh: {total_mesh_verts} verts, {total_mesh_tris} tris)"
    );
    eprintln!("  easing_curves={total_easing_curves}, bezier_patches={total_bezier_patches}");
    eprintln!("  layer_types={layer_type_counts:?}");
    eprintln!("  keyframe_types={kf_kind_counts:?}");
    eprintln!("  raw_bm={raw_bm_counts:?}");
    eprintln!("  decoded_bm={decoded_bm_counts:?}");
}

#[test]
fn evaluate_ui_motions_and_emote_rigs_with_benchmarks() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("SGRE_DIR not set; skipping UI & E-mote evaluation test");
        return;
    };
    let seed = sgre_key();
    let mut reader = open_motion_archive(&data_dir, &seed);
    let mut buf = Vec::new();
    let mut draw_list = DrawList::with_capacity(4096, 12288, 256);

    // 1. Evaluate key UI & BG/CG motions frame-by-frame.
    let ui_cases: &[(&str, &str, &str)] = &[
        ("select", "SELECT1", "show"),
        ("main", "MSGWIN", "show"),
        ("dialog", "YESNO", "show"),
        ("cellphone", "phone", "normal"),
        ("backlog", "BACKLOG", "show"),
        ("ev_z008", "bg", "normal"),
    ];

    for &(file_name, chara, motion) in ui_cases {
        reader
            .read_entry_into(file_name, &mut buf)
            .unwrap_or_else(|e| panic!("failed reading `{file_name}`: {e}"));
        let t_parse = Instant::now();
        let data = MotionData::parse_bytes(&buf)
            .unwrap_or_else(|e| panic!("failed parsing `{file_name}`: {e}"));
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

        // Fall back to first chara/motion that has layers if named target differs (e.g. ev_z008).
        let (target_chara, target_motion) = if let Some(ci) = data.find_chara(chara)
            && data.find_motion(ci, motion).is_some()
        {
            (chara.to_owned(), motion.to_owned())
        } else {
            let c = data
                .charas
                .iter()
                .find(|c| !c.motions.is_empty())
                .expect("motion file has no charas");
            let m = &data.motions[c.motions.start as usize];
            (c.name.clone(), m.name.clone())
        };

        let mut player = MotionPlayer::new(&data);
        player
            .play_chara(&target_chara, &target_motion, PlayFlags::LOOP)
            .unwrap();

        let mut max_cmds = 0usize;
        let mut max_tris = 0usize;
        // Warm up across at least one full clip cycle (min 30 frames) so peak vertex capacity is
        // established before verifying zero reallocations in steady state.
        let sample_frames = player
            .current_motion()
            .map_or(30, |m| (m.last_time.ceil() as usize).saturating_add(1))
            .clamp(30, 180);
        for _ in 0..sample_frames {
            player.evaluate(&mut draw_list);
            assert_valid_draw_list(file_name, &draw_list, data.atlases.len());
            max_cmds = max_cmds.max(draw_list.commands().len());
            max_tris = max_tris.max(draw_list.triangle_count());
            player.advance(1.0);
        }
        assert!(
            max_cmds > 0 && max_tris > 0,
            "UI motion `{file_name}` ({target_chara}/{target_motion}) emitted zero geometry"
        );

        // Benchmark steady-state evaluation (200 frames, verifying zero DrawList reallocations).
        let caps_before = draw_list.capacities();
        let iters = 200u32;
        let t_eval = Instant::now();
        for _ in 0..iters {
            player.advance(1.0);
            player.evaluate(&mut draw_list);
        }
        let us_per_frame = t_eval.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(iters);
        assert_eq!(
            draw_list.capacities(),
            caps_before,
            "`{file_name}` reallocated DrawList in steady state"
        );

        eprintln!(
            "UI `{file_name}` ({target_chara}/{target_motion}): parse={parse_ms:.2} ms, eval={us_per_frame:.1} us/frame, max_cmds={max_cmds}, max_tris={max_tris}"
        );
    }

    // 2. Evaluate 3 full E-mote 3.03 rigs (Kurisu, Mayuri, Suzuha) across poses & expressions.
    let emote_cases = ["牧瀬紅莉栖ab", "椎名まゆりac", "阿万音鈴羽a"];
    for rig_name in emote_cases {
        reader
            .read_entry_into(rig_name, &mut buf)
            .unwrap_or_else(|e| panic!("failed reading E-mote rig `{rig_name}`: {e}"));
        let t_parse = Instant::now();
        let data = MotionData::parse_bytes(&buf)
            .unwrap_or_else(|e| panic!("failed parsing E-mote rig `{rig_name}`: {e}"));
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(data.kind, MotionKind::Emote);

        let mut player = MotionPlayer::new(&data);
        assert!(player.is_emote());

        // Neutral pose evaluation.
        player.evaluate(&mut draw_list);
        assert_valid_draw_list(rig_name, &draw_list, data.atlases.len());
        let neutral_cmds = draw_list.commands().len();
        let neutral_verts = draw_list.vertices().len();
        let neutral_tris = draw_list.triangle_count();
        assert!(
            neutral_cmds > 10 && neutral_tris > 100,
            "E-mote rig `{rig_name}` produced too little geometry: cmds={neutral_cmds}, tris={neutral_tris}"
        );
        let neutral_positions: Vec<[f32; 2]> = draw_list.vertices().iter().map(|v| v.pos).collect();

        // 2a. Continuous pose deformation (without switching selectors): verify vertices deform
        // smoothly while keeping the same active part mesh set.
        let em = data.emote.as_ref().unwrap();
        let selector_inputs: std::collections::HashSet<&str> =
            em.selectors.iter().map(|s| s.input_var.as_str()).collect();
        let mut continuous_vars = 0usize;
        for vdef in &em.variables {
            if selector_inputs.contains(vdef.label.as_str()) {
                continue;
            }
            if vdef.label.contains("LR")
                || vdef.label.contains("UD")
                || vdef.label.contains("slant")
                || vdef.label.starts_with("head_")
                || vdef.label.starts_with("body_")
            {
                let target_val = vdef
                    .presets
                    .iter()
                    .find(|p| p.value.abs() > 0.01)
                    .map_or(20.0, |p| p.value);
                player.set_variable(&vdef.label, target_val);
                continuous_vars += 1;
            }
        }
        player.evaluate(&mut draw_list);
        assert_valid_draw_list(rig_name, &draw_list, data.atlases.len());
        assert!(draw_list.triangle_count() > 100);

        let max_disp = draw_list
            .vertices()
            .iter()
            .zip(&neutral_positions)
            .map(|(v, &p0)| (v.pos[0] - p0[0]).abs().max((v.pos[1] - p0[1]).abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max_disp > 0.5,
            "E-mote rig `{rig_name}` continuous pose vars (applied={continuous_vars}) did not deform mesh: max_disp={max_disp}"
        );

        // 2b. Selector-driven part switching (e.g. eye/mouth/pose variants) also yields valid geometry.
        if let Some(sel) = em.selectors.iter().find(|s| s.max_value > s.min_value) {
            player.set_variable(&sel.input_var, sel.max_value as f32);
            player.evaluate(&mut draw_list);
            assert_valid_draw_list(rig_name, &draw_list, data.atlases.len());
            assert!(draw_list.triangle_count() > 100);
        }

        // Warm up DrawList capacity and benchmark steady-state E-mote evaluation (100 frames).
        player.clear_variables();
        player.evaluate(&mut draw_list);
        let caps_before = draw_list.capacities();
        let iters = 100u32;
        let bench_var = em
            .variables
            .iter()
            .find(|v| {
                !selector_inputs.contains(v.label.as_str())
                    && (v.label.contains("LR")
                        || v.label.contains("slant")
                        || v.label.starts_with("head_"))
            })
            .map_or("head_LR", |v| v.label.as_str());
        let t_eval = Instant::now();
        for f in 0..iters {
            let angle = ((f as f32) * 0.1).sin() * 30.0;
            player.set_variable(bench_var, angle);
            player.advance(1.0);
            player.evaluate(&mut draw_list);
        }
        let us_per_frame = t_eval.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(iters);
        assert_eq!(
            draw_list.capacities(),
            caps_before,
            "E-mote rig `{rig_name}` reallocated DrawList in steady state"
        );

        eprintln!(
            "E-mote `{rig_name}`: parse={parse_ms:.2} ms, eval={us_per_frame:.1} us/frame, cmds={neutral_cmds}, verts={neutral_verts}, tris={neutral_tris}, max_pose_disp={max_disp:.1}px, vars={}, selectors={}, timelines={}, velvety={:?}",
            em.variables.len(),
            em.selectors.len(),
            em.timelines.len(),
            em.velvety
        );
    }
}

#[test]
fn emote_phase2_live_dynamics_300_frames_all_40_rigs() {
    let Some(data_dir) = sgre_data_dir() else {
        eprintln!("Skipping SGRE Phase-2 integration test: SGRE_DIR is not set.");
        return;
    };
    let seed = sgre_key();
    let mut reader = open_motion_archive(&data_dir, &seed);
    let entries: Vec<_> = reader
        .index()
        .iter()
        .collect::<m2_archive::Result<Vec<_>>>()
        .expect("iterate motion index");

    let mut raw_buf = Vec::new();
    let mut emote_rigs_tested = 0usize;
    let mut total_frames_evaluated = 0usize;
    let mut total_timelines = 0usize;
    let mut total_transitions = 0usize;
    let mut total_clamps = 0usize;
    let mut total_strings = 0usize;
    let mut total_jellies = 0usize;
    let mut total_blooms = 0usize;
    let mut total_catenaries = 0usize;
    let mut total_stretches = 0usize;
    let mut total_syncs = 0usize;
    let mut rigs_with_blink = 0usize;

    let bench_rigs = ["牧瀬紅莉栖ab", "椎名まゆりac", "阿万音鈴羽a"];
    let mut draw_list = DrawList::new();

    for (name, info) in &entries {
        reader
            .read_entry_by_info_into(name, *info, &mut raw_buf)
            .unwrap_or_else(|e| panic!("failed to read `{name}`: {e}"));
        let psb =
            PsbRef::parse(&raw_buf).unwrap_or_else(|e| panic!("failed to parse PSB `{name}`: {e}"));
        let motion = MotionData::parse(psb)
            .unwrap_or_else(|e| panic!("failed to parse MotionData `{name}`: {e}"));
        if motion.kind != MotionKind::Emote {
            continue;
        }
        let em = motion
            .emote
            .as_ref()
            .expect("Emote motion must have metadata");
        let dyn_def = &em.dynamics;

        emote_rigs_tested += 1;
        total_timelines += em.timelines.len();
        total_transitions += dyn_def.transitions.len();
        total_clamps += dyn_def.clamps.len();
        total_strings += dyn_def.velvety_strings.len();
        total_jellies += dyn_def.velvety_jellies.len();
        total_blooms += dyn_def.velvety_blooms.len();
        total_catenaries += dyn_def.velvety_catenaries.len();
        total_stretches += dyn_def.velvety_stretches.len();
        total_syncs += dyn_def.velvety_syncs.len();

        assert_eq!(
            em.timelines.len(),
            dyn_def.timeline_spans.len(),
            "rig `{name}` timeline_spans mismatch"
        );

        let mut player = MotionPlayer::new(&motion);
        player.set_rng_seed(0x5EED_2026_0000_0001 + emote_rigs_tested as u64);

        let main_tl = em
            .timelines
            .iter()
            .enumerate()
            .find(|(idx, t)| !t.diff && !dyn_def.timeline_spans[*idx].tracks.is_empty())
            .map(|(_, t)| t.label.as_str());
        let diff_tl = em
            .timelines
            .iter()
            .enumerate()
            .find(|(idx, t)| t.diff && !dyn_def.timeline_spans[*idx].tracks.is_empty())
            .map(|(_, t)| t.label.as_str());

        if let Some(tl) = main_tl {
            assert!(
                player.play_timeline(tl, m2_motion::TimelinePlayFlags::NONE),
                "rig `{name}` failed to start main timeline `{tl}`"
            );
        }

        // Pre-warm draw_list with one active physics + wind + diff timeline burst so steady-state
        // capacity can be verified across all remaining frames.
        player.set_wind(-1.5, 1.5, 2.5, 0.6, 1.4);
        if let Some(dtl) = diff_tl {
            assert!(player.fade_in_timeline(dtl, 20.0, 0.0));
        }
        player.set_variables(
            &[("head_LR", 45.0), ("head_UD", 20.0), ("body_LR", 25.0)],
            15.0,
            0.0,
        );
        player.set_mouth_level(0.75);

        let mut saw_blink_change = false;
        let initial_eye = player.get_variable("face_eye_open");
        let mut steady_caps: Option<(usize, usize, usize)> = None;
        let mut steady_reallocs = 0usize;

        let t_sim = Instant::now();
        for f in 0u32..300 {
            // Scripted live choreography across 5 seconds (300 frames at 60 Hz).
            match f {
                45 => {
                    player.set_variables(
                        &[("head_LR", -55.0), ("head_UD", -25.0), ("body_LR", -30.0)],
                        25.0,
                        1.0,
                    );
                }
                110 => {
                    if let Some(dtl) = diff_tl {
                        assert!(player.set_timeline_blend_ratio(dtl, 0.6, 15.0, 0.0));
                    }
                    player.set_variables(
                        &[("head_LR", 60.0), ("head_UD", 30.0), ("body_LR", 20.0)],
                        20.0,
                        -1.0,
                    );
                }
                180 => {
                    player.stop_wind();
                    if let Some(dtl) = diff_tl {
                        assert!(player.fade_out_timeline(dtl, 20.0, 0.0));
                    }
                    player.set_variables(
                        &[("head_LR", 0.0), ("head_UD", 0.0), ("body_LR", 0.0)],
                        20.0,
                        0.0,
                    );
                }
                240 => {
                    player.skip_physics();
                    player.set_variables(&[("head_LR", 35.0), ("head_UD", -15.0)], 15.0, 0.0);
                }
                _ => {}
            }

            // Modulate audio RMS lip-sync wave for the first 210 frames, then silence.
            let mouth_rms = if f < 210 {
                0.5 + 0.5 * ((f as f32) * 0.25).sin()
            } else {
                0.0
            };
            player.set_mouth_level(mouth_rms);

            player.advance(1.0);
            player.evaluate(&mut draw_list);
            total_frames_evaluated += 1;

            let eye_now = player.get_variable("face_eye_open");
            if (eye_now - initial_eye).abs() > 0.5 {
                saw_blink_change = true;
            }

            assert_valid_draw_list(name, &draw_list, motion.atlases.len());
            assert!(
                !draw_list.commands().is_empty(),
                "rig `{name}` frame {f} produced zero draw commands"
            );

            // Track steady-state capacity stability after frame 30 (all dynamic parts active).
            if f == 30 {
                steady_caps = Some(draw_list.capacities());
            } else if let Some(prev) = steady_caps
                && draw_list.capacities() != prev
            {
                steady_reallocs += 1;
                steady_caps = Some(draw_list.capacities());
            }
        }
        let elapsed_us = t_sim.elapsed().as_secs_f64() * 1_000_000.0;
        let us_per_frame = elapsed_us / 300.0;

        if saw_blink_change {
            rigs_with_blink += 1;
        }

        // Dedicated steady-state zero-reallocation check + clean release benchmark on the 3 hero rigs.
        if bench_rigs.contains(&name.as_str()) {
            let mut bench_dl = DrawList::new();
            // Warm up DrawList across a full motion sweep so its buffers reach peak size.
            player.set_wind(-1.5, 1.5, 2.5, 0.5, 1.5);
            for w in 0..30 {
                let a = ((w as f32) * 0.2).sin() * 45.0;
                player.set_variable("head_LR", a);
                player.set_mouth_level(0.5 + 0.5 * ((w as f32) * 0.3).sin());
                player.advance(1.0);
                player.evaluate(&mut bench_dl);
            }
            let caps_before = bench_dl.capacities();
            let iters = 300u32;
            let t_bench = Instant::now();
            for f in 0..iters {
                let a = ((f as f32) * 0.1).sin() * 45.0;
                player.set_variable("head_LR", a);
                player.set_mouth_level(0.5 + 0.5 * ((f as f32) * 0.25).sin());
                player.advance(1.0);
                player.evaluate(&mut bench_dl);
            }
            let bench_us = t_bench.elapsed().as_secs_f64() * 1_000_000.0 / f64::from(iters);
            assert_eq!(
                bench_dl.capacities(),
                caps_before,
                "hero rig `{name}` reallocated DrawList during steady-state Phase-2 loop"
            );
            eprintln!(
                "Phase-2 HERO `{name}`: 300f_choreo={us_per_frame:.1} us/f, steady_bench={bench_us:.1} us/f, cmds={}, verts={}, tris={}, tls={}, trans={}, clamps={}, velvety(str={},jel={},blm={},cat={},strch={},sync={})",
                bench_dl.commands().len(),
                bench_dl.vertices().len(),
                bench_dl.indices().len() / 3,
                em.timelines.len(),
                dyn_def.transitions.len(),
                dyn_def.clamps.len(),
                dyn_def.velvety_strings.len(),
                dyn_def.velvety_jellies.len(),
                dyn_def.velvety_blooms.len(),
                dyn_def.velvety_catenaries.len(),
                dyn_def.velvety_stretches.len(),
                dyn_def.velvety_syncs.len(),
            );
        }

        // On non-bench rigs, allow at most occasional topology transitions (e.g. selector swapping
        // in a larger mesh), never unbounded per-frame growth.
        assert!(
            steady_reallocs <= 4,
            "rig `{name}` reallocated DrawList {steady_reallocs} times during 300-frame run"
        );
    }

    assert_eq!(emote_rigs_tested, 40, "expected 40 E-mote rigs in SGRE");
    assert_eq!(total_frames_evaluated, 40 * 300);
    assert!(
        rigs_with_blink >= 30,
        "expected automatic blink activity across rigs, saw {rigs_with_blink}/40"
    );

    eprintln!(
        "Phase-2 40-RIG SUMMARY: rigs={emote_rigs_tested}/40, frames={total_frames_evaluated} (0 NaN/Inf, all UVs in [0,1]), blinked_rigs={rigs_with_blink}/40, timelines={total_timelines}, transitions={total_transitions}, clamps={total_clamps}, velvety(string={total_strings}, jelly={total_jellies}, bloom={total_blooms}, catenary={total_catenaries}, stretch={total_stretches}, sync={total_syncs})"
    );
}
