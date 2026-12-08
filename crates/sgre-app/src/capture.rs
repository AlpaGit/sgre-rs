//! Headless offscreen visual verification runner (`--capture-dir <dir>`).
//!
//! Opens ZERO OS windows; renders real STEINS;GATE RE:BOOT scenes at 1920x1080 via `m2-render`
//! offscreen `wgpu` readback and writes PNGs for visual inspection.

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use m2_host::{FrameInput, FsArchiveProvider, Host, HostConfig, MemorySaveStore, key};
use m2_motion::{DrawList, MotionData, MotionPlayer};
use m2_render::{DEFAULT_VRAM_BUDGET_BYTES, Renderer};

use crate::video::VideoManager;

const CAPTURE_W: u32 = 1920;
const CAPTURE_H: u32 = 1080;
const FRAME_MS_60HZ: f64 = 1000.0 / 60.0;

/// Runs headless visual capture against `game_dir` and writes:
/// 1. `<capture_dir>/01_title.png`: live title screen (`sg_titlebg.webm` + `titlelogo` + `topmenu`)
/// 2. `<capture_dir>/02_prologue.png`: `resg00_01.ks` prologue scene (BG/CG + `MSGWIN` + dialogue)
/// 3. `<capture_dir>/03_emote_kurisu.png`: live E-mote character or verified `牧瀬紅莉栖ab` rig
///    with pose + Velvety physics over a game background.
///
/// # Errors
/// Returns an error if the GPU device, game boot, or PNG encoding fails.
pub fn run_headless_capture(
    game_dir: &Path,
    seed: &str,
    language: &str,
    capture_dir: &Path,
    max_frames: Option<u32>,
) -> Result<()> {
    fs::create_dir_all(capture_dir).with_context(|| {
        format!(
            "failed to create capture directory {}",
            capture_dir.display()
        )
    })?;

    let data_dir = game_dir.join("wind3d11data");
    let mut renderer = pollster::block_on(Renderer::new_headless(DEFAULT_VRAM_BUDGET_BYTES))
        .context("failed to initialize headless wgpu renderer")?;
    let mut video = VideoManager::new(&data_dir, seed);

    let mut cfg = HostConfig::new(seed);
    cfg.steam_os = true;
    cfg.language = language.to_owned();
    cfg.headless_movie_duration_ms = 2000.0;
    // Start with external_movie_clock = true for the title background video when ffmpeg is present.
    cfg.external_movie_clock = video.is_available();

    let provider = Box::new(FsArchiveProvider::new(&data_dir));
    let store = Box::new(MemorySaveStore::new());
    let mut host = Host::new(cfg, provider, store);

    host.boot().context("failed to boot script/main.nut")?;

    let mut rgba_buf = Vec::new();
    let mut readback_total_ms = 0.0f64;
    let mut readback_samples = 0u32;
    let mut gpu_total_ms = 0.0f64;
    let mut gpu_samples = 0u32;

    // ------------------------------------------------------------------------
    // Capture 1: Title screen (`sg_titlebg.webm` + `titlelogo` + `topmenu`)
    // ------------------------------------------------------------------------
    let title_budget = max_frames.unwrap_or(1100);
    let mut reached_topmenu = false;
    for f in 0..title_budget {
        let keys = if f >= 200 && f % 60 == 0 { key::A } else { 0 };
        host.step(FrameInput {
            keys,
            ..FrameInput::default()
        })
        .context("step toward title screen")?;
        video.update(&mut host, &mut renderer, None, FRAME_MS_60HZ);

        if host
            .snapshot()
            .motions
            .iter()
            .any(|m| m.chara == "topmenu" && m.motion == "show_org" && !m.playing)
        {
            reached_topmenu = true;
            break;
        }
    }

    // Step a few extra settled frames and ensure `sg_titlebg.webm` has decoded a vivid real frame.
    let title_movie_id = host
        .scene()
        .borrow()
        .movies
        .values()
        .find(|m| m.path.contains("sg_titlebg"))
        .map(|m| m.id);
    if let Some(mid) = title_movie_id {
        let decoded =
            video.decode_frames_blocking(mid, 600, &mut renderer, Duration::from_secs(20));
        eprintln!("[capture] title movie id={mid} decoded_600f={decoded}");
    }
    for _ in 0..15 {
        host.step(FrameInput::default())?;
        video.update(&mut host, &mut renderer, None, FRAME_MS_60HZ);
    }

    log_scene_diagnostics("01_title", &host);
    // Warm up GPU texture cache, measure 30 pure-GPU frames (no CPU readback), then read back PNG.
    {
        let sc = host.scene().borrow();
        let mut vfs = host.vfs().borrow_mut();
        renderer.render_scene_offscreen_gpu(&sc, &mut vfs, CAPTURE_W, CAPTURE_H)?;
        let mut scene_gpu_ms = 0.0f64;
        for _ in 0..30 {
            let t0 = Instant::now();
            renderer.render_scene_offscreen_gpu(&sc, &mut vfs, CAPTURE_W, CAPTURE_H)?;
            scene_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        gpu_total_ms += scene_gpu_ms;
        gpu_samples += 30;
        let t0 = Instant::now();
        let stats =
            renderer.render_scene_to_rgba8(&sc, &mut vfs, CAPTURE_W, CAPTURE_H, &mut rgba_buf)?;
        readback_total_ms += t0.elapsed().as_secs_f64() * 1000.0;
        readback_samples += 1;
        eprintln!(
            "[capture] 01_title stats: draws={} verts={} tris={} gpu={:.2} ms/f (~{:.0} FPS) vram={} MiB",
            stats.draw_calls,
            stats.vertices,
            stats.triangles,
            scene_gpu_ms / 30.0,
            1000.0 / (scene_gpu_ms / 30.0).max(0.001),
            stats.vram_used_bytes / (1024 * 1024)
        );
    }
    let title_path = capture_dir.join("01_title.png");
    write_rgba8_png(&title_path, CAPTURE_W, CAPTURE_H, &rgba_buf)?;
    eprintln!(
        "[capture] wrote {} (reached_topmenu={reached_topmenu})",
        title_path.display()
    );

    // ------------------------------------------------------------------------
    // Capture 2: Prologue `resg00_01.ks` (BG/CG + MSGWIN + dialogue text)
    // ------------------------------------------------------------------------
    // Switch to fast headless movie progression so the 90s opening/prologue movie finishes in a
    // few ticks during automated capture without blocking.
    video.stop_all(&mut renderer, None);
    host.scene_mut().external_movie_clock = false;
    host.scene_mut().headless_movie_duration_ms = 200.0;

    let mut captured_prologue = false;
    let mut found_in_game_emote = false;
    let prologue_budget = max_frames.unwrap_or(2800);
    for f in 0..prologue_budget {
        let keys = if f % 35 == 0 { key::A } else { 0 };
        host.step(FrameInput {
            keys,
            ..FrameInput::default()
        })
        .context("step into prologue")?;

        if !captured_prologue {
            let has_real_dialogue = {
                let sc = host.scene().borrow();
                let has_msgwin = sc.motions.values().any(|m| {
                    m.visible && (m.chara.eq_ignore_ascii_case("MSGWIN") || m.chara.contains("MSG"))
                });
                let has_visible_text = sc.text_nodes.values().any(|t| {
                    t.visible
                        && t.opacity > 0.1
                        && !t.runs.is_empty()
                        && t.visible_chars >= 8
                        && !t.text.trim().is_empty()
                        && !t.text.contains("${dialog}")
                });
                let has_story_log = sc
                    .dialogue_log
                    .iter()
                    .filter(|s| !s.starts_with('%') && !s.contains("${dialog}"))
                    .count()
                    >= 3;
                has_visible_text && (has_msgwin || has_story_log)
            };
            if has_real_dialogue {
                // Step 30 idle frames so typewriter reveal finishes and fades settle.
                for _ in 0..30 {
                    host.step(FrameInput::default())?;
                }
                log_scene_diagnostics("02_prologue", &host);
                {
                    let sc = host.scene().borrow();
                    let mut vfs = host.vfs().borrow_mut();
                    renderer.render_scene_offscreen_gpu(&sc, &mut vfs, CAPTURE_W, CAPTURE_H)?;
                    let mut scene_gpu_ms = 0.0f64;
                    for _ in 0..30 {
                        let t0 = Instant::now();
                        renderer.render_scene_offscreen_gpu(&sc, &mut vfs, CAPTURE_W, CAPTURE_H)?;
                        scene_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    gpu_total_ms += scene_gpu_ms;
                    gpu_samples += 30;
                    let t0 = Instant::now();
                    let stats = renderer.render_scene_to_rgba8(
                        &sc,
                        &mut vfs,
                        CAPTURE_W,
                        CAPTURE_H,
                        &mut rgba_buf,
                    )?;
                    readback_total_ms += t0.elapsed().as_secs_f64() * 1000.0;
                    readback_samples += 1;
                    eprintln!(
                        "[capture] 02_prologue stats: draws={} verts={} tris={} gpu={:.2} ms/f (~{:.0} FPS) vram={} MiB",
                        stats.draw_calls,
                        stats.vertices,
                        stats.triangles,
                        scene_gpu_ms / 30.0,
                        1000.0 / (scene_gpu_ms / 30.0).max(0.001),
                        stats.vram_used_bytes / (1024 * 1024)
                    );
                }
                let pro_path = capture_dir.join("02_prologue.png");
                write_rgba8_png(&pro_path, CAPTURE_W, CAPTURE_H, &rgba_buf)?;
                eprintln!("[capture] wrote {}", pro_path.display());
                captured_prologue = true;
                break;
            }
        }
    }

    if !captured_prologue {
        log_scene_diagnostics("02_prologue_fallback", &host);
        let sc = host.scene().borrow();
        let mut vfs = host.vfs().borrow_mut();
        renderer.render_scene_to_rgba8(&sc, &mut vfs, CAPTURE_W, CAPTURE_H, &mut rgba_buf)?;
        let pro_path = capture_dir.join("02_prologue.png");
        write_rgba8_png(&pro_path, CAPTURE_W, CAPTURE_H, &rgba_buf)?;
        eprintln!("[capture] wrote fallback {}", pro_path.display());
    }

    // ------------------------------------------------------------------------
    // Capture 3: E-mote Kurisu (`牧瀬紅莉栖ab`) with pose + Velvety physics over scene BG
    // ------------------------------------------------------------------------
    // Check if an in-game E-mote is already visible; otherwise render `牧瀬紅莉栖ab` directly
    // through `m2-render` over a real background from `image_body.bin`.
    {
        let sc = host.scene().borrow();
        if sc
            .emotes
            .values()
            .any(|e| e.visible && !e.resource_path.is_empty() && e.data.is_some())
        {
            found_in_game_emote = true;
        }
    }

    let emote_path = capture_dir.join("03_emote_kurisu.png");
    if found_in_game_emote {
        log_scene_diagnostics("03_emote_ingame", &host);
        let sc = host.scene().borrow();
        let mut vfs = host.vfs().borrow_mut();
        let t0 = Instant::now();
        renderer.render_scene_to_rgba8(&sc, &mut vfs, CAPTURE_W, CAPTURE_H, &mut rgba_buf)?;
        readback_total_ms += t0.elapsed().as_secs_f64() * 1000.0;
        readback_samples += 1;
        write_rgba8_png(&emote_path, CAPTURE_W, CAPTURE_H, &rgba_buf)?;
        eprintln!("[capture] wrote in-game E-mote {}", emote_path.display());
    } else {
        let mut vfs = host.vfs().borrow_mut();
        let kurisu_path = "motion/牧瀬紅莉栖ab.psb";
        let kurisu_bytes = vfs
            .read_file(kurisu_path)
            .or_else(|_| vfs.read_file("motion/牧瀬紅莉栖ab"))
            .context("failed to read Kurisu E-mote rig from motion archive")?;
        renderer
            .preload_motion_bytes(kurisu_path, &kurisu_bytes)
            .context("failed to upload Kurisu BC7/L8/A8 atlases")?;

        // Parse and evaluate on an 8 MiB worker stack so unoptimized debug builds never overflow
        // Windows' default 1 MiB main thread stack during deep nested E-mote traversal.
        let dl = std::thread::Builder::new()
            .name("emote-eval".to_owned())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || -> Result<DrawList> {
                let data = MotionData::parse_bytes(&kurisu_bytes)
                    .context("failed to parse Kurisu E-mote MotionData")?;
                let mut player = MotionPlayer::new(&data);
                player.set_rng_seed(0x05EE_DCAF_E104_8596);
                let base_scale = data
                    .emote
                    .as_ref()
                    .map_or(1.0, |e| if e.scale > 0.0 { e.scale } else { 1.0 });
                // Center Kurisu cleanly in 1920x1080 frame with natural bust/portrait framing.
                player.set_position(960.0, 560.0);
                player.set_scale(base_scale * 0.80);
                player.set_wind(-1.2, 1.2, 2.0, 0.4, 1.2);
                player.set_variables(
                    &[("head_LR", 18.0), ("head_UD", -6.0), ("body_LR", 10.0)],
                    15.0,
                    0.0,
                );
                player.set_mouth_level(0.35);

                let mut dl = DrawList::with_capacity(4096, 12288, 256);
                for _ in 0..60 {
                    player.advance(1.0);
                }
                player.evaluate(&mut dl);
                Ok(dl)
            })
            .context("failed to spawn E-mote evaluation thread")?
            .join()
            .map_err(|_| anyhow::anyhow!("E-mote evaluation thread panicked"))??;

        // Pick a real scenic STEINS;GATE RE:BOOT background from the mounted `image/` archive.
        let all_imgs = vfs.list_entries("image/");
        let bg_candidate = all_imgs
            .iter()
            .find(|p| {
                let low = p.to_ascii_lowercase();
                (low.contains("resg_bg")
                    || low.contains("rbg")
                    || low.contains("bg0")
                    || low.contains("bg1"))
                    && !low.contains("ibg")
                    && !low.contains("black")
                    && !low.contains("white")
            })
            .or_else(|| {
                all_imgs.iter().find(|p| {
                    let low = p.to_ascii_lowercase();
                    low.starts_with("image/ev_") && !low.contains("thumb")
                })
            })
            .cloned();
        eprintln!(
            "[capture] Kurisu E-mote: cmds={} verts={} tris={} bg={:?}",
            dl.commands().len(),
            dl.vertices().len(),
            dl.triangle_count(),
            bg_candidate
        );

        renderer.render_draw_list_offscreen_gpu(
            kurisu_path,
            &dl,
            bg_candidate.as_deref(),
            &mut vfs,
            CAPTURE_W,
            CAPTURE_H,
        )?;
        let mut emote_gpu_ms = 0.0f64;
        for _ in 0..30 {
            let t0 = Instant::now();
            renderer.render_draw_list_offscreen_gpu(
                kurisu_path,
                &dl,
                bg_candidate.as_deref(),
                &mut vfs,
                CAPTURE_W,
                CAPTURE_H,
            )?;
            emote_gpu_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        gpu_total_ms += emote_gpu_ms;
        gpu_samples += 30;

        let t0 = Instant::now();
        let stats = renderer.render_draw_list_to_rgba8(
            kurisu_path,
            &dl,
            bg_candidate.as_deref(),
            &mut vfs,
            CAPTURE_W,
            CAPTURE_H,
            &mut rgba_buf,
        )?;
        readback_total_ms += t0.elapsed().as_secs_f64() * 1000.0;
        readback_samples += 1;
        eprintln!(
            "[capture] 03_emote_kurisu stats: draws={} verts={} tris={} gpu={:.2} ms/f (~{:.0} FPS) vram={} MiB",
            stats.draw_calls,
            stats.vertices,
            stats.triangles,
            emote_gpu_ms / 30.0,
            1000.0 / (emote_gpu_ms / 30.0).max(0.001),
            stats.vram_used_bytes / (1024 * 1024)
        );
        write_rgba8_png(&emote_path, CAPTURE_W, CAPTURE_H, &rgba_buf)?;
        eprintln!("[capture] wrote {}", emote_path.display());
    }

    let avg_gpu_ms = if gpu_samples > 0 {
        gpu_total_ms / f64::from(gpu_samples)
    } else {
        0.0
    };
    let approx_gpu_fps = if avg_gpu_ms > 0.0 {
        1000.0 / avg_gpu_ms
    } else {
        0.0
    };
    let avg_rb_ms = if readback_samples > 0 {
        readback_total_ms / f64::from(readback_samples)
    } else {
        0.0
    };
    eprintln!(
        "[capture] DONE: bc7_hw={} gpu_only={:.2} ms/frame (~{:.1} FPS over {} frames) readback={:.2} ms/frame (over {} frames) vram={} MiB",
        renderer.supports_bc7(),
        avg_gpu_ms,
        approx_gpu_fps,
        gpu_samples,
        avg_rb_ms,
        readback_samples,
        renderer.vram_used_bytes() / (1024 * 1024)
    );

    video.stop_all(&mut renderer, None);
    Ok(())
}

fn log_scene_diagnostics(tag: &str, host: &Host) {
    let sc = host.scene().borrow();
    tracing::info!(
        tag,
        frame = sc.frame,
        layers = sc.layers.len(),
        motions = sc.motions.len(),
        emotes = sc.emotes.len(),
        texts = sc.text_nodes.len(),
        movies = sc.movies.len(),
        "captured scene"
    );
}

fn write_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("failed to create PNG file {}", path.display()))?;
    let w = BufWriter::new(file);
    let mut enc = png::Encoder::new(w, width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().context("PNG header write failed")?;
    writer
        .write_image_data(rgba)
        .context("PNG image data write failed")?;
    Ok(())
}
