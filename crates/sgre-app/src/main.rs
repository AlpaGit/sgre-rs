//! `sgre-app`: interactive PC runtime and headless offscreen capture runner for STEINS;GATE RE:BOOT.

#![forbid(unsafe_code)]

mod app;
mod audio;
mod capture;
mod config;
mod input;
mod save_store;
mod video;

use anyhow::Result;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(true)
        .init();

    let args = config::AppArgs::parse(std::env::args().skip(1))?;
    let game_dir = config::resolve_game_dir(args.game_dir.as_deref())?;
    let seed = config::resolve_seed(&game_dir)?;

    if let Some(capture_dir) = args.capture_dir {
        capture::run_headless_capture(&game_dir, &seed, &args.language, &capture_dir, args.frames)
    } else {
        let save_dir = config::resolve_save_dir(args.save_dir.as_deref());
        app::run_interactive(game_dir, save_dir, seed, args.language, args.frames)
    }
}
