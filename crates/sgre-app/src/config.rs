//! CLI argument parsing, game directory discovery, and read-only seed resolution.
//!
//! Never hardcodes any decryption key and never modifies or executes `sgre_steam.exe`.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// Parsed command-line options for `sgre-app`.
#[derive(Debug, Clone)]
pub struct AppArgs {
    pub game_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub language: String,
    pub capture_dir: Option<PathBuf>,
    pub frames: Option<u32>,
}

impl AppArgs {
    /// Parses CLI arguments from an iterator (typically `std::env::args().skip(1)`).
    ///
    /// # Errors
    /// Returns an error if an argument value is missing or malformed.
    pub fn parse<I, S>(iter: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut game_dir = None;
        let mut save_dir = None;
        let mut language = String::from("en");
        let mut capture_dir = None;
        let mut frames = None;

        let mut it = iter.into_iter().map(Into::into);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--game-dir" => {
                    let val = it.next().context("--game-dir requires a path")?;
                    game_dir = Some(PathBuf::from(val));
                }
                "--save-dir" => {
                    let val = it.next().context("--save-dir requires a path")?;
                    save_dir = Some(PathBuf::from(val));
                }
                "--language" => {
                    let val = it
                        .next()
                        .context("--language requires a code (e.g. en, ja)")?;
                    language = val;
                }
                "--capture-dir" => {
                    let val = it
                        .next()
                        .context("--capture-dir requires a directory path")?;
                    capture_dir = Some(PathBuf::from(val));
                }
                "--frames" => {
                    let val = it.next().context("--frames requires an integer")?;
                    let parsed: u32 = val.parse().context("--frames must be a positive integer")?;
                    frames = Some(parsed);
                }
                "-h" | "--help" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => {
                    bail!("unknown argument: {other} (run with --help for usage)");
                }
            }
        }

        Ok(Self {
            game_dir,
            save_dir,
            language,
            capture_dir,
            frames,
        })
    }
}

fn print_usage() {
    eprintln!(
        "sgre-app - STEINS;GATE RE:BOOT open-source Rust runtime\n\
         \n\
         USAGE:\n\
         \tsgre-app [OPTIONS]\n\
         \n\
         OPTIONS:\n\
         \t--game-dir <path>      Path to SGRE installation containing wind3d11data/\n\
         \t--save-dir <path>      Directory for persistent game saves\n\
         \t--language <code >     Language code (default: en; e.g. en, ja)\n\
         \t--capture-dir <dir>    Headless offscreen capture mode (no OS window)\n\
         \t--frames <n>           Optional frame cap for headless/interactive runs\n\
         \t-h, --help             Show this help message"
    );
}

/// Resolves the SGRE installation root directory containing `wind3d11data/`.
///
/// Order: `--game-dir`, then `SGRE_DIR` env var, then standard Steam install paths.
///
/// # Errors
/// Returns an error if no valid SGRE installation directory is found.
pub fn resolve_game_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.join("wind3d11data").is_dir() {
            return Ok(p.to_path_buf());
        }
        bail!(
            "--game-dir '{}' does not contain wind3d11data/",
            p.display()
        );
    }

    if let Some(env_dir) = std::env::var_os("SGRE_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("wind3d11data").is_dir() {
            return Ok(p);
        }
    }

    let defaults = [
        Path::new(r"G:\SteamLibrary\steamapps\common\SGRE"),
        Path::new(r"C:\Program Files (x86)\Steam\steamapps\common\SGRE"),
        Path::new(r"D:\SteamLibrary\steamapps\common\SGRE"),
    ];
    for cand in defaults {
        if cand.join("wind3d11data").is_dir() {
            return Ok(cand.to_path_buf());
        }
    }

    bail!(
        "could not locate SGRE installation (pass --game-dir <path> or set SGRE_DIR pointing to a folder with wind3d11data/)"
    );
}

/// Resolves the archive decryption seed from `SGRE_KEY` env var or read-only inspection of
/// `<game_dir>/sgre_steam.exe` (verified at `0x140048590`: immediately follows `"-outputlog\0"`).
///
/// Never hardcodes any key and never executes or modifies `sgre_steam.exe`.
///
/// # Errors
/// Returns an error if neither `SGRE_KEY` nor a readable `sgre_steam.exe` yields the seed.
pub fn resolve_seed(game_dir: &Path) -> Result<String> {
    if let Ok(k) = std::env::var("SGRE_KEY") {
        if !k.is_empty() {
            return Ok(k);
        }
    }

    let exe = game_dir.join("sgre_steam.exe");
    let bytes = std::fs::read(&exe).with_context(|| {
        format!(
            "failed to read {} (or set SGRE_KEY environment variable)",
            exe.display()
        )
    })?;

    let needle = b"-outputlog\0";
    let idx = bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .context("could not locate -outputlog marker in sgre_steam.exe")?;

    let mut pos = idx + needle.len();
    while pos < bytes.len() && bytes[pos] == 0 {
        pos += 1;
    }
    let end = bytes[pos..]
        .iter()
        .position(|&b| b == 0)
        .map(|off| pos + off)
        .context("unterminated archive seed in sgre_steam.exe")?;

    let seed = std::str::from_utf8(&bytes[pos..end])
        .context("invalid UTF-8 archive seed in sgre_steam.exe")?;
    if seed.is_empty() {
        bail!("extracted empty archive seed from sgre_steam.exe");
    }
    Ok(seed.to_owned())
}

/// Resolves the persistent save directory (`--save-dir` or OS user data directory).
pub fn resolve_save_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("sgre-rs").join("saves");
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME") {
        return PathBuf::from(xdg).join("sgre-rs").join("saves");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("sgre-rs")
            .join("saves");
    }
    PathBuf::from("saves")
}
