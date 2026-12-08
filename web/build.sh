#!/usr/bin/env sh
# Builds crates/sgre-web to wasm32-unknown-unknown (release) and generates web/pkg/ with wasm-bindgen.
set -eu

ROOT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "error: wasm-bindgen CLI not found on PATH." >&2
  echo "Install it with: cargo install wasm-bindgen-cli" >&2
  exit 1
fi

echo "[sgre-web] Building wasm32-unknown-unknown (release)..."
./x.sh build --release -p sgre-web --target wasm32-unknown-unknown

WASM_IN="$ROOT_DIR/target/wasm32-unknown-unknown/release/sgre_web.wasm"
OUT_DIR="$ROOT_DIR/web/pkg"
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "[sgre-web] Running wasm-bindgen -> web/pkg/..."
wasm-bindgen \
  --target web \
  --out-dir "$OUT_DIR" \
  "$WASM_IN"

if command -v wasm-opt >/dev/null 2>&1; then
  echo "[sgre-web] Optimizing with wasm-opt -Os..."
  wasm-opt -Os -o "$OUT_DIR/sgre_web_bg.opt.wasm" "$OUT_DIR/sgre_web_bg.wasm"
  mv "$OUT_DIR/sgre_web_bg.opt.wasm" "$OUT_DIR/sgre_web_bg.wasm"
fi

SIZE_BYTES="$(wc -c < "$OUT_DIR/sgre_web_bg.wasm" | tr -d ' ')"
echo "[sgre-web] Bundle ready: $OUT_DIR/sgre_web_bg.wasm (${SIZE_BYTES} bytes)"
