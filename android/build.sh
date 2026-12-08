#!/usr/bin/env sh
# Builds target/android/sgre.apk: arm64-v8a only, 16 KiB page-aligned, signed with a debug key,
# without copyrighted game assets or hardcoded personal URLs.
#
# Requirements: Android SDK (build-tools, platform), Android NDK, JDK (jar/keytool), and Rust:
#   rustup target add aarch64-linux-android
#
# Environment variables (all optional):
#   ANDROID_HOME      Android SDK (default: %LOCALAPPDATA%\Android\Sdk on Windows, ~/Android/Sdk)
#   ANDROID_NDK_HOME  Android NDK (default: newest under D:/android/sdk/ndk, then $ANDROID_HOME/ndk)
#   ANDROID_KEYSTORE  Signing keystore (default: D:/android/debug.keystore, generated if missing)
#   SGRE_ICON         Path to a launcher PNG icon
#   SGRE_GAME_DIR     Local SGRE folder: extracts sgre_steam.exe icon via tools/extract-icon.py
#   SGRE_PACK_URL     Optional compile-time fallback pack URL (never hardcoded in this repository)
#   SGRE_VERSION_CODE APK versionCode (default: 1)
#   SGRE_VERSION_NAME APK versionName (default: 0.1.0)
#
# Usage:
#   SGRE_GAME_DIR="G:/SteamLibrary/steamapps/common/SGRE" bash android/build.sh
set -eu

absolute() { printf '%s/%s' "$(cd "$(dirname "$1")" && pwd)" "$(basename "$1")"; }
icon="${SGRE_ICON:-}"
game="${SGRE_GAME_DIR:-}"
if [ -n "$icon" ]; then
	[ -f "$icon" ] || { echo "SGRE_ICON: no file $icon" >&2; exit 1; }
	icon="$(absolute "$icon")"
elif [ -n "$game" ]; then
	[ -d "$game" ] || { echo "SGRE_GAME_DIR: no folder $game" >&2; exit 1; }
	game="$(absolute "$game")"
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
min_sdk=26
version_code="${SGRE_VERSION_CODE:-1}"
version_name="${SGRE_VERSION_NAME:-0.1.0}"

case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*)
	host=windows-x86_64
	exe=.exe
	bat=.bat
	sdk="${ANDROID_HOME:-$(cygpath -u "$LOCALAPPDATA")/Android/Sdk}"
	tools=/d/android
	;;
Linux)
	host=linux-x86_64
	exe=
	bat=
	sdk="${ANDROID_HOME:-$HOME/Android/Sdk}"
	tools="$HOME/android"
	;;
*)
	echo "unsupported host $(uname -s)" >&2
	exit 1
	;;
esac

newest() { ls "$1" | sort -V | tail -n 1; }
if [ -z "${ANDROID_NDK_HOME:-}" ]; then
	for dir in "$tools/sdk/ndk" "$sdk/ndk"; do
		if [ -d "$dir" ]; then
			ANDROID_NDK_HOME="$dir/$(newest "$dir")"
			break
		fi
	done
fi
ndk="${ANDROID_NDK_HOME:?no NDK found: set ANDROID_NDK_HOME}"
build_tools="$sdk/build-tools/$(newest "$sdk/build-tools")"
platform="$sdk/platforms/$(newest "$sdk/platforms")"
target_sdk="${platform##*-}"
keystore="${ANDROID_KEYSTORE:-$tools/debug.keystore}"
llvm="$ndk/toolchains/llvm/prebuilt/$host/bin"

# Use clang directly instead of the NDK's .cmd wrappers so long wgpu link lines are not truncated.
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$llvm/clang$exe"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-Clink-arg=--target=aarch64-linux-android$min_sdk"
export CC_aarch64_linux_android="$llvm/clang$exe"
export CFLAGS_aarch64_linux_android="--target=aarch64-linux-android$min_sdk"
export AR_aarch64_linux_android="$llvm/llvm-ar$exe"

cd "$root"
# Run through ./x.sh so host build scripts and proc macros use the MSVC linker on Windows.
./x.sh build -p sgre-android --lib --release --target aarch64-linux-android
lib="target/aarch64-linux-android/release/libsgre_android.so"

out="target/android"
rm -rf "$out"
mkdir -p "$out/apk"
manifest="android/AndroidManifest.xml"
resources=

if [ -z "$icon" ] && [ -n "$game" ]; then
	python="$(command -v python3 || command -v python || true)"
	[ -n "$python" ] || { echo "SGRE_GAME_DIR needs Python 3 for tools/extract-icon.py" >&2; exit 1; }
	command -v cygpath >/dev/null && game="$(cygpath -m "$game")"
	"$python" tools/extract-icon.py "$game" "$out/icon"
	icon="$out/icon/favicon.png"
fi

if [ -n "$icon" ]; then
	mkdir -p "$out/res/mipmap-xxxhdpi"
	cp "$icon" "$out/res/mipmap-xxxhdpi/ic_launcher.png"
	"$build_tools/aapt2$exe" compile --dir "$out/res" -o "$out/res.zip"
	sed 's|^\( *\)<application$|\1<application android:icon="@mipmap/ic_launcher"|' \
		android/AndroidManifest.xml >"$out/AndroidManifest.xml"
	grep -q 'android:icon=' "$out/AndroidManifest.xml" || { echo "no <application line in manifest" >&2; exit 1; }
	manifest="$out/AndroidManifest.xml"
	resources="$out/res.zip"
fi

"$build_tools/aapt2$exe" link -o "$out/linked.apk" \
	--manifest "$manifest" \
	-I "$platform/android.jar" \
	--min-sdk-version "$min_sdk" --target-sdk-version "$target_sdk" \
	--version-code "$version_code" --version-name "$version_name" \
	${resources:+"$resources"}

(cd "$out/apk" && jar --extract --file ../linked.apk)
mkdir -p "$out/apk/lib/arm64-v8a"
cp "$lib" "$out/apk/lib/arm64-v8a/"

# Store everything uncompressed (-0): Android mmaps libsgre_android.so straight from the APK
# (extractNativeLibs="false") and expects resources.arsc stored.
jar --create --no-manifest --no-compress --file "$out/unaligned.apk" -C "$out/apk" .
# -P 16 aligns shared libraries on 16 KiB boundaries for Android 15+ 16 KiB page-size devices.
"$build_tools/zipalign$exe" -f -P 16 4 "$out/unaligned.apk" "$out/aligned.apk"

if [ ! -f "$keystore" ]; then
	mkdir -p "$(dirname "$keystore")"
	keytool -genkeypair -keystore "$keystore" -storepass android -keypass android \
		-alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
		-dname "CN=Android Debug,O=Android,C=US"
fi

"$build_tools/apksigner$bat" sign --ks "$keystore" --ks-pass pass:android \
	--key-pass pass:android --out "$out/sgre.apk" "$out/aligned.apk"

rm -rf "$out/apk" "$out/unaligned.apk" "$out/aligned.apk" "$out/sgre.apk.idsig" \
	"$out/linked.apk" "$out/icon" "$out/res" "$out/res.zip" "$out/AndroidManifest.xml"

"$build_tools/apksigner$bat" verify --print-certs "$out/sgre.apk"
echo "built $root/$out/sgre.apk"
