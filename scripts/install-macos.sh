#!/usr/bin/env bash
# Install Slipring on a MacBook. Safe to run more than once.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARCH=""
BLACKHOLE_FRESH=0

log() { printf '%s\n' "$*"; }
die() { printf '%s\n' "$*" >&2; exit 1; }

need_macos() {
    local system
    system="$(uname -s)"
    [[ "$system" == "Darwin" ]] || die "This installer is for macOS. On Linux, follow the README."
    ARCH="$(uname -m)"
    case "$ARCH" in
        arm64) log "macOS on Apple Silicon (arm64)." ;;
        x86_64) log "macOS on Intel (x86_64)." ;;
        *) die "Unsupported Mac architecture: $ARCH" ;;
    esac
}

have_brew() {
    command -v brew >/dev/null 2>&1
}

load_brew() {
    if [[ -x /opt/homebrew/bin/brew ]]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    elif [[ -x /usr/local/bin/brew ]]; then
        eval "$(/usr/local/bin/brew shellenv)"
    fi
}

ensure_brew() {
    load_brew
    if have_brew; then
        log "Homebrew: $(brew --prefix)"
        return
    fi
    command -v curl >/dev/null 2>&1 || die "Homebrew is missing, and curl is not available. Install Homebrew from https://brew.sh then run this script again."
    log "Homebrew is missing. Installing it from https://brew.sh ..."
    NONINTERACTIVE=1 /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" \
        || die "Homebrew install failed. Install it from https://brew.sh then run this script again."
    load_brew
    have_brew || die "Homebrew installed, but brew is not on PATH. Open a new terminal and run this script again."
    log "Homebrew: $(brew --prefix)"
}

ensure_clt() {
    if xcode-select -p >/dev/null 2>&1; then
        return
    fi
    log "Apple command-line tools are missing."
    xcode-select --install >/dev/null 2>&1 || true
    if [[ "$ARCH" == "x86_64" ]]; then
        die "Finish the command-line tools install, then run this script again. Intel Macs need them to build one graphics library."
    fi
    log "If a later step fails to build a package, finish xcode-select --install and run this script again."
}

formula_installed() {
    brew list --formula "$1" >/dev/null 2>&1
}

cask_installed() {
    brew list --cask "$1" >/dev/null 2>&1
}

ensure_formula() {
    local name="$1"
    if formula_installed "$name"; then
        log "Already installed: $name"
        return
    fi
    log "Installing $name ..."
    brew install "$name"
}

ensure_cask() {
    local name="$1"
    if cask_installed "$name"; then
        log "Already installed: $name"
        return
    fi
    log "Installing $name ..."
    brew install --cask "$name"
}

ensure_obs() {
    if [[ -d /Applications/OBS.app ]] || cask_installed obs; then
        log "Already installed: OBS Studio"
        return
    fi
    ensure_cask obs
}

ensure_blackhole() {
    if [[ -d /Library/Audio/Plug-Ins/HAL/BlackHole2ch.driver ]] \
        || cask_installed blackhole-2ch \
        || formula_installed blackhole-2ch; then
        log "Already installed: BlackHole 2ch"
        return
    fi
    log "Installing BlackHole 2ch ..."
    if brew install --cask blackhole-2ch || brew install blackhole-2ch; then
        BLACKHOLE_FRESH=1
        return
    fi
    die "BlackHole 2ch did not install. Try: brew install --cask blackhole-2ch"
}

ensure_packages() {
    ensure_formula git
    ensure_formula uv
    ensure_formula ffmpeg
    ensure_obs
    ensure_blackhole
}

sync_python() {
    command -v uv >/dev/null 2>&1 || die "uv is not on PATH after install."
    log "Installing Python 3.12 with uv ..."
    uv python install 3.12
    log "Installing Slipring's Python packages ..."
    uv sync
    log "Downloading tracking models ..."
    uv run python tools/fetch_models.py
    log "Writing default settings ..."
    uv run python -m slipring.config
    mkdir -p "$HOME/.local/bin"
    ln -sfn "$ROOT/.venv/bin/slipring" "$HOME/.local/bin/slipring"
}

doctor() {
    log "Checking the install ..."
    uv run python - <<'PY'
import importlib.util
import tkinter  # noqa: F401  the on-screen label needs Tk

needed = ("cv2", "mediapipe", "numpy", "onnxruntime", "moderngl", "pyvirtualcam", "sounddevice", "slipring")
missing = [name for name in needed if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("Missing Python packages: " + ", ".join(missing))
print("Python imports: ok")
PY
    uv run python -c "import tkinter" \
        || die "This Python has no Tk, so the on-screen label cannot run. Reinstall Python with: uv python install 3.12 --reinstall"
    local help
    help="$(uv run slipring --help)"
    [[ "$help" == *"slipring"* ]] || die "The slipring command did not print its help text."
    log "CLI: ok"
}

print_next() {
    cat <<EOF

Slipring is installed.

Do these once:
  1. Open OBS. Allow the permissions it asks for. Click Start Virtual Camera, then Stop Virtual Camera.
     If macOS asks, approve the OBS camera extension in System Settings → General → Login Items & Extensions → Camera Extensions (or Privacy & Security on older macOS). Then quit OBS.
  2. When Terminal, iTerm or Python asks, allow Camera and Microphone.
     You can also allow them in System Settings → Privacy & Security.
  3. Test the virtual camera:
       uv run python tools/test_card.py 20
     Then start Slipring:
       uv run slipring run
     In Google Meet (Chrome) choose camera OBS Virtual Camera, mic BlackHole 2ch, and your headphones as speaker.

EOF
    if [[ "$BLACKHOLE_FRESH" -eq 1 ]]; then
        log "Restart the Mac before the Meet test so BlackHole 2ch appears as a microphone."
    fi
    if [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
        log "Add ~/.local/bin to PATH if you want to run slipring from any folder."
    fi
    log "Full MacBook notes: docs/setup-macos.md"
}

main() {
    cd "$ROOT"
    [[ -f "$ROOT/pyproject.toml" && -d "$ROOT/slipring" ]] || die "Run this script from a Slipring checkout."
    need_macos
    ensure_brew
    ensure_clt
    ensure_packages
    sync_python
    doctor
    print_next
}

main "$@"
