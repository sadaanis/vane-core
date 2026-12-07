#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
APPDIR="${1:-${ROOT_DIR}/dist/VaneVANTAGE.AppDir}"
BIN="${ROOT_DIR}/target/release/vane-vantage-linux"

if [ ! -x "${BIN}" ]; then
  OIDN_DIR="${OIDN_DIR:-/usr}" cargo build --release -p vane-vantage-linux --manifest-path "${ROOT_DIR}/Cargo.toml"
fi

if ldd "${BIN}" | grep -iE 'wine|proton|electron'; then
  echo "ERROR: Prohibited Wine/Proton/Electron linkage detected in ${BIN}" >&2
  exit 1
fi

rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/share/applications"
install -Dm755 "${BIN}" "${APPDIR}/usr/bin/vane-vantage-linux"
install -Dm644 "${ROOT_DIR}/Linux/Vane VANTAGE/packaging/com.sadaani.VaneStudio.desktop" \
  "${APPDIR}/com.sadaani.VaneStudio.desktop"
ln -sf usr/bin/vane-vantage-linux "${APPDIR}/AppRun"
echo "Built clean native Vane VANTAGE AppDir at ${APPDIR}"
