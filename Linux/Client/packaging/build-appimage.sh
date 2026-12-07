#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
APPDIR="${1:-${ROOT_DIR}/dist/VaneClient.AppDir}"
BIN="${ROOT_DIR}/target/release/vane-client-linux"

if [ ! -x "${BIN}" ]; then
  cargo build --release -p vane-client-linux --manifest-path "${ROOT_DIR}/Cargo.toml"
fi

# Non-negotiable native verification: zero Wine, Proton, or Electron linkage.
if ldd "${BIN}" | grep -iE 'wine|proton|electron'; then
  echo "ERROR: Prohibited Wine/Proton/Electron linkage detected in ${BIN}" >&2
  exit 1
fi

rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/share/applications"
install -Dm755 "${BIN}" "${APPDIR}/usr/bin/vane-client-linux"
install -Dm644 "${ROOT_DIR}/Linux/Client/packaging/com.sadaani.VaneClient.desktop" \
  "${APPDIR}/com.sadaani.VaneClient.desktop"
ln -sf usr/bin/vane-client-linux "${APPDIR}/AppRun"
echo "Built clean native Linux AppDir at ${APPDIR} (ldd Wine/Proton check: PASS)"
