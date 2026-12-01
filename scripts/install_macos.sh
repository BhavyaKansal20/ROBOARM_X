#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This helper is for macOS. Follow the manual setup in README.md on other platforms."
  exit 1
fi

if ! xcode-select -p >/dev/null 2>&1; then
  echo "Xcode Command Line Tools are required. Run: xcode-select --install"
  exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "Conda was not found. Install Miniconda, then rerun this script."
  exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "roboarm-x"; then
  conda create -y -n roboarm-x python=3.12
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
conda run -n roboarm-x python -m pip install --upgrade pip setuptools wheel
conda run -n roboarm-x python -m pip install -e "${ROOT}[dev]"
echo
printf 'Environment is ready. Activate it with: conda activate roboarm-x\n'
printf 'Then launch with: roboarm-x\n'
