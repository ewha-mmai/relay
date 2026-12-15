#!/usr/bin/env bash
set -euo pipefail
relay_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

# Keep a single dependency manifest, but build FlashAttention after PyTorch.
"${PYTHON:-python}" - "$relay_dir" <<'PYTHON'
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
manifest = root / "requirements.txt"
lines = [line.strip() for line in manifest.read_text().splitlines()
	if line.strip() and not line.lstrip().startswith("#")]
options = [part for line in lines if line.startswith("--") for part in line.split()]
requirements = [line for line in lines if not line.startswith("--")]
bootstrap = [line for line in requirements if line.split("==")[0] in
	("torch", "torchvision", "torchaudio", "ninja", "setuptools", "packaging")]
flash = [line for line in requirements if line.startswith("flash-attn==")]
ordinary = [line for line in requirements if line not in flash]
if len(flash) != 1:
    raise ValueError("Expected one pinned flash-attn requirement")
pip = [sys.executable, "-m", "pip", "install"]
subprocess.check_call(pip + options + bootstrap)
subprocess.check_call(pip + options + ordinary)
subprocess.check_call(pip + options + ["--no-build-isolation"] + flash)
# Keep the same pins when resolving evaluator extras.
subprocess.check_call(pip + ["-c", str(manifest), "-e", str(root / "lmms-eval")])
PYTHON
