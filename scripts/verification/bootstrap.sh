#!/bin/sh
# Repository-local tools only; never activates or modifies Conda or shell startup.
set -eu
cd "$(dirname "$0")/../.."
export UV_CACHE_DIR="$PWD/.cache/verification/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.tools/python"
mkdir -p .tools/bin "$UV_CACHE_DIR"
if [ ! -x .tools/bin/uv ]; then
  case "$(uname -s)/$(uname -m)" in
    Darwin/arm64)
      archive=$(mktemp /tmp/physical-ai-uv.XXXXXX)
      trap 'rm -f "$archive"' EXIT
      curl -fLsS https://files.pythonhosted.org/packages/03/31/eaf2a50ef5d8a1f82ba4f3563735f38f080ff3fdf34760e27a1df5d8a409/uv-0.13.13-py3-none-macosx_11_0_arm64.whl -o "$archive"
      python3 - "$archive" <<'PY'
import hashlib, pathlib, sys, zipfile
p = pathlib.Path(sys.argv[1])
if hashlib.sha256(p.read_bytes()).hexdigest() != 'c2fb77e3002ee32e993f964a0f5edb2df289bf4e20ca0cc4f0b82e0668910c02':
    raise SystemExit('uv checksum mismatch')
with zipfile.ZipFile(p) as z:
    for name in z.namelist():
        if name.endswith('/uv') or name.endswith('/uvx'):
            out = pathlib.Path('.tools/bin') / pathlib.Path(name).name
            out.write_bytes(z.read(name))
            out.chmod(0o755)
PY
      ;;
    *) echo 'Install uv for your platform, then copy its binary into .tools/bin/uv.' >&2; exit 1 ;;
  esac
fi
[ -x .venv-verification/bin/python ] || .tools/bin/uv venv --python 3.11.18 .venv-verification
if [ -f scripts/verification/requirements.lock ]; then
  .tools/bin/uv pip sync --python .venv-verification/bin/python scripts/verification/requirements.lock
else
  .tools/bin/uv pip install --python .venv-verification/bin/python packages/data_verification huggingface_hub pytest
fi
# A normal local install avoids reliance on editable .pth files, which Python
# skips when a synced macOS folder marks the files hidden.
.venv-verification/bin/python -c 'import data_verification, pyarrow, pyshacl, huggingface_hub; print("CPU verification environment ready")'
.venv-verification/bin/hf version
