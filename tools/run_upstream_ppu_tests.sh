#!/usr/bin/env bash

set -o pipefail

board=${1:?expected a PPU board type}
results=${2:?expected an absolute results directory}
if [[ ! "$board" =~ ^[A-Z0-9]+(-[A-Z0-9]+)*$ || "$results" != /* ]]; then
  echo "Invalid board type or results directory" >&2
  exit 2
fi

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd) || exit 1
source /usr/local/PPU_SDK/envsetup.sh || exit 1
set -e
export PIP_TIMEOUT=120 PIP_PROGRESS_BAR=off

scratch=$(mktemp -d)
scratch=$(cd "$scratch" && pwd -P)
upstream="$scratch/tilelang-for-sail"
python -m venv --system-site-packages "$scratch/venv"
export PATH="$scratch/venv/bin:$PATH"
python="$scratch/venv/bin/python"
wheels="$scratch/wheels"

"$python" -m pip install build pytest==9.0.0 pyyaml==6.0.3 junit-xml
"$python" -m pip install einops==0.8.1 ninja==1.13.0 cuda-bindings==13.0 'z3-solver>=4.13.0,<4.15.5' tabulate
for attempt in 1 2 3; do
  if "$python" -m pip install --timeout 120 --retries 3 mkl==2021.4.0; then
    break
  fi
  if [ "$attempt" -eq 3 ]; then
    echo "MKL installation failed after $attempt attempts" >&2
    exit 1
  fi
  sleep 10
done

"$python" "$repo/tools/ppu_wheels.py" checkout-compiler "$upstream"
"$python" "$repo/tools/ppu_wheels.py" build-compiler --source "$upstream" --wheel-dir "$wheels"
"$python" -m build --wheel --outdir "$wheels" "$repo"
"$python" "$repo/tools/ppu_wheels.py" install \
  --compiler "$wheels"/tilelang-*.whl \
  --tilescale "$wheels"/tilescale_for_sail-*.whl

# Run the pinned upstream suite with the examples and tests from this PR.
mv "$upstream/testing/python/ppu/tilescale" "$scratch/upstream-tilescale-tests"
cp -a "$repo/testing/python/ppu/tilescale" "$upstream/testing/python/ppu/"
cp -a "$repo/testing/python/ppu/language/." "$upstream/testing/python/ppu/language/"
mv "$upstream/examples/ppu/fusion" "$scratch/upstream-fusion"
cp -a "$repo/examples/ppu/fusion" "$upstream/examples/ppu/"

cd "$upstream"
export CI_TEST_PLATFORM="$board"
cp ".github/scripts/${board}_skip.json" .
mkdir -p "$results"

# The original conftest leaves the checkout in place if it is already on sys.path.
# Keep both installed wheels ahead of it for the runner and its pytest subprocesses.
site_packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export PYTHONSAFEPATH=1
export PYTHONPATH="$site_packages:$upstream${PYTHONPATH:+:$PYTHONPATH}"
"$python" - <<'PY'
from pathlib import Path
import sysconfig

import tilelang
import tilescale
import torch

site_packages = Path(sysconfig.get_path("purelib")).resolve()
for package in (tilelang, tilescale):
    path = Path(package.__file__).resolve()
    if not path.is_relative_to(site_packages):
        raise SystemExit(f"{package.__name__} did not load from the installed wheel: {path}")
    print(path)
if not torch.cuda.is_available():
    raise SystemExit("No visible PPU")
PY

test_status=0
"$python" .github/scripts/test_tilelang.py -o "$results/test_result.xml" -v --timeout 600 --workers 6 || test_status=$?
if [[ -s "$results/test_result.xml" ]]; then
  if [ "$test_status" -eq 0 ]; then
    job_status=succeeded
  else
    job_status=failed
  fi
  "$python" .github/scripts/report_test_results.py \
    --xml "$results/test_result.xml" \
    --title "TileLang PPU Regression ($board)" \
    --job-status "$job_status" > "$results/summary.md" || true
fi
exit "$test_status"
