#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$0")/../.."
source scripts/local_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export LOKY_MAX_CPU_COUNT=2 MPLCONFIGDIR="$PWD/.cache/matplotlib"
dir="$PWD/external/fgcs"
revision="$(git -C "$dir" rev-parse HEAD)"
test "$revision" = 811b780a385db793d622ddaaed4e87769154f3fd
git -C "$dir" diff --exit-code HEAD
mkdir -p evidence/m4 work
export PYTHONPATH="$dir:$dir/src:$dir/src_resources:$PWD/baselines/fgcs"
py="$PWD/.venv-fgcs/bin/python"
case "$1" in
  original)
    for task in perfomance_models/garralda_perf_model_runner optimization_models/garralda_opt_model_runner; do
      result=0
      "$py" -u "$dir/src_resources/runners/$task.py" || result=$?
      echo "$task exited $result"
    done
    ;;
  prepare)
    if [[ -e evidence/m4/revision.txt ]]; then
      test "$(cat evidence/m4/revision.txt)" = "$revision" || { echo "FGCS revision mismatch"; exit 2; }
    else
      printf '%s\n' "$revision" > evidence/m4/revision.txt
    fi
    if [[ ! -e evidence/m4/source.sha256 ]]; then
      sha256sum external/fgcs/resources/dataset/{historical_dataset,lhs_initialization}.json > evidence/m4/source.sha256
    fi
    sha256sum --check evidence/m4/source.sha256
    mkdir -p work/fgcs
    git -C "$dir" archive HEAD | tar -x -C work/fgcs
    (cd work/fgcs && patch -p1 < ../../baselines/fgcs/io.patch)
    ;;
  historical|proposal)
    dir="$PWD/work/fgcs"
    export PYTHONPATH="$dir:$dir/src:$dir/src_resources:$PWD/baselines/fgcs"
    if [[ "$1" = historical ]]; then
      exec "$py" -u "$dir/src_resources/runners/perfomance_models/garralda_perf_model_runner.py"
    else
      exec "$py" -u baselines/fgcs/propose.py
    fi
    ;;
  *) echo "Expected original, prepare, historical or proposal" >&2; exit 2;;
esac
