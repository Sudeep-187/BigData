#!/usr/bin/env bash
# Run only after the initial read-only host audit.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(id -u)" != 0 || { echo "Run setup as a normal user"; exit 1; }
source scripts/local_env.sh
mkdir -p .runtime .cache work/logs evidence/setup
if ! command -v uv >/dev/null; then
  python3 -m venv .runtime/bootstrap
  .runtime/bootstrap/bin/python -m pip install uv==0.11.26
  export PATH="$PWD/.runtime/bootstrap/bin:$PATH"
fi
for venv in .venv .venv-fgcs; do
  if [[ ! -x "$venv/bin/python" ]]; then uv venv --python 3.11.15 "$venv"; fi
  "$venv/bin/python" -c 'import sys; assert sys.version_info[:2]==(3,11), "Expected the project Python 3.11 environment"'
done
bash scripts/jdk.sh
bash scripts/spark.sh
bash scripts/repositories.sh
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu --no-deps 'torch==2.7.1+cpu'
uv pip install --python .venv/bin/python --no-deps -r requirements.lock
uv pip install --python .venv-fgcs/bin/python --no-deps -r baselines/fgcs/requirements.lock
for venv in .venv .venv-fgcs; do
  uv pip check --python "$venv/bin/python"
  uv pip freeze --python "$venv/bin/python" > "evidence/setup/$venv.freeze"
done
bash scripts/duck.sh
bash baselines/fgcs/run.sh prepare
.venv/bin/python - <<'PY'
import torch,torch_geometric,botorch,gpytorch,pyspark,duckdb,streamlit,plotly,pyarrow
for module in (torch,torch_geometric,botorch,gpytorch,pyspark,duckdb,streamlit,plotly,pyarrow):
    print(module.__name__,module.__version__)
PY
