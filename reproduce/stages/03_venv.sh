#!/usr/bin/env bash
# Stage 03: pinned Python 3.12 environment in <ws>/.venv-ahr-v1 (never `make setup` with realdata).
# Split into small pip steps so each one finishes well inside a Claude Code command timeout.
STAGE_ID=03; . "$(dirname "$0")/../lib.sh"
REQ="$CODE_DIR/requirements-repro.txt"
mkvenv() { local py; py="$(find_python312)" || { echo "python3.12 not found"; return 1; }; "$py" -m venv "$VENV"; }
pipc()   { "$VPY" -m pip install --disable-pip-version-check -c "$REQ" "$@"; }
check_env() {
  "$VPY" - "$RUN_DIR/env/python_env.json" <<'P'
import importlib, json, sys
mods = ["rdkit", "numpy", "scipy", "sklearn", "pandas", "matplotlib", "psutil", "requests", "pytest", "torch", "torch_geometric", "txagentrag"]
out = {}
for m in mods:
    try:
        out[m] = getattr(importlib.import_module(m), "__version__", "installed")
    except Exception as e:  # recorded, judged below
        out[m] = f"MISSING: {e.__class__.__name__}"
json.dump(out, open(sys.argv[1], "w"), indent=2); print(json.dumps(out, indent=2))
import os
bad = [m for m, v in out.items() if str(v).startswith("MISSING")]
if os.environ.get("AHR_SKIP_TORCH") == "1":  # authoring-sandbox test hook only; never set this on the Mac
    bad = [m for m in bad if m not in ("torch", "torch_geometric")]
if out.get("rdkit") != "2025.09.4":
    print("RDKit must be 2025.09.4 (the version behind the frozen results)"); sys.exit(1)
if bad:
    print("missing:", bad); sys.exit(1)
P
  "$VPY" -m pip freeze > "$RUN_DIR/env/pip_freeze.txt"
}
[ -x "$VPY" ] || step create_venv mkvenv || exit 1
step pip_tools   "$VPY" -m pip install --disable-pip-version-check -U "pip>=24" wheel || exit 1
step pin_small   pipc requests psutil pytest                                         || exit 1
step pin_numeric pipc numpy scipy                                                    || exit 1
step pin_ml      pipc scikit-learn pandas                                            || exit 1
step pin_plot    pipc matplotlib                                                     || exit 1
step pin_rdkit   pipc rdkit                                                          || exit 1
if [ "${AHR_SKIP_TORCH:-0}" != "1" ]; then   # AHR_SKIP_TORCH=1 is a sandbox-only test hook
  step pin_torch pipc torch           || exit 1
  step pin_pyg   pipc torch_geometric || exit 1
fi
step pkg_editable "$VPY" -m pip install --disable-pip-version-check --no-deps -e "$CODE_DIR/code" || exit 1
step check_env   check_env                                                           || exit 1
finish_stage
