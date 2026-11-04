#!/usr/bin/env python3
"""Compare a fresh rerun against the frozen v20 evidence without touching either folder.

    python tools/compare_runs.py --frozen results --rerun runs/<id>/results --out runs/<id>/report

Outputs (all under --out):
  merged_results/      frozen results overlaid with every regenerated file (input to the verifier)
  checks.csv           every reported-number check: PASS / FAIL / SUPPRESSED, with class
  diffs.csv            every numeric/boolean leaf that differs, with class
  files.csv            per-file summary (regenerated?, compared, match, mismatch, machine, missing)
  compare_summary.json machine-readable summary used by tools/write_run_report.py
  compare_report.md    human-readable report (Korean)

Leaf classes
  match       deterministic value identical (|a-b| <= 1e-9 absolute or relative)
  mismatch    deterministic value differs -> code/result drift, must be explained before submission
  machine     timing / throughput / memory / speed-up style value -> expected to differ across machines
  identity    contract hash / commitment string (changes whenever hashed inputs change)
  text        other non-numeric string differs (registry wording, ordering)
  missing     present on one side only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

MACHINE_KEY = re.compile(
    r"(elapsed|(^|_)s$|_sec|seconds|time|timing|speed|speedup|per_s|qps|throughput|rss|bytes|memory|"
    r"latency|duration|wall|_ms$|prep_s|build_s|kernel_rate|pairs_per|cost_model|_r2$|r2$)", re.I)
IDENTITY_KEY = re.compile(r"(commitment|hash|digest|sha|fingerprint_id|trace_id)", re.I)
IGNORE_KEY = re.compile(r"(note|path|file$|timestamp|date|version|host|platform|machine|python|cpu|os$)", re.I)
MACHINE_CHECK = re.compile(
    r"(footprint|throughput|speedup|speed-up|concurrency|qps|rss|cost model|cost-model|kernel|timing|memory)", re.I)
# Failing checks observed when this kit was run end to end in the authoring Linux sandbox (2026-10-27).
# "v6 main pair FPR" only appears once v6 reads the rerun's own per-seed files (--per-seed-dir, v1).
KNOWN_LINUX_FAILS = {}  # v2: the package results come from the current code; a rerun is expected to match exactly
# (machine-dependent values excepted). v1 expected 9 failures; see KNOWN_ISSUES.md for that history.
LEGACY_SKIP = ("v3_multiseed",)  # v3-era data that no v20/v1 step regenerates


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def last_key(path: str) -> str:
    tail = path.rsplit("/", 1)[-1]
    return re.sub(r"\[\d+\]$", "", tail)


def same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def classify_leaf(path, a, b):
    key = last_key(path)
    if a is None and b is None:
        return "match"
    if key == "workload_sha256":  # v2: the workload must be identical on every machine
        return "match" if a == b else "mismatch"
    if not isinstance(a, (int, float, bool)) and not isinstance(b, (int, float, bool)):
        if a == b:
            return "match"
        if IDENTITY_KEY.search(key):
            return "identity"
        if IGNORE_KEY.search(key):
            return "ignored"
        return "text"
    if same(a, b):
        return "match"
    if MACHINE_KEY.search(path.replace("/", "_")):
        return "machine"
    return "mismatch"


def compare_file(frozen: Path, rerun: Path):
    fa = dict(leaves(json.loads(frozen.read_text())))
    fb = dict(leaves(json.loads(rerun.read_text())))
    rows = []
    counts = {"compared": 0, "match": 0, "mismatch": 0, "machine": 0, "missing": 0, "ignored": 0,
              "identity": 0, "text": 0}
    for k in sorted(set(fa) | set(fb)):
        if k not in fa or k not in fb:
            counts["missing"] += 1
            rows.append((k, fa.get(k, "<absent>"), fb.get(k, "<absent>"), "missing"))
            continue
        c = classify_leaf(k, fa[k], fb[k])
        counts["compared"] += 1
        counts[c] += 1
        if c in ("mismatch", "machine", "identity", "text"):
            rows.append((k, fa[k], fb[k], c))
    return counts, rows


def run_verifier(verifier: Path, merged: Path, src: Path):
    cmd = [sys.executable, str(verifier), "--results", str(merged), "--keep-going"]
    env = dict(**__import__("os").environ)
    env["PYTHONPATH"] = str(src) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run(cmd, text=True, capture_output=True, env=env)
    checks = []
    for line in (p.stdout + "\n" + p.stderr).splitlines():
        m = re.match(r"^(PASS|FAIL|SUPPRESSED PASS)\s+(.*)$", line.strip())
        if not m:
            continue
        status = {"SUPPRESSED PASS": "SUPPRESSED"}[m.group(1)] if m.group(1).startswith("SUPP") else m.group(1)
        body = m.group(2)
        name = body.split(":", 1)[0].replace(" (block contains a FAIL above)", "").strip()
        if status == "FAIL" and name.startswith("FAIL "):
            name = name[5:]
        cls = ""
        if status != "PASS":
            cls = "machine" if MACHINE_CHECK.search(name) else "deterministic"
        checks.append({"status": status, "check": name, "detail": body, "class": cls})
    # de-duplicate a FAIL printed both by stdout and the final SystemExit message
    seen, uniq = set(), []
    for c in checks:
        key = (c["status"], c["detail"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    return p.returncode, uniq, p.stdout[-4000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--rerun", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verifier", type=Path, default=Path(__file__).resolve().parents[1] / "code/scripts/verify_reported_numbers.py")
    ap.add_argument("--src", type=Path, default=Path(__file__).resolve().parents[1] / "code/src")
    a = ap.parse_args()
    if not a.rerun.is_dir():
        print(f"rerun folder not found: {a.rerun}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)

    # 1) per-file comparison (read-only on both sides)
    file_rows, diff_rows = [], []
    for fz in sorted(a.frozen.rglob("*.json")):
        rel = fz.relative_to(a.frozen).as_posix()
        if rel.startswith(LEGACY_SKIP):
            continue
        rr = a.rerun / rel
        if not rr.exists():
            file_rows.append({"file": rel, "regenerated": "no", "compared": 0, "match": 0, "mismatch": 0,
                              "machine": 0, "identity": 0, "text": 0, "missing": 0})
            continue
        counts, rows = compare_file(fz, rr)
        file_rows.append({"file": rel, "regenerated": "yes", **{k: counts[k] for k in
                          ("compared", "match", "mismatch", "machine", "identity", "text", "missing")}})
        for k, va, vb, c in rows:
            diff_rows.append({"file": rel, "leaf": k, "frozen": va, "rerun": vb, "class": c})

    # 2) merged folder = frozen + regenerated files (the verifier needs the full set)
    merged = a.out / "merged_results"
    if merged.exists():
        shutil.rmtree(merged)
    shutil.copytree(a.frozen, merged)
    for rr in a.rerun.rglob("*"):
        if rr.is_file():
            dst = merged / rr.relative_to(a.rerun)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(rr, dst)

    # 3) every reported-number check, without stopping at the first failure
    rc, checks, tail = run_verifier(a.verifier, merged, a.src)

    with (a.out / "files.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "regenerated", "compared", "match", "mismatch", "machine", "identity", "text", "missing"])
        w.writeheader(); w.writerows(file_rows)
    with (a.out / "diffs.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "leaf", "frozen", "rerun", "class"])
        w.writeheader(); w.writerows(diff_rows)
    with (a.out / "checks.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["status", "check", "class", "detail"])
        w.writeheader(); w.writerows(checks)

    fails = [c for c in checks if c["status"] == "FAIL"]
    known = {n: (n in {c["check"] for c in fails}) for n in KNOWN_LINUX_FAILS}
    new_fails = [c for c in fails if c["check"] not in KNOWN_LINUX_FAILS]
    summary = {
        "verifier_returncode": rc,
        "checks_pass": sum(c["status"] == "PASS" for c in checks),
        "checks_fail": len(fails),
        "checks_suppressed": sum(c["status"] == "SUPPRESSED" for c in checks),
        "fail_deterministic": sum(c["class"] == "deterministic" for c in fails),
        "fail_machine": sum(c["class"] == "machine" for c in fails),
        "known_linux_fails_reproduced": known,
        "new_fails_not_seen_on_linux": [c["detail"] for c in new_fails],
        "files_regenerated": sum(r["regenerated"] == "yes" for r in file_rows),
        "files_not_regenerated": [r["file"] for r in file_rows if r["regenerated"] == "no"],
        "leaf_mismatch_total": sum(r["mismatch"] for r in file_rows),
        "leaf_machine_total": sum(r["machine"] for r in file_rows),
        "leaf_missing_total": sum(r["missing"] for r in file_rows),
        "leaf_identity_total": sum(r["identity"] for r in file_rows),
        "leaf_text_total": sum(r["text"] for r in file_rows),
    }
    (a.out / "compare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    L = []
    L.append("# Rerun comparison report (package results vs this rerun)\n")
    L.append(f"- Number checks: {summary['checks_pass']} passed, {summary['checks_fail']} failed "
             f"({summary['fail_deterministic']} deterministic, {summary['fail_machine']} machine-dependent), "
             f"{summary['checks_suppressed']} PASS lines suppressed inside failing blocks")
    L.append(f"- Result files regenerated: {summary['files_regenerated']}; not regenerated: {len(summary['files_not_regenerated'])}")
    L.append(f"- Value comparison: {summary['leaf_mismatch_total']} deterministic mismatches, {summary['leaf_machine_total']} machine-dependent differences, "
             f"{summary['leaf_identity_total']} contract-hash differences, {summary['leaf_text_total']} string differences, "
             f"{summary['leaf_missing_total']} values present on one side only\n")
    L.append("## Failing number checks\n")
    L.append("| Class | Check | Detail |\n|---|---|---|")
    for c in fails:
        L.append(f"| {'machine' if c['class']=='machine' else 'deterministic'} | {c['check']} | {c['detail'][:160]} |")
    if not fails:
        L.append("| - | none | - |")
    L.append("\n## Expected failures (none: zero deterministic failures expected)\n")
    for n, hit in known.items():
        L.append(f"- {'reproduced' if hit else 'passed this time'}: {n} ({KNOWN_LINUX_FAILS[n]})")
    if new_fails:
        L.append("\n**New failures not in the expected list**")
        for c in new_fails:
            L.append(f"- {c['detail'][:200]}")
    L.append("\n## Per-file summary\n")
    L.append("| File | Rerun | Compared | Match | Deterministic mismatch | Machine | Hash | String | Missing |\n|---|---|---|---|---|---|---|---|---|")
    for r in file_rows:
        L.append(f"| {r['file']} | {r['regenerated']} | {r['compared']} | {r['match']} | {r['mismatch']} | {r['machine']} | {r['identity']} | {r['text']} | {r['missing']} |")
    L.append("\n## Deterministic mismatch examples (up to 5 per file; all in diffs.csv)\n")
    by = {}
    for d in diff_rows:
        if d["class"] == "mismatch":
            by.setdefault(d["file"], []).append(d)
    for fname, ds in by.items():
        L.append(f"**{fname}**")
        for d in ds[:5]:
            L.append(f"- `{d['leaf']}`: {d['frozen']} → {d['rerun']}")
    L.append("\n'Missing' values usually mean the current code emits metrics that the package results do not contain. "
             "Check them in diffs.csv.")
    L.append("\nInterpretation: a deterministic mismatch means code and results disagree and the numbers must be regenerated; "
             "machine-dependent differences reflect the hardware and are reported with the measuring machine and repeat ranges.")
    (a.out / "compare_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
