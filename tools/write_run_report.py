#!/usr/bin/env python3
"""Write runs/<id>/RUN_REPORT.md from the files the Mac kit produced (stages 00-07)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def jload(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def tsv(p: Path):
    if not p.exists():
        return []
    return [line.rstrip("\n").split("\t") for line in p.read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--paper-dir", type=Path, required=True)
    a = ap.parse_args()
    R = a.run_dir
    pre = jload(R / "preflight.json") or {}
    sysenv = jload(R / "results/system_env.json") or {}
    pyenv = jload(R / "env/python_env.json") or {}
    summ = jload(R / "report/compare_summary.json") or {}
    status = tsv(R / "status.tsv")
    steps = tsv(R / "steps.tsv")

    last = {}
    for row in status:
        if len(row) >= 3:
            last[row[0]] = row
    step_last = {}
    for row in steps:
        if len(row) >= 4:
            step_last[(row[0], row[1])] = row
    soft_fail = [k for k, v in step_last.items() if v[2] != "0"]
    done = lambda sid: (R / ".done" / sid).exists()
    def st(sid, name):
        rc = step_last.get((sid, name), [None, None, None])[2]
        return "not run" if rc is None else ("pass" if rc == "0" else f"fail (rc={rc})")

    names = {"00": "preflight", "01": "integrity/version", "02": "fonts", "03": "Python environment", "04": "shipped-state checks",
             "05": "public data", "06": "experiment rerun", "07": "comparison", "08": "report"}
    ver = (a.code_dir / "VERSION").read_text().strip() if (a.code_dir / "VERSION").exists() else "?"
    L = [f"# AHR-Join reproduction report, package {ver} ({R.name})\n"]
    ok_core = all(done(s) for s in ["00", "01", "02", "03", "04", "05", "06", "07"])
    expected = (summ.get("fail_deterministic") == 0 and summ.get("leaf_mismatch_total", 1) == 0)
    L.append("## 1. Verdict\n")
    if ok_core and not soft_fail and expected:
        L.append("- **Reproduced as expected.** Shipped-state checks (unit tests, result-number verification) passed, "
                 "and every deterministic value of the rerun equals the package results (workload hashes included). "
                 f"Machine-dependent failures: {summ.get('fail_machine', 0)}.")
    else:
        L.append("- **Needs attention.** Look first at stages not done, failures, and new failures below.")
    L.append(f"- Unit tests: {st('04','unit_tests')} / "
             f"result-number verification: {st('04','verify_frozen')} / "
             f"paper PDF build: {st('04','paper_pdf')} / paper check: {st('04','paper_check')} / "
             f"figure rebuild: {st('04','figures_rebuild')}")
    if summ:
        L.append(f"- Rerun number checks: {summ.get('checks_pass')} passed, {summ.get('checks_fail')} failed "
                 f"({summ.get('fail_deterministic')} deterministic, {summ.get('fail_machine')} machine-dependent)")
        if summ.get("new_fails_not_seen_on_linux"):
            L.append(f"- **{len(summ['new_fails_not_seen_on_linux'])} new failures** (section 5)")
        if summ.get("files_not_regenerated"):
            L.append(f"- Result files not regenerated: {', '.join(summ['files_not_regenerated'])}")
    pn = R / "report/paper_numbers.txt"
    if pn.exists():
        L.append("- Paper numbers vs this machine's results (timing excluded): " + pn.read_text().strip().splitlines()[-1])
    if soft_fail:
        L.append(f"- Steps recorded as failed: {', '.join(f'{s}/{n}' for s, n in soft_fail)}")

    L.append("\n## 2. Machine that ran the experiments\n")
    if sysenv:
        ram = sysenv.get("ram_bytes")
        L.append(f"- CPU: {sysenv.get('cpu')} ({sysenv.get('cpu_cores_logical')} logical cores), RAM: "
                 f"{round(ram/1024**3) if ram else '?'} GB, OS: {sysenv.get('os')} / macOS {sysenv.get('macos_version')}, "
                 f"Python {sysenv.get('python')}, PyTorch {sysenv.get('torch')} ({sysenv.get('device')})")
    if pyenv:
        L.append("- Pinned packages: " + ", ".join(f"{k} {v}" for k, v in pyenv.items()))
    env_tex = R / "env/env.tex"
    if env_tex.exists():
        L.append("- Environment macros for the paper: `env/env.tex` (written by sysinfo.py on this machine)")
    if pre.get("warnings"):
        L.append("- Preflight warnings: " + "; ".join(pre["warnings"]))

    L.append("\n## 3. Stage status\n")
    L.append("| Stage | Name | State | Last exit code | Last run (s) |\n|---|---|---|---|---|")
    for sid in ["00", "01", "02", "03", "04", "05", "06", "07", "08"]:
        row = last.get(sid)
        state = "done" if done(sid) else ("not done" if row else "not run")
        if sid == "08" and not done(sid):
            state = "done (this report)"
        L.append(f"| {sid} | {names[sid]} | {state} | {row[1] if row else '-'} | {row[2] if row else '-'} |")

    L.append("\n## 4. Step durations\n")
    L.append("| Stage | Step | Exit code | Seconds |\n|---|---|---|---|")
    total = 0
    for (sid, name), row in sorted(step_last.items()):
        L.append(f"| {sid} | {name} | {row[2]} | {row[3]} |")
        if sid == "06":
            total += int(row[3]) if row[3].isdigit() else 0
    L.append(f"\nExperiment rerun (stage 06) total: {total} s ({total/60:.1f} min)")

    L.append("\n## 5. Rerun comparison\n")
    cr = R / "report/compare_report.md"
    if cr.exists():
        body = cr.read_text().split("\n", 1)[1] if "\n" in cr.read_text() else cr.read_text()
        L.append(body.replace("\n## ", "\n### "))
    else:
        L.append("No comparison report; run stage 07 first.")

    L.append("\n## 6. Next steps\n")
    L.append("- A deterministic mismatch means cross-machine reproduction broke; check the stage-06 workload_digest log and report/diffs.csv first.")
    L.append("- Machine-dependent values (memory, throughput, per-thread throughput) are reported with the measuring machine and repeat ranges.")
    L.append(f"- `share-{R.name}.zip` collects this report, logs, and result files for sharing.")
    (R / "RUN_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print((R / "RUN_REPORT.md").read_text()[:3000])


if __name__ == "__main__":
    main()
