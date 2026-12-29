#!/usr/bin/env python3
"""Check every locked plan against its hash:  python code/scripts/verify_plan_locks.py

Plans 7 and 11 to 22 hash the bytes of plan.toml. The other plans hash the parsed plan, written as JSON with sorted keys.
"""
import hashlib, json, sys, tomllib
from pathlib import Path

bad = 0
for lock in sorted((Path(__file__).resolve().parents[1] / "experiments").glob("*/plan.lock.json")):
    raw = (lock.parent / "plan.toml").read_bytes(); want = json.loads(lock.read_text())["sha256"]
    canon = json.dumps(tomllib.loads(raw.decode()), sort_keys=True, ensure_ascii=False).encode()
    kind = next((k for k, b in (("file", raw), ("parsed plan", canon)) if hashlib.sha256(b).hexdigest() == want), None)
    print(f"{lock.parent.name:12} {want[:12]} {'matches the ' + kind if kind else 'DIFFERS'}"); bad += kind is None
sys.exit(bool(bad))
