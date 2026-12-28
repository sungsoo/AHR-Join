"""Hashes that tie a stored result to the code: ``source_hash(__file__)`` covers the join engine and the scripts named."""
import hashlib
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "src/txagentrag/join"


def digest(files):
    h = hashlib.sha256()
    for f in sorted(files, key=lambda f: f.name):
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def source_hash(*scripts):
    return {"engine_sha256": digest(ENGINE.glob("*.py")), "scripts_sha256": {Path(s).name: digest([Path(s).resolve()]) for s in scripts}}


if __name__ == "__main__":
    print(source_hash()["engine_sha256"])
