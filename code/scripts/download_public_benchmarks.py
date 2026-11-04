#!/usr/bin/env python3
"""Download the exact public benchmark artifacts used by AHR-Join.

Raw datasets are intentionally not redistributed in the release. This script records source URLs
and verifies SHA-256 hashes observed for the artifact evaluation snapshot.
"""
from __future__ import annotations
import argparse, hashlib, urllib.request
from pathlib import Path

FILES = {
    "BindingDB_Kd.csv": (
        "https://github.com/AGI-FBHC/MINDG/raw/refs/heads/main/doc/dataset/BindingDB_Kd.csv",
        "cab88dd05a2d0aec348fb83e0411d549f0526baa5d8f077454d270bc7448c924",
    ),
    "DAVIS.csv": (
        "https://github.com/AGI-FBHC/MINDG/raw/refs/heads/main/doc/dataset/DAVIS.csv",
        "8c385c60cad7de2f7b929be3eaf8631c14e67185a0f0725e3e2e656732a0ae39",
    ),
    "wd50k100_train.txt": (
        "https://raw.githubusercontent.com/migalkin/StarE/master/data/clean/wd50k_100/statements/train.txt",
        "383a1c794128fde7c595b53cfdb7b4fd5a13924ad9347f6a06b106bd54abbc60",
    ),
    "wd50k100_valid.txt": (
        "https://raw.githubusercontent.com/migalkin/StarE/master/data/clean/wd50k_100/statements/valid.txt",
        "100a7acb06c79d1ed4c195f7f8973131feaeead30e07d5e08e901ab4c740727a",
    ),
    "wd50k100_test.txt": (
        "https://raw.githubusercontent.com/migalkin/StarE/master/data/clean/wd50k_100/statements/test.txt",
        "d27ee487fac4f53ba333562603cbd5866d40b876fb3b56e1c00ecb2f9490c565",
    ),
}

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20), b''): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',type=Path,default=Path('data/public')); ap.add_argument('--no-hash-fail',action='store_true')
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    for name,(url,want) in FILES.items():
        path=a.out/name
        if not path.exists():
            print(f'download {url} -> {path}')
            urllib.request.urlretrieve(url,path)
        got=sha256(path); ok=got==want
        print(f'{name}: sha256={got} expected={want} ok={ok}')
        if not ok and not a.no_hash_fail: raise SystemExit(f'hash mismatch: {name}')
if __name__=='__main__': main()
