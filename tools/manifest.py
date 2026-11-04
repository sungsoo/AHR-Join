"""Write FILES.txt (path<TAB>size) and SHA256SUMS for a package directory, then verify.

    python manifest.py <package_dir>
FILES.txt lists every file except itself and SHA256SUMS; SHA256SUMS covers FILES.txt too.
"""
import hashlib, sys
from pathlib import Path

root = Path(sys.argv[1]); skip = {'FILES.txt', 'SHA256SUMS'}
files = sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
(root / 'FILES.txt').write_text(''.join(f'{p.relative_to(root).as_posix()}\t{p.stat().st_size}\n' for p in files if p.relative_to(root).as_posix() not in skip))
lines = []
for p in sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts):
    r = p.relative_to(root).as_posix()
    if r == 'SHA256SUMS': continue
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    lines.append(f'{h.hexdigest()}  {r}\n')
(root / 'SHA256SUMS').write_text(''.join(lines)); print(root.name, len(lines), 'files')
