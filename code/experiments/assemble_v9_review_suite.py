from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

SECTIONS = (
    'proxy_and_er','noisy_oracle','anytime_calibration','canonicalization_conflicts',
    'natural_target_drift','dbms_concurrency','official_baseline_registry',
)

def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--parts-dir', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--bindingdb-data', type=Path)
    args=ap.parse_args()
    payload={'version':'v9','seed':args.seed}
    if args.bindingdb_data is not None:
        h=hashlib.sha256()
        with args.bindingdb_data.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        payload['bindingdb_input']={'name':args.bindingdb_data.name,'sha256':h.hexdigest(),'bytes':args.bindingdb_data.stat().st_size}
    missing=[]
    for section in SECTIONS:
        p=args.parts_dir/f'{section}.json'
        if not p.exists(): missing.append(str(p)); continue
        payload[section]=json.loads(p.read_text(encoding='utf-8'))
    if missing:
        raise FileNotFoundError('missing v9 result parts: '+', '.join(missing))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2,sort_keys=True),encoding='utf-8')
    print(f'assembled {len(SECTIONS)} sections -> {args.output}')

if __name__=='__main__':
    main()
