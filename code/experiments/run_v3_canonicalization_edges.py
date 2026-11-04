from __future__ import annotations
import argparse,json
from pathlib import Path
from txagentrag.join import CanonicalizationPolicy,MoleculeCanonicalizer

CASES=[
    ('salt_acetate','CC(=O)O','CC(=O)[O-].[Na+]'),
    ('tautomer_2_hydroxypyridine','Oc1ccccn1','O=c1cccc[nH]1'),
    ('stereo_alanine','C[C@H](N)C(=O)O','C[C@@H](N)C(=O)O'),
    ('mixture_ethanol_water','CCO','CCO.O'),
]
POLICIES={
    'conservative_default':CanonicalizationPolicy(),
    'neutralize':CanonicalizationPolicy(neutralize=True),
    'tautomer_aware':CanonicalizationPolicy(canonicalize_tautomer=True),
    'neutralize_tautomer':CanonicalizationPolicy(neutralize=True,canonicalize_tautomer=True),
    'stereo_insensitive':CanonicalizationPolicy(preserve_stereo=False),
    'reject_multifragment':CanonicalizationPolicy(fragment_policy='reject_multifragment'),
}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    rows=[]
    for cname,a,b in CASES:
        for pname,policy in POLICIES.items():
            c=MoleculeCanonicalizer(policy=policy);ca=c.canonicalize(a);cb=c.canonicalize(b)
            rows.append({'case':cname,'policy':pname,'policy_label':policy.label,
                         'left_canonical':ca.canonical_smiles,'right_canonical':cb.canonical_smiles,
                         'left_warning':ca.warning,'right_warning':cb.warning,
                         'same_inchikey':bool(ca.inchikey and cb.inchikey and ca.inchikey==cb.inchikey),
                         'left_fragments':ca.n_fragments,'right_fragments':cb.n_fragments})
    out={'rows':rows,'interpretation':{'default':'largest fragment + charge/tautomer preservation + stereochemistry preservation',
        'safety':'tautomer canonicalization is skipped for assigned stereocenters; reject_multifragment provides a fail-closed mixture policy.'}}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
