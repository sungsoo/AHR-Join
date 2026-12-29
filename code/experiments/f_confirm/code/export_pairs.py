"""python export_pairs.py WORK21 OUTPUT.npz   all candidates of the movies with a similarity by fields of at least .4 (ids, similarity and label only), so that one cut and the published methods can be repeated without the two tables"""
import sys
from pathlib import Path

import numpy as np

import run_f_confirm as f

work, out = map(Path, sys.argv[1:3]); Q, C, _ = f.m.questions(work / "all", "fields4"); L = np.load(work / "all/links.npz"); link = L["link"][:, 0]
np.savez_compressed(out, n0=Q["n0"].astype(np.int16), left=C["left"], residual=L["residual"].astype(np.int32), similarity=C["fields4"], partner=Q["partner"], queries=len(link), exact_right=Q["exact_right"], exact_wrong=Q["exact_wrong"]); print(len(Q["partner"]), "pairs", int(Q["partner"].sum()), "partners")
