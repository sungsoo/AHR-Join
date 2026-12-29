#!/usr/bin/env python3
"""python export_pairs.py WORK OUTPUT.npz   the 54,488 learned candidates of experiment 20 in the format of experiment 19 (ids, scores and labels only), so that everything about the two scores can be repeated without the two tables"""
import sys
from pathlib import Path

import numpy as np

import run_m_confirm as m

work, out = map(Path, sys.argv[1:3]); Q, C, _ = m.questions(work, "learned"); L = np.load(work / "links.npz")
np.savez_compressed(out, n0=Q["n0"], left=C["left"], residual=L["residual"], partner=Q["partner"], similarity=C["learned"], asked=Q["asked"], key_calls=0, exact_right=Q["exact_right"], exact_wrong=Q["exact_wrong"], jaccard=C["jaccard"], tfidf=C["tfidf"], trigram=C["trigram"]); print(out, len(Q["partner"]), "pairs")
