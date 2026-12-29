"""A count for the description of the movies (after the verdict of experiment 20).

    python count_titles.py SOURCE OUTPUT.json          SOURCE: the folder with imdb.csv as downloaded
"""
import json, sys
from pathlib import Path

rows = (Path(sys.argv[1]) / "imdb.csv").read_text(encoding="utf-8").split("\n"); head = rows[0].split("|"); rows = [r.split("|") for r in rows[1:] if r]; k = head.index("title")
out = {"queries": len(rows), "without a title": sum(not r[k].strip() for r in rows)}; Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n"); print(out)
