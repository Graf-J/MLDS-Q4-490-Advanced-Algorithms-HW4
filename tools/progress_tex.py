"""Render the package's printed BO progress table (stored in bo_main.json) as a 3-column LaTeX table."""
import json
import re
import sys

root = sys.argv[1]
d = json.load(open(f"{root}/checkpoints/bo_main.json", encoding="utf-8"))
raw = d["progress"]
rows = []
for line in raw.splitlines():
    is_new = "\x1b[35m" in line  # the package prints a new best in magenta
    clean = re.sub(r"\x1b\[\d+m", "", line)
    m = re.match(r"\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\w+)\s*\|", clean)
    if not m:
        continue
    cells = list(m.groups())
    r = " & ".join((r"\textbf{%s}" % c) if is_new else c for c in cells) + r" \\"
    if cells[0] == "8":
        r += r" \midrule"
    rows.append(r)
assert len(rows) == len(d["history"]["steps"]) == 47, len(rows)
cols = [rows[0:16], rows[16:32], rows[32:]]
parts = []
for c in cols:
    parts.append(r"\begin{tabular}[t]{@{}rlll@{}}" + "\n" + r"iter & target & log2\_B & activa... \\ \midrule" + "\n"
                 + "\n".join(c) + "\n" + r"\end{tabular}")
tex = r"{\fontsize{7.5}{8.6}\selectfont\ttfamily\setlength{\tabcolsep}{2.5pt}\renewcommand{\arraystretch}{0.9}" + "\n" + "\\hfill\n".join(parts) + "}\n"
open(f"{root}/report/sections/03_progress.tex", "w", encoding="utf-8").write(tex)
print(tex)
