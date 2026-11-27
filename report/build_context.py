"""Builds AirAware_Wind_Warning_FULL_CONTEXT.md: one plain-text file with the whole story
(report/context_header.md), the latest result tables, and every source file in full,
so another chat can read the entire project from a single document.

Run from the project folder:  python report/build_context.py
"""
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "AirAware_Wind_Warning_FULL_CONTEXT.md"
RESULTS = ["evaluation.csv", "all_stations.csv", "wind_directions_summary.csv",
           "network_findings.csv", "network_evaluation.csv", "network_unseen_sensors.csv"]
CODE_ORDER = ["README.md", "config.py", "run.py"]


def code_files():
    py = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.py")
                if "__pycache__" not in p.parts and p.stat().st_size > 0)
    first = [f for f in CODE_ORDER if (ROOT / f).exists()]
    rest = [f for f in py if f not in first]
    templates = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "templates").glob("*.html"))
    return first + rest + templates + ["report/report.tex", "report/network.tex"]


def main():
    parts = [(ROOT / "report" / "context_header.md").read_text(encoding="utf-8"),
             f"\n_Generated {datetime.now():%d %b %Y %H:%M}._\n"]
    for name in RESULTS:
        path = ROOT / "results" / name
        if path.exists():
            table = pd.read_csv(path)
            parts.append(f"\n### results/{name}\n\n```\n{table.to_string(index=False)}\n```\n")
    parts.append("\n---\n\n## 9. Complete source code\n")
    for f in code_files():
        lang = {"py": "python", "md": "markdown", "html": "html", "tex": "latex"}.get(f.rsplit(".", 1)[-1], "")
        text = (ROOT / f).read_text(encoding="utf-8").replace("```", "ʼʼʼ")
        parts.append(f"\n### `{f}`\n\n```{lang}\n{text.rstrip()}\n```\n")
    OUT.write_text("".join(parts), encoding="utf-8")
    print(f"{OUT.name}: {OUT.stat().st_size / 1e3:.0f} kB, {len(code_files())} files included")


if __name__ == "__main__":
    main()
