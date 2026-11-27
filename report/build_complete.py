"""Builds the complete document: the Hijjawi report, the network model report, then all the code.

Run from the project folder:  python report/build_complete.py
Writes AirAware_Wind_Warning_Complete.pdf in the project folder.
Needs report/report.pdf and report/network.pdf (pdflatex report.tex / network.tex) and pdflatex on the PATH.
Also copies network.pdf to AirAware_Network_Model.pdf in the project folder.
"""
import shutil
import subprocess
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "report" / "_code"
FILES = (["README.md", "config.py", "run.py"]
         + sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "airaware_ml").rglob("*.py")
                  if p.stat().st_size > 0)
         + ["report/make_figures.py", "report/station_maps.py", "report/wind_direction_figures.py",
            "report/network_figures.py", "report/build_complete.py", "report/build_context.py"])
# characters the code printer cannot draw are simplified in the printed copy only
SIMPLE = {"─": "-", "—": "--", "–": "-", "µ": "u", "³": "3", "┘": "+", "©": "(c)"}

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[sc]{mathpazo}
\renewcommand{\ttdefault}{pcr}
\usepackage[a4paper,margin=2.2cm,top=2.2cm,bottom=2.4cm]{geometry}
\usepackage{listings,xcolor,fancyhdr,titlesec}
\titleformat{\section}{\normalfont\large\bfseries}{}{0em}{}[\vspace{2pt}\titlerule]
\titleformat{\subsection}{\normalfont\normalsize\bfseries\ttfamily}{}{0em}{}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\itshape Local pollution warning at Hijjawi, Nablus --- source code}
\fancyhead[R]{\small AirAware}\fancyfoot[C]{\small A--\thepage}
\lstset{basicstyle=\ttfamily\scriptsize,columns=fullflexible,keepspaces=true,breaklines=true,
  breakatwhitespace=false,showstringspaces=false,frame=lines,framerule=0.4pt,numbers=left,
  numberstyle=\tiny\color{gray},xleftmargin=2em,commentstyle=\itshape\color{black!60},
  keywordstyle=\bfseries,language=Python,upquote=true}
\begin{document}
\section*{Appendix: source code}
This appendix lists every Python file of the project, in the order of the layers described in the README:
settings (\texttt{config.py}), the entry point (\texttt{run.py}), services that talk to outside systems,
core data preparation, the model and its scoring, the pipelines, and the scripts that draw the figures.
Run \texttt{python run.py fetch}, then \texttt{evaluate}, \texttt{forecast-test}, \texttt{all-stations},
\texttt{train} and \texttt{warn} for the Hijjawi model, and \texttt{network-patterns}, \texttt{network-evaluate},
\texttt{network-train} and \texttt{network-warn} for the network model. In this printed copy a few drawing characters in comments are simplified.
"""


def main():
    WORK.mkdir(exist_ok=True)
    parts = [PREAMBLE]
    for i, name in enumerate(FILES):
        text = (ROOT / name).read_text(encoding="utf-8")
        for a, b in SIMPLE.items():
            text = text.replace(a, b)
        copy = WORK / f"f{i:02d}.txt"
        copy.write_text(text, encoding="ascii", errors="replace")
        style = ",language={}" if name.endswith(".md") else ""
        parts.append(rf"\subsection*{{{name.replace('_', r'\_')}}}" + "\n"
                     + rf"\lstinputlisting[{style.lstrip(',')}]{{{copy.name}}}" + "\n")
    parts.append(r"\end{document}")
    (WORK / "code.tex").write_text("\n".join(parts), encoding="utf-8")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "code.tex"],
                       cwd=WORK, capture_output=True, timeout=600, check=True)

    out = pymupdf.open()
    out.insert_pdf(pymupdf.open(ROOT / "report" / "report.pdf"))
    out.insert_pdf(pymupdf.open(ROOT / "report" / "network.pdf"))
    shutil.copy(ROOT / "report" / "network.pdf", ROOT / "AirAware_Network_Model.pdf")
    out.insert_pdf(pymupdf.open(WORK / "code.pdf"))
    target = ROOT / "AirAware_Wind_Warning_Complete.pdf"
    out.save(target)
    print(f"{target.name}: {out.page_count} pages ({len(FILES)} code files)")
    shutil.rmtree(WORK)


if __name__ == "__main__":
    main()
