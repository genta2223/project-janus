#!/usr/bin/env python3
"""Deterministic Markdown-to-LaTeX & BibTeX generator for Project JANUS (Step 7B).

Reads:
  - paper_janus_g/manuscript_JANUS_G.md
  - paper_janus_i/manuscript_JANUS_I.md
Generates:
  - paper_janus_g/latex/main_JANUS_G.tex
  - paper_janus_g/latex/references_G.bib
  - paper_janus_i/latex/main_JANUS_I.tex
  - paper_janus_i/latex/references_I.bib

Zero Python `assert` statements (`require()` invariant under `python -O`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[BUILD_LATEX_FAIL] {msg}")


BIB_G = r"""@article{agarwal2021theory,
  author    = {Agarwal, Alekh and Kakade, Sham M. and Lee, Jason D. and Mahajan, Gaurav},
  title     = {On the Theory of Policy Gradient Methods: Optimality, Approximation, and Distribution Shift},
  journal   = {Journal of Machine Learning Research},
  volume    = {22},
  number    = {98},
  pages     = {1--76},
  year      = {2021},
  note      = {Preliminary version in \emph{COLT 2020}}
}

@inproceedings{balduzzi2018mechanics,
  author    = {Balduzzi, David and Racani{\`e}re, S{\'e}bastien and Martens, James and Foerster, Jakob and Tuyls, Karl and Graepel, Thore},
  title     = {The Mechanics of $n$-Player Differentiable Games},
  booktitle = {Proceedings of the 35th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {80},
  pages     = {354--363},
  year      = {2018}
}

@article{bauer1960norms,
  author    = {Bauer, Friedrich L. and Fike, Charles T.},
  title     = {Norms and Exclusion Theorems},
  journal   = {Numerische Mathematik},
  volume    = {2},
  number    = {1},
  pages     = {137--141},
  year      = {1960}
}

@article{cen2022fast,
  author    = {Cen, Shicong and Cheng, Chen and Chen, Yuxin and Wei, Yuting and Chi, Yuejie},
  title     = {Fast Global Convergence of Natural Policy Gradient Methods with Entropy Regularization},
  journal   = {Operations Research},
  volume    = {70},
  number    = {4},
  pages     = {2563--2578},
  year      = {2022}
}

@article{hofbauer2002global,
  author    = {Hofbauer, Josef and Sandholm, William H.},
  title     = {On the Global Convergence of Stochastic Fictitious Play},
  journal   = {Econometrica},
  volume    = {70},
  number    = {6},
  pages     = {2265--2294},
  year      = {2002}
}

@inproceedings{kakade2001natural,
  author    = {Kakade, Sham M.},
  title     = {A Natural Policy Gradient},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {14},
  pages     = {1531--1538},
  year      = {2001}
}

@book{kato1995perturbation,
  author    = {Kato, Tosio},
  title     = {Perturbation Theory for Linear Operators},
  series    = {Classics in Mathematics},
  publisher = {Springer-Verlag},
  address   = {Berlin},
  year      = {1995},
  note      = {Reprint of the 1980 second edition}
}

@article{letcher2019differentiable,
  author    = {Letcher, Alistair and Balduzzi, David and Racani{\`e}re, S{\'e}bastien and Martens, James and Foerster, Jakob and Tuyls, Karl and Graepel, Thore},
  title     = {Differentiable Game Mechanics},
  journal   = {Journal of Machine Learning Research},
  volume    = {20},
  number    = {84},
  pages     = {1--40},
  year      = {2019}
}

@inproceedings{li2021softmax,
  author    = {Li, Gen and Wei, Yuting and Chi, Yuejie and Gu, Yuantao and Chen, Yuxin},
  title     = {Softmax Policy Gradient Methods Can Take Exponential Time to Converge},
  booktitle = {Proceedings of the 34th Conference on Learning Theory (COLT)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {134},
  pages     = {3107--3110},
  year      = {2021}
}

@book{manski2003partial,
  author    = {Manski, Charles F.},
  title     = {Partial Identification of Probability Distributions},
  series    = {Springer Series in Statistics},
  publisher = {Springer-Verlag},
  address   = {New York},
  year      = {2003}
}

@article{mckelvey1995quantal,
  author    = {McKelvey, Richard D. and Palfrey, Thomas R.},
  title     = {Quantal Response Equilibria for Normal Form Games},
  journal   = {Games and Economic Behavior},
  volume    = {10},
  number    = {1},
  pages     = {6--38},
  year      = {1995}
}

@inproceedings{mei2020global,
  author    = {Mei, Jincheng and Xiao, Chenjun and Szepesv{\'a}ri, Csaba and Schuurmans, Dale},
  title     = {On the Global Convergence Rates of Softmax Policy Gradient Methods},
  booktitle = {Proceedings of the 37th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {119},
  pages     = {6820--6829},
  year      = {2020}
}

@article{mertikopoulos2016learning,
  author    = {Mertikopoulos, Panayotis and Sandholm, William H.},
  title     = {Learning in Games via Reinforcement and Regularization},
  journal   = {Mathematics of Operations Research},
  volume    = {41},
  number    = {4},
  pages     = {1297--1324},
  year      = {2016}
}

@book{trefethen2005spectra,
  author    = {Trefethen, Lloyd N. and Embree, Mark},
  title     = {Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators},
  publisher = {Princeton University Press},
  address   = {Princeton, NJ},
  year      = {2005}
}

@article{turocy2005dynamic,
  author    = {Turocy, Theodore L.},
  title     = {A Dynamic Homotopy Interpretation of the Logistic Quantal Response Equilibrium Correspondence},
  journal   = {Games and Economic Behavior},
  volume    = {51},
  number    = {2},
  pages     = {243--263},
  year      = {2005}
}
"""

BIB_I = r"""@inproceedings{baratin2021implicit,
  author    = {Baratin, Aristide and George, Thomas and Laurent, C{\'e}sar and Hjelm, R. Devon and Lajoie, Guillaume and Vincent, Pascal and Lacoste-Julien, Simon},
  title     = {Implicit Regularization via Neural Feature Alignment},
  booktitle = {Proceedings of the 24th International Conference on Artificial Intelligence and Statistics (AISTATS)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {130},
  pages     = {2269--2277},
  year      = {2021}
}

@article{canatar2021spectral,
  author    = {Canatar, Abdulkadir and Bordelon, Blake and Pehlevan, Cengiz},
  title     = {Spectral Bias and Task-Model Alignment Explain Generalization in Kernel Regression and Infinitely Wide Neural Networks},
  journal   = {Nature Communications},
  volume    = {12},
  pages     = {2914},
  year      = {2021}
}

@inproceedings{chizat2019lazy,
  author    = {Chizat, L{\'e}na{\"i}c and Oyallon, Edouard and Bach, Francis},
  title     = {On Lazy Training in Differentiable Programming},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  pages     = {2937--2947},
  year      = {2019}
}

@article{cortes2012algorithms,
  author    = {Cortes, Corinna and Mohri, Mehryar and Rostamizadeh, Afshin},
  title     = {Algorithms for Learning Kernels Based on Centered Alignment},
  journal   = {Journal of Machine Learning Research},
  volume    = {13},
  number    = {28},
  pages     = {795--828},
  year      = {2012}
}

@inproceedings{cristianini2001kernel,
  author    = {Cristianini, Nello and Shawe-Taylor, John and Elisseeff, Andr{\'e} and Kandola, Jaz},
  title     = {On Kernel-Target Alignment},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {14},
  pages     = {367--373},
  year      = {2001}
}

@inproceedings{fort2020deep,
  author    = {Fort, Stanislav and Dziugaite, Gintare Karolina and Paul, Mansheej and Kharaghani, Sepideh and Roy, Daniel M. and Ganguli, Surya},
  title     = {Deep Learning Versus Kernel Learning: An Empirical Study of Loss Landscape Geometry and the Time Evolution of the Neural Tangent Kernel},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  pages     = {5850--5861},
  year      = {2020}
}

@article{geiger2020disentangling,
  author    = {Geiger, Mario and Spigler, Stefano and Jacot, Arthur and Wyart, Matthieu},
  title     = {Disentangling Feature and Lazy Training in Deep Neural Networks},
  journal   = {Journal of Statistical Mechanics: Theory and Experiment},
  volume    = {2020},
  number    = {11},
  pages     = {113301},
  year      = {2020}
}

@inproceedings{jacot2018neural,
  author    = {Jacot, Arthur and Gabriel, Franck and Hongler, Cl{\'e}ment},
  title     = {Neural Tangent Kernel: Convergence and Generalization in Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  pages     = {8571--8580},
  year      = {2018}
}

@inproceedings{lee2019wide,
  author    = {Lee, Jaehoon and Xiao, Lechao and Schoenholz, Samuel S. and Bahri, Yasaman and Novak, Roman and Sohl-Dickstein, Jascha and Pennington, Jeffrey},
  title     = {Wide Neural Networks of Any Depth Evolve as Linear Models Under Gradient Descent},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  pages     = {8572--8583},
  year      = {2019}
}

@article{lovasz1979shannon,
  author    = {Lov{\'a}sz, L{\'a}szl{\'o}},
  title     = {On the Shannon Capacity of a Graph},
  journal   = {IEEE Transactions on Information Theory},
  volume    = {25},
  number    = {1},
  pages     = {1--7},
  year      = {1979}
}

@inproceedings{ortizjimenez2021linearized,
  author    = {Ortiz-Jim{\'e}nez, Guillermo and Moosavi-Dezfooli, Seyed-Mohsen and Frossard, Pascal},
  title     = {What Can Linearized Neural Networks Actually Say About Generalization?},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {34},
  pages     = {8998--9010},
  year      = {2021}
}

@book{rasmussen2006gaussian,
  author    = {Rasmussen, Carl Edward and Williams, Christopher K. I.},
  title     = {Gaussian Processes for Machine Learning},
  publisher = {MIT Press},
  address   = {Cambridge, MA},
  year      = {2006}
}

@article{shannon1956zero,
  author    = {Shannon, Claude E.},
  title     = {The Zero Error Capacity of a Noisy Channel},
  journal   = {IRE Transactions on Information Theory},
  volume    = {2},
  number    = {3},
  pages     = {8--19},
  year      = {1956}
}

@article{wolpert1996lack,
  author    = {Wolpert, David H.},
  title     = {The Lack of A Priori Distinctions Between Learning Algorithms},
  journal   = {Neural Computation},
  volume    = {8},
  number    = {7},
  pages     = {1341--1390},
  year      = {1996}
}

@inproceedings{woodworth2020kernel,
  author    = {Woodworth, Blake and Gunasekar, Suriya and Lee, Jason D. and Moroshko, Edward and Savarese, Pedro and Golan, Itay and Soudry, Daniel and Srebro, Nathan},
  title     = {Kernel and Rich Regimes in Overparametrized Models},
  booktitle = {Proceedings of the 33rd Conference on Learning Theory (COLT)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {125},
  pages     = {3635--3673},
  year      = {2020}
}
"""


# Exact parenthetical and textual citation replacements mapped to BibTeX keys
CITE_REPLACEMENTS_G: List[Tuple[str, str]] = [
    ("(Trefethen and Embree, 2005)", r"\citep{trefethen2005spectra}"),
    ("(cf. Trefethen and Embree, 2005)", r"\citep[cf.][]{trefethen2005spectra}"),
    ("(QRE; McKelvey and Palfrey, 1995; Hofbauer and Sandholm, 2002)", r"(QRE; \citealp{mckelvey1995quantal,hofbauer2002global})"),
    ("(Kakade, 2001)", r"\citep{kakade2001natural}"),
    ("Mei et al. (2020)", r"\citet{mei2020global}"),
    ("Agarwal et al. (2021)", r"\citet{agarwal2021theory}"),
    ("(cf. Agarwal et al., 2021)", r"\citep[cf.][]{agarwal2021theory}"),
    ("Li et al. (2021)", r"\citet{li2021softmax}"),
    ("Cen et al. (2022)", r"\citet{cen2022fast}"),
    ("Balduzzi et al. (2018)", r"\citet{balduzzi2018mechanics}"),
    ("Letcher et al. (2019)", r"\citet{letcher2019differentiable}"),
    ("(Hofbauer and Sandholm, 2002; Mertikopoulos and Sandholm, 2016)", r"\citep{hofbauer2002global,mertikopoulos2016learning}"),
    ("(Kato, 1995)", r"\citep{kato1995perturbation}"),
    ("(cf. Kato, 1995)", r"\citep[cf.][]{kato1995perturbation}"),
    ("(Manski, 2003)", r"\citep{manski2003partial}"),
    ("(McKelvey and Palfrey, 1995; Turocy, 2005)", r"\citep{mckelvey1995quantal,turocy2005dynamic}"),
    ("(Turocy, 2005)", r"\citep{turocy2005dynamic}"),
    ("Bauer--Fike theorem", r"Bauer--Fike theorem \citep{bauer1960norms}"),
    ("Bauer–Fike theorem", r"Bauer--Fike theorem \citep{bauer1960norms}"),
]

CITE_REPLACEMENTS_I: List[Tuple[str, str]] = [
    ("(Rasmussen and Williams, 2006; Canatar et al., 2021)", r"\citep{rasmussen2006gaussian,canatar2021spectral}"),
    ("(Shannon, 1956; Lovász, 1979)", r"\citep{shannon1956zero,lovasz1979shannon}"),
    ("; Wolpert, 1996)", r"; \citealp{wolpert1996lack})"),
    ("(Wolpert, 1996)", r"\citep{wolpert1996lack}"),
    ("(NTK; Jacot et al., 2018; Lee et al., 2019; Chizat et al., 2019)", r"(NTK; \citealp{jacot2018neural,lee2019wide,chizat2019lazy})"),
    ("(Woodworth et al., 2020; Geiger et al., 2020; Fort et al., 2020; Baratin et al., 2021)", r"\citep{woodworth2020kernel,geiger2020disentangling,fort2020deep,baratin2021implicit}"),
    ("(see also Woodworth et al., 2020; Geiger et al., 2020)", r"\citep[see also][]{woodworth2020kernel,geiger2020disentangling}"),
    ("; Cristianini et al., 2001; Cortes et al., 2012)", r"; \citealp{cristianini2001kernel,cortes2012algorithms})"),
    ("Chizat, Oyallon, and Bach (2019)", r"\citet{chizat2019lazy}"),
    ("following Chizat et al., 2019)", r"following \citealp{chizat2019lazy})"),
    ("following Chizat et al., 2019", r"following \citet{chizat2019lazy}"),
    ("following Chizat et al. (2019)", r"following \citet{chizat2019lazy}"),
    ("Following Chizat et al. (2019)", r"Following \citet{chizat2019lazy}"),
    ("(Chizat et al., 2019)", r"\citep{chizat2019lazy}"),
    ("(Rasmussen and Williams, 2006; Canatar, Bordelon, and Pehlevan, 2021)", r"\citep{rasmussen2006gaussian,canatar2021spectral}"),
    ("(Fort et al., 2020; Baratin et al., 2021; Ortiz-Jiménez et al., 2021)", r"\citep{fort2020deep,baratin2021implicit,ortizjimenez2021linearized}"),
]


UNICODE_TEXT_MAP: Dict[str, str] = {
    "—": "---",
    "–": "--",
    "−": "-",
    "’": "'",
    "‘": "`",
    "“": "``",
    "”": "''",
    "é": r"\'{e}",
    "è": r"\`{e}",
    "á": r"\'{a}",
    "ó": r"\'{o}",
    "ö": r"\"{o}",
    "ü": r"\"{u}",
    "ï": r"\"{i}",
    "í": r"\'{i}",
    "×": r"$\times$",
    "±": r"$\pm$",
    "→": r"$\to$",
    "←": r"$\leftarrow$",
    "↔": r"$\leftrightarrow$",
}


def sanitize_code_span(code: str) -> str:
    """Convert inline backtick code content into safe LaTeX \\code{...} or \\texttt{...}."""
    s = code
    # Replace arrows/comparators inside code spans with clean ASCII/math equivalents
    s = s.replace("->", r"$\to$").replace("—", "---").replace("–", "--").replace("−", "-")
    s = s.replace("±", r"$\pm$")
    out: List[str] = []
    for ch in s:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in ("_", "%", "&", "#"):
            out.append("\\" + ch)
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        else:
            out.append(ch)
    rendered = "".join(out)
    # Restore math escapes if we inserted $\to$ or $\pm$
    rendered = rendered.replace(r"$\textbackslash{}to$", r"$\to$").replace(r"$\textbackslash{}pm$", r"$\pm$")
    return rf"\texttt{{{rendered}}}"


def sanitize_math(math_body: str) -> str:
    """Normalize display/inline math tokens for clean pdflatex compilation."""
    m = math_body
    m = m.replace("−", "-")
    m = m.replace("–", "--")
    return m


def convert_inline_markdown(text: str, cite_map: List[Tuple[str, str]], strip_outer_italics: bool = False) -> str:
    """Convert inline Markdown (math, code spans, bold, italics, citations, escapes) to LaTeX."""
    s = text.strip()
    if strip_outer_italics and len(s) >= 2 and s.startswith("*") and s.endswith("*") and not s.startswith("**"):
        # Only strip outer single-* italics if there is no unescaped top-level * breaking it;
        # Safer: check if it wraps the entire theorem clause.
        inner = s[1:-1]
        if inner.count("**") * 2 == inner.count("*"):
            s = inner

    # 1. Extract code spans `...` and math spans $$...$$ / $...$ into placeholders
    placeholders: List[str] = []

    def stash(latex_fragment: str) -> str:
        idx = len(placeholders)
        placeholders.append(latex_fragment)
        return f"@@PH{idx}@@"

    # Display math $$...$$ inside a single line
    s = re.sub(
        r"\$\$(.+?)\$\$",
        lambda m: stash(r"\[" + sanitize_math(m.group(1)) + r"\]"),
        s,
        flags=re.DOTALL,
    )

    # Code spans `...`
    s = re.sub(
        r"`([^`]+)`",
        lambda m: stash(sanitize_code_span(m.group(1))),
        s,
    )

    # Inline math $...$
    s = re.sub(
        r"\$([^\$]+)\$",
        lambda m: stash("$" + sanitize_math(m.group(1)) + "$"),
        s,
    )

    # 2. Apply citation replacements on plain text (stash them so braces/backslashes aren't escaped)
    for src, dst in cite_map:
        if src in s:
            s = s.replace(src, stash(dst))

    # Bare URLs https://...
    s = re.sub(
        r"https://[A-Za-z0-9_./\-]+",
        lambda m: stash(rf"\url{{{m.group(0)}}}"),
        s,
    )

    # 3. Escape special LaTeX characters in plain prose (%, &, #, _, ^, ~)
    s = s.replace("%", r"\%").replace("&", r"\&").replace("#", r"\#").replace("_", r"\_")
    s = s.replace("^", r"\textasciicircum{}").replace("~", r"\textasciitilde{}")

    # 4. Unicode normalization in prose
    for u_src, u_dst in UNICODE_TEXT_MAP.items():
        s = s.replace(u_src, u_dst)

    # Fix double quotes "word" -> ``word''
    s = re.sub(r'"([^"]+)"', r"``\1''", s)

    # 5. Bold **...** and Italic *...*
    s = re.sub(r"\*\*(.+?)\*\*", lambda m: rf"\textbf{{{m.group(1)}}}", s)
    s = re.sub(r"\*([^\*]+?)\*", lambda m: rf"\emph{{{m.group(1)}}}", s)

    # 6. Restore placeholders (potentially nested if bold wrapped a placeholder)
    for _ in range(3):
        if "@@PH" not in s:
            break
        s = re.sub(r"@@PH(\d+)@@", lambda m: placeholders[int(m.group(1))], s)

    return s


def parse_theorem_header(first_line: str) -> Tuple[str, str, str, str]:
    """Parse `**Theorem G8 (Title).** rest` into (env_name, custom_num, opt_title, rest_of_line)."""
    m = re.match(
        r"^\*\*(Theorem|Proposition|Corollary|Lemma)\s+([A-Za-z0-9.]+)(?:\s*\((.+?)\))?\.\*\*\s*(.*)$",
        first_line.strip(),
    )
    require(m is not None, f"Unrecognized blockquote theorem header: {first_line}")
    kind, num_label, title_opt, rest = m.group(1), m.group(2), m.group(3) or "", m.group(4) or ""
    return kind, num_label, title_opt, rest


def render_blockquote_theorem(bq_lines: List[str], cite_map: List[Tuple[str, str]]) -> str:
    """Render a `> **Theorem ...**` Markdown blockquote as a custom-numbered amsthm environment."""
    stripped = [re.sub(r"^>\s?", "", ln) for ln in bq_lines]
    kind, num_label, title_opt, first_rest = parse_theorem_header(stripped[0])
    env_map = {
        "Theorem": "manualtheorem",
        "Proposition": "manualproposition",
        "Corollary": "manualcorollary",
        "Lemma": "manuallemma",
    }
    env = env_map[kind]
    body_lines = [first_rest] + stripped[1:]

    out_lines: List[str] = []
    if title_opt:
        title_tex = convert_inline_markdown(title_opt, cite_map)
        out_lines.append(rf"\begin{{{env}}}{{{num_label}}}[{{{title_tex}}}]")
    else:
        out_lines.append(rf"\begin{{{env}}}{{{num_label}}}")

    out_lines.extend(render_blocks(body_lines, cite_map, strip_clause_italics=True))
    out_lines.append(rf"\end{{{env}}}")
    return "\n".join(out_lines)


def split_markdown_table_row(raw_line: str) -> List[str]:
    """Split a Markdown pipe-table row on cell separators `|` while ignoring `\\|` and `|` inside `$...$` or `` `...` ``."""
    raw = raw_line.strip()
    if raw.startswith("|"):
        raw = raw[1:]
    if raw.endswith("|"):
        raw = raw[:-1]
    cells: List[str] = []
    buf: List[str] = []
    in_math = False
    in_code = False
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw):
            buf.append(ch)
            buf.append(raw[i + 1])
            i += 2
            continue
        if ch == "`" and not in_math:
            in_code = not in_code
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and not in_code:
            in_math = not in_math
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and not in_math and not in_code:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def extract_table_caption_and_body(
    table_lines: List[str], caption_line: Optional[str], cite_map: List[Tuple[str, str]], table_counter: List[int]
) -> str:
    """Convert a Markdown pipe table + optional `*Table X: ...*` caption into booktabs LaTeX."""
    rows: List[List[str]] = []
    align_spec: List[str] = []
    for idx, ln in enumerate(table_lines):
        cells = split_markdown_table_row(ln)
        if idx == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    align_spec.append("c")
                elif c.endswith(":"):
                    align_spec.append("r")
                else:
                    align_spec.append("l")
            continue
        rows.append(cells)

    ncols = len(rows[0])
    if len(align_spec) != ncols:
        align_spec = ["l"] + ["c"] * (ncols - 1)
    col_str = "".join(align_spec)

    table_counter[0] += 1
    cap_tex = ""
    label_tex = f"tab:auto_{table_counter[0]}"
    if caption_line:
        c_raw = caption_line.strip()
        if c_raw.startswith("*") and c_raw.endswith("*"):
            c_raw = c_raw[1:-1].strip()
        m_lbl = re.match(r"^Table\s+([A-Za-z0-9]+)\s*(?:Summary)?\s*:?\s*(.*)$", c_raw)
        if m_lbl:
            t_id = m_lbl.group(1)
            label_tex = f"tab:{t_id}"
            rest_cap = m_lbl.group(2).strip()
            if rest_cap.startswith("(") and rest_cap.endswith(")."):
                cap_tex = f"Table {t_id} Summary " + convert_inline_markdown(rest_cap, cite_map)
            else:
                cap_tex = f"({t_id}) " + convert_inline_markdown(rest_cap, cite_map)
        else:
            cap_tex = convert_inline_markdown(c_raw, cite_map)

    header_tex = " & ".join(convert_inline_markdown(c, cite_map) for c in rows[0]) + r" \\"
    body_tex_lines: List[str] = []
    for r in rows[1:]:
        # Pad or trim if needed
        padded = (r + [""] * ncols)[:ncols]
        if padded[0].replace("*", "").strip().lower() == "total":
            body_tex_lines.append(r"\midrule")
        body_tex_lines.append(" & ".join(convert_inline_markdown(c, cite_map) for c in padded) + r" \\")

    lines_out = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
    ]
    if cap_tex:
        lines_out.append(rf"\caption{{{cap_tex}}}")
    lines_out.append(rf"\label{{{label_tex}}}")
    lines_out.append(r"\resizebox{\textwidth}{!}{%")
    lines_out.append(rf"\begin{{tabular}}{{{col_str}}}")
    lines_out.append(r"\toprule")
    lines_out.append(header_tex)
    lines_out.append(r"\midrule")
    lines_out.extend(body_tex_lines)
    lines_out.append(r"\bottomrule")
    lines_out.append(r"\end{tabular}%")
    lines_out.append(r"}")
    lines_out.append(r"\end{table}")
    return "\n".join(lines_out)


def render_figure_line(line: str, cite_map: List[Tuple[str, str]]) -> str:
    """Convert `![Figure X: Caption](figures/foo.png)` into PDF `\\includegraphics` float."""
    m = re.match(r"^!\[([^\]]+)\]\(([^)]+)\)\s*$", line.strip())
    require(m is not None, f"Invalid figure markdown: {line}")
    alt_text, rel_path = m.group(1).strip(), m.group(2).strip()
    pdf_rel = "../" + re.sub(r"\.(png|svg)$", ".pdf", rel_path)

    m_id = re.match(r"^Figure\s+([A-Za-z0-9]+)\s*:\s*(.*)$", alt_text)
    if m_id:
        fig_id = m_id.group(1)
        cap_body = f"({fig_id}) " + convert_inline_markdown(m_id.group(2), cite_map)
        lbl = f"fig:{fig_id}"
    else:
        cap_body = convert_inline_markdown(alt_text, cite_map)
        lbl = "fig:auto"

    return "\n".join(
        [
            r"\begin{figure}[htbp]",
            r"\centering",
            rf"\includegraphics[width=0.96\textwidth]{{{pdf_rel}}}",
            rf"\caption{{{cap_body}}}",
            rf"\label{{{lbl}}}",
            r"\end{figure}",
        ]
    )


def render_list_block(list_lines: List[str], cite_map: List[Tuple[str, str]], strip_clause_italics: bool = False) -> str:
    """Render nested bullet (`- `) and numbered (`1. `) Markdown lists into itemize/enumerate."""
    parsed: List[Tuple[int, str, str]] = []
    for ln in list_lines:
        if not ln.strip():
            continue
        m_ul = re.match(r"^(\s*)-\s+(.*)$", ln)
        m_ol = re.match(r"^(\s*)\d+\.\s+(.*)$", ln)
        if m_ul:
            indent = len(m_ul.group(1))
            parsed.append((indent, "itemize", m_ul.group(2)))
        elif m_ol:
            indent = len(m_ol.group(1))
            parsed.append((indent, "enumerate", m_ol.group(2)))
        else:
            # Continuation line of previous list item
            require(len(parsed) > 0, f"Orphan list continuation: {ln}")
            prev_ind, prev_kind, prev_txt = parsed[-1]
            parsed[-1] = (prev_ind, prev_kind, prev_txt + " " + ln.strip())

    out: List[str] = []
    stack: List[Tuple[int, str]] = []

    for indent, kind, content in parsed:
        while stack and indent < stack[-1][0]:
            _, closed_kind = stack.pop()
            out.append(rf"\end{{{closed_kind}}}")
        if not stack or indent > stack[-1][0]:
            stack.append((indent, kind))
            out.append(rf"\begin{{{kind}}}")
        elif stack[-1][1] != kind:
            _, closed_kind = stack.pop()
            out.append(rf"\end{{{closed_kind}}}")
            stack.append((indent, kind))
            out.append(rf"\begin{{{kind}}}")

        item_tex = convert_inline_markdown(content, cite_map, strip_outer_italics=strip_clause_italics)
        out.append(rf"  \item {item_tex}")

    while stack:
        _, closed_kind = stack.pop()
        out.append(rf"\end{{{closed_kind}}}")

    return "\n".join(out)


def render_paragraph_or_proof(para_text: str, cite_map: List[Tuple[str, str]], strip_clause_italics: bool = False) -> str:
    """Convert a paragraph, detecting `*Proof.*` / `*Proof Sketch.*` / `**Remark 5.1 ...**`."""
    p = para_text.strip()
    if not p:
        return ""

    # Check if this paragraph is a Proof or Proof Sketch (possibly single-paragraph)
    m_pf = re.match(r"^\*(Proof(?:\s+Sketch)?)\.\*\s*(.*)$", p, flags=re.DOTALL)
    if m_pf:
        pf_title, pf_body = m_pf.group(1), m_pf.group(2).strip()
        has_qed = False
        if pf_body.endswith(r"$\square$"):
            pf_body = pf_body[: -len(r"$\square$")].strip()
            has_qed = True
        elif pf_body.endswith(r"\square$$"):
            pf_body = re.sub(r"\\qquad\s*\\square\$\$$", "$$", pf_body)
            pf_body = re.sub(r"\\square\$\$$", "$$", pf_body)
            has_qed = True
        body_tex = convert_inline_markdown(pf_body, cite_map)
        if has_qed:
            return rf"\begin{{proof}}[{pf_title}]" + "\n" + body_tex + "\n" + r"\end{proof}"
        else:
            # Multi-paragraph proof starts here; caller handles or we render header
            return rf"\noindent\textit{{{pf_title}.}} " + body_tex

    # Check Remark header
    m_rem = re.match(r"^\*\*Remark\s+([0-9.]+)\s*\((.+?)\)\.\*\*\s*(.*)$", p, flags=re.DOTALL)
    if m_rem:
        rem_num, rem_title, rem_body = m_rem.group(1), m_rem.group(2), m_rem.group(3)
        return (
            rf"\begin{{manualremark}}{{{rem_num}}}[{{{convert_inline_markdown(rem_title, cite_map)}}}]"
            + "\n"
            + convert_inline_markdown(rem_body, cite_map)
            + "\n"
            + r"\end{manualremark}"
        )

    # Standalone trailing QED inside a display equation or paragraph
    p_clean = p
    if p_clean.endswith(r"$\square$"):
        p_clean = p_clean[: -len(r"$\square$")].rstrip() + r" \hfill$\square$"

    return convert_inline_markdown(p_clean, cite_map, strip_outer_italics=strip_clause_italics)


def render_blocks(
    lines: List[str],
    cite_map: List[Tuple[str, str]],
    strip_clause_italics: bool = False,
) -> List[str]:
    """Parse a sequence of Markdown lines into LaTeX blocks."""
    out: List[str] = []
    i = 0
    n = len(lines)
    appendix_started = False
    table_counter = [0]

    while i < n:
        ln = lines[i]
        s = ln.strip()

        # Skip blank lines or horizontal rules
        if not s or s == "---":
            i += 1
            continue

        # Multi-line or single-line display math block $$ ... $$
        if s.startswith("$$"):
            if s.endswith("$$") and len(s) > 4:
                math_inner = s[2:-2].strip()
                has_sq = False
                if r"\square" in math_inner:
                    math_inner = re.sub(r"\\qquad\s*\\square", "", math_inner).replace(r"\square", "").strip()
                    has_sq = True
                out.append(
                    r"\["
                    + "\n"
                    + sanitize_math(math_inner)
                    + (r" \qquad \square" if has_sq else "")
                    + "\n"
                    + r"\]"
                )
                i += 1
                continue
            else:
                math_buf = [s[2:]]
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    math_buf.append(lines[i])
                    i += 1
                if i < n:
                    math_buf.append(lines[i].strip()[:-2])
                    i += 1
                math_inner = "\n".join(math_buf).strip()
                out.append(r"\[" + "\n" + sanitize_math(math_inner) + "\n" + r"\]")
                continue

        # Section / Subsection / Subsubsection headings
        m_sec = re.match(r"^(#{2,4})\s+(.*)$", s)
        if m_sec:
            hashes, raw_title = m_sec.group(1), m_sec.group(2).strip()
            if len(hashes) == 2:
                m_app = re.match(r"^Appendix\s+([A-Z])\.\s+(.*)$", raw_title)
                m_num = re.match(r"^\d+\.\s+(.*)$", raw_title)
                if m_app:
                    if not appendix_started:
                        out.append(r"\appendix")
                        appendix_started = True
                    out.append(rf"\section{{{convert_inline_markdown(m_app.group(2), cite_map)}}}")
                elif m_num:
                    out.append(rf"\section{{{convert_inline_markdown(m_num.group(1), cite_map)}}}")
                else:
                    out.append(rf"\section*{{{convert_inline_markdown(raw_title, cite_map)}}}")
            elif len(hashes) == 3:
                m_sub = re.match(r"^(?:[0-9]+\.[0-9]+|[A-Z]\.[0-9]+)\s+(.*)$", raw_title)
                if m_sub:
                    out.append(rf"\subsection{{{convert_inline_markdown(m_sub.group(1), cite_map)}}}")
                else:
                    out.append(rf"\subsection*{{{convert_inline_markdown(raw_title, cite_map)}}}")
            else:
                out.append(rf"\subsubsection*{{{convert_inline_markdown(raw_title, cite_map)}}}")
            i += 1
            continue

        # Figure line
        if s.startswith("!["):
            out.append(render_figure_line(s, cite_map))
            i += 1
            continue

        # Table block
        if s.startswith("|"):
            tbl_lines: List[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            # Look ahead for optional `*Table ...*` caption line
            j = i
            while j < n and not lines[j].strip():
                j += 1
            cap_ln: Optional[str] = None
            if j < n and re.match(r"^\*Table\s+[A-Za-z0-9]+", lines[j].strip()):
                cap_ln = lines[j].strip()
                i = j + 1
            out.append(extract_table_caption_and_body(tbl_lines, cap_ln, cite_map, table_counter))
            continue

        # Blockquote (Theorem / Proposition / Corollary / Central Thesis)
        if s.startswith(">"):
            bq_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(lines[i])
                i += 1
            first_clean = re.sub(r"^>\s?", "", bq_lines[0]).strip()
            if re.match(r"^\*\*(Theorem|Proposition|Corollary|Lemma)\s+", first_clean):
                out.append(render_blockquote_theorem(bq_lines, cite_map))
            else:
                inner = " ".join(re.sub(r"^>\s?", "", x).strip() for x in bq_lines)
                out.append(r"\begin{quote}" + "\n" + convert_inline_markdown(inner, cite_map) + "\n" + r"\end{quote}")
            continue

        # List block (`- ` or `1. `)
        if re.match(r"^\s*(?:-\s+|\d+\.\s+)", ln):
            list_buf: List[str] = []
            while i < n:
                cur = lines[i]
                cur_s = cur.strip()
                if not cur_s:
                    # Check if next non-empty line is an indented list continuation/sub-item
                    k = i + 1
                    while k < n and not lines[k].strip():
                        k += 1
                    if k < n and re.match(r"^\s+(?:-\s+|\d+\.\s+)", lines[k]):
                        i = k
                        continue
                    break
                if re.match(r"^\s*(?:-\s+|\d+\.\s+)", cur) or (list_buf and cur.startswith("  ") and not cur_s.startswith("$$")):
                    if cur_s.startswith("$$") and cur_s.endswith("$$") and len(cur_s) > 4:
                        # Inline display math inside a list item
                        list_buf.append("   " + cur_s)
                        i += 1
                        continue
                    list_buf.append(cur)
                    i += 1
                else:
                    break
            out.append(render_list_block(list_buf, cite_map, strip_clause_italics=strip_clause_italics))
            continue

        # Ordinary paragraph (accumulate until blank line or structural marker)
        para_buf = [s]
        i += 1
        while i < n:
            nxt = lines[i]
            nxt_s = nxt.strip()
            if (
                not nxt_s
                or nxt_s == "---"
                or nxt_s.startswith("#")
                or nxt_s.startswith("$$")
                or nxt_s.startswith("![")
                or nxt_s.startswith("|")
                or nxt_s.startswith(">")
                or re.match(r"^\s*(?:-\s+|\d+\.\s+)", nxt)
            ):
                break
            para_buf.append(nxt_s)
            i += 1
        para_joined = " ".join(para_buf)
        out.append(render_paragraph_or_proof(para_joined, cite_map, strip_clause_italics=strip_clause_italics))

    return out


def build_single_paper(
    md_path: Path,
    tex_out_path: Path,
    bib_out_path: Path,
    bib_content: str,
    bib_basename: str,
    cite_map: List[Tuple[str, str]],
) -> None:
    raw_lines = md_path.read_text(encoding="utf-8").splitlines()
    require(raw_lines[0].startswith("# "), f"Expected H1 title on line 1 of {md_path}")
    title_raw = raw_lines[0][2:].strip()

    # Locate Abstract and References
    abs_idx = -1
    sec1_idx = -1
    ref_idx = -1
    thesis_line = ""
    status_line = ""
    for idx, ln in enumerate(raw_lines):
        s = ln.strip()
        if s.startswith("**Manuscript Status**:"):
            status_line = s.split(":", 1)[1].strip()
        if s.startswith("> **Central Thesis**:"):
            thesis_line = re.sub(r"^>\s*", "", s)
        if s == "## Abstract":
            abs_idx = idx
        elif s.startswith("## 1. ") and sec1_idx < 0:
            sec1_idx = idx
        elif s == "## References":
            ref_idx = idx

    require(abs_idx > 0 and sec1_idx > abs_idx and ref_idx > sec1_idx, f"Section boundary parse error in {md_path}")

    abstract_lines = [ln for ln in raw_lines[abs_idx + 1 : sec1_idx] if ln.strip() != "---"]
    body_lines = raw_lines[sec1_idx:ref_idx]

    title_tex = convert_inline_markdown(title_raw, cite_map)
    status_tex = convert_inline_markdown(status_line, cite_map)
    thesis_tex = convert_inline_markdown(thesis_line, cite_map)
    abstract_tex = "\n\n".join(render_blocks(abstract_lines, cite_map))
    body_tex = "\n\n".join(render_blocks(body_lines, cite_map))

    preamble = rf"""\documentclass[11pt]{{article}}

\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{natbib}}
\usepackage{{xurl}}
\usepackage{{hyperref}}

\hypersetup{{
  colorlinks=true,
  linkcolor=blue!70!black,
  citecolor=blue!70!black,
  urlcolor=blue!70!black
}}

\setlength{{\emergencystretch}}{{1.5em}}

% Standard and custom-numbered theorem environments matching Frozen Claim Ledger IDs
\newtheorem{{theorem}}{{Theorem}}[section]
\newtheorem{{proposition}}[theorem]{{Proposition}}
\newtheorem{{corollary}}[theorem]{{Corollary}}
\newtheorem{{lemma}}[theorem]{{Lemma}}
\theoremstyle{{definition}}
\newtheorem{{definition}}[theorem]{{Definition}}
\newtheorem{{remark}}[theorem]{{Remark}}

\theoremstyle{{plain}}
\newtheorem{{innermanualtheorem}}{{Theorem}}
\newenvironment{{manualtheorem}}[1]{{\renewcommand\theinnermanualtheorem{{#1}}\innermanualtheorem}}{{\endinnermanualtheorem}}

\newtheorem{{innermanualproposition}}{{Proposition}}
\newenvironment{{manualproposition}}[1]{{\renewcommand\theinnermanualproposition{{#1}}\innermanualproposition}}{{\endinnermanualproposition}}

\newtheorem{{innermanualcorollary}}{{Corollary}}
\newenvironment{{manualcorollary}}[1]{{\renewcommand\theinnermanualcorollary{{#1}}\innermanualcorollary}}{{\endinnermanualcorollary}}

\newtheorem{{innermanuallemma}}{{Lemma}}
\newenvironment{{manuallemma}}[1]{{\renewcommand\theinnermanuallemma{{#1}}\innermanuallemma}}{{\endinnermanuallemma}}

\theoremstyle{{definition}}
\newtheorem{{innermanualremark}}{{Remark}}
\newenvironment{{manualremark}}[1]{{\renewcommand\theinnermanualremark{{#1}}\innermanualremark}}{{\endinnermanualremark}}

\title{{\textbf{{{title_tex}}}}}
\author{{Genta Sakaguchi\\
\small Independent Researcher\\
\small Repository: \url{{https://github.com/genta2223/project-janus}}}}
\date{{Preprint --- Audit Status: {status_tex}}}

\begin{{document}}

\maketitle

\begin{{quote}}
\small {thesis_tex}
\end{{quote}}

\begin{{abstract}}
{abstract_tex}
\end{{abstract}}

{body_tex}

\bibliographystyle{{plainnat}}
\bibliography{{{bib_basename}}}

\end{{document}}
"""

    tex_out_path.parent.mkdir(parents=True, exist_ok=True)
    tex_out_path.write_text(preamble, encoding="utf-8")
    bib_out_path.write_text(bib_content.lstrip(), encoding="utf-8")
    print(f"[OK] Generated {tex_out_path} ({tex_out_path.stat().st_size:,} bytes) and {bib_out_path} ({bib_out_path.stat().st_size:,} bytes)")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    build_single_paper(
        md_path=repo_root / "paper_janus_g" / "manuscript_JANUS_G.md",
        tex_out_path=repo_root / "paper_janus_g" / "latex" / "main_JANUS_G.tex",
        bib_out_path=repo_root / "paper_janus_g" / "latex" / "references_G.bib",
        bib_content=BIB_G,
        bib_basename="references_G",
        cite_map=CITE_REPLACEMENTS_G,
    )
    build_single_paper(
        md_path=repo_root / "paper_janus_i" / "manuscript_JANUS_I.md",
        tex_out_path=repo_root / "paper_janus_i" / "latex" / "main_JANUS_I.tex",
        bib_out_path=repo_root / "paper_janus_i" / "latex" / "references_I.bib",
        bib_content=BIB_I,
        bib_basename="references_I",
        cite_map=CITE_REPLACEMENTS_I,
    )


if __name__ == "__main__":
    main()
