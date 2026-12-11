#!/usr/bin/env python3
"""Package arXiv-ready flat .tar.gz source bundles for Paper JANUS-G and Paper JANUS-I.

Outputs:
  - dist/JANUS_G_arxiv.tar.gz
  - dist/JANUS_I_arxiv.tar.gz

Features:
  - Rewrites `../figures/<name>.pdf` in `main_JANUS_*.tex` to flat `<name>.pdf` (no parent `..` traversal,
    conforming strictly to arXiv's flat top-level submission layout).
  - Bundles `main_JANUS_*.tex`, `references_*.bib`, optional precompiled `main_JANUS_*.bbl` (when run after
    BibTeX in CI so arXiv's AutoTeX has both `.bib` and `.bbl`), `00README.XXX` (`nohypertex` / top-level
    pdflatex target declaration), and every referenced `figures/*.pdf` verified on disk.
  - Zero Python `assert` statements (`require()` invariant under `python -O`).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import re
import tarfile
from pathlib import Path
from typing import List, Tuple


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[ARXIV_BUNDLE_FAIL] {msg}")


def add_bytes_to_tar(tf: tarfile.TarFile, arcname: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(payload)
    info.mtime = 1765458000  # deterministic timestamp
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    tf.addfile(info, io.BytesIO(payload))


def package_single_arxiv_bundle(
    tex_path: Path,
    bib_path: Path,
    out_tar_gz: Path,
    require_bbl: bool = False,
) -> Tuple[int, str, List[str]]:
    require(tex_path.exists(), f"Missing TeX source: {tex_path}")
    require(bib_path.exists(), f"Missing BibTeX source: {bib_path}")

    raw_tex = tex_path.read_text(encoding="utf-8")

    # Discover all \includegraphics paths and rewrite ../figures/foo.pdf -> foo.pdf (flat root)
    fig_refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", raw_tex)
    require(len(fig_refs) > 0, f"No \\includegraphics figures found in {tex_path}")

    flat_tex = raw_tex
    resolved_figs: List[Tuple[str, Path]] = []
    seen_arcnames = set()

    for ref in fig_refs:
        src_fig = (tex_path.parent / ref).resolve()
        require(src_fig.exists(), f"Referenced figure does not exist: {ref} -> {src_fig}")
        flat_name = src_fig.name
        require(not flat_name.startswith(".."), f"Invalid figure filename: {flat_name}")
        flat_tex = flat_tex.replace(f"{{{ref}}}", f"{{{flat_name}}}")
        if flat_name not in seen_arcnames:
            seen_arcnames.add(flat_name)
            resolved_figs.append((flat_name, src_fig))

    # Verify zero remaining `../` parent-directory references in rewritten TeX
    require("../" not in flat_tex, f"Parent path '../' still present in flattened {tex_path.name}")

    bbl_path = tex_path.with_suffix(".bbl")
    if require_bbl:
        require(bbl_path.exists() and bbl_path.stat().st_size > 0, f"Required .bbl missing: {bbl_path}")

    readme_xxx = f"{tex_path.name} toplevel\n".encode("utf-8")

    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    bundled_members: List[str] = []

    raw_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_buf, mtime=1765458000) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            add_bytes_to_tar(tf, "00README.XXX", readme_xxx)
            bundled_members.append("00README.XXX")

            add_bytes_to_tar(tf, tex_path.name, flat_tex.encode("utf-8"))
            bundled_members.append(tex_path.name)

            add_bytes_to_tar(tf, bib_path.name, bib_path.read_bytes())
            bundled_members.append(bib_path.name)

            if bbl_path.exists() and bbl_path.stat().st_size > 0:
                add_bytes_to_tar(tf, bbl_path.name, bbl_path.read_bytes())
                bundled_members.append(bbl_path.name)

            for flat_name, src_fig in resolved_figs:
                add_bytes_to_tar(tf, flat_name, src_fig.read_bytes())
                bundled_members.append(flat_name)

    archive_bytes = raw_buf.getvalue()
    out_tar_gz.write_bytes(archive_bytes)
    sha256_hex = hashlib.sha256(archive_bytes).hexdigest()

    # Round-trip integrity verification of the generated .tar.gz
    with tarfile.open(out_tar_gz, mode="r:gz") as check_tf:
        names = check_tf.getnames()
        require(names == bundled_members, f"Archive member mismatch in {out_tar_gz}: {names} != {bundled_members}")
        for nm in names:
            require(not nm.startswith("/") and ".." not in nm, f"Unsafe archive path in {out_tar_gz}: {nm}")

    return len(archive_bytes), sha256_hex, bundled_members


def main() -> None:
    parser = argparse.ArgumentParser(description="Package arXiv flat .tar.gz bundles for JANUS-G and JANUS-I.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="dist",
        help="Output directory relative to repository root (default: dist)",
    )
    parser.add_argument(
        "--require-bbl",
        action="store_true",
        help="Require compiled .bbl files to be present alongside .tex (recommended in TeX Live CI).",
    )
    args, _ = parser.parse_known_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir

    specs = [
        (
            repo_root / "paper_janus_g" / "latex" / "main_JANUS_G.tex",
            repo_root / "paper_janus_g" / "latex" / "references_G.bib",
            out_dir / "JANUS_G_arxiv.tar.gz",
        ),
        (
            repo_root / "paper_janus_i" / "latex" / "main_JANUS_I.tex",
            repo_root / "paper_janus_i" / "latex" / "references_I.bib",
            out_dir / "JANUS_I_arxiv.tar.gz",
        ),
    ]

    for tex_p, bib_p, tar_p in specs:
        size_b, sha_h, members = package_single_arxiv_bundle(
            tex_path=tex_p,
            bib_path=bib_p,
            out_tar_gz=tar_p,
            require_bbl=args.require_bbl,
        )
        print(f"[OK] {tar_p} ({size_b:,} bytes, sha256={sha_h[:16]}..., {len(members)} files: {members})")


if __name__ == "__main__":
    main()
