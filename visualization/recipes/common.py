"""Shared style and export functions. All paths are relative to the unpacked folder."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "palette.json").read_text(encoding="utf-8"))
METHODS = json.loads((ROOT / "benchmark_method_display_order_v2.json").read_text(encoding="utf-8"))["methods"]


def ordered(names):
    labels = list(dict.fromkeys(names))
    return ([name for name in METHODS if name in labels] +
            [name for name in labels if name not in METHODS])


@contextmanager
def style():
    with mpl.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 10, "axes.linewidth": .8,
        "axes.edgecolor": "#384A58", "text.color": "#192B3A",
        "axes.labelcolor": "#192B3A",
        "legend.fontsize": 9, "legend.frameon": False,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "savefig.transparent": False
    }):
        yield


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1048576), b""):
            sha.update(part)
    return sha.hexdigest()


def save(fig, out, input_path):
    """Write a figure with per-file checksums, without copying the input observations."""
    prefix = Path(out)
    inp = Path(input_path)
    prefix.parent.mkdir(exist_ok=True, parents=True)
    paths = [Path(str(prefix) + "." + ext) for ext in ["svg", "png", "pdf", "json"]]
    if any(p.resolve() == inp.resolve() or p.exists() for p in paths):
        raise FileExistsError("Choose a new output prefix to protect existing files.")
    metadata = {
        "table": inp.name, "input_sha256": digest(inp),
        "recipe": Path(sys.argv[0]).name, "mode": sys.argv[1] if len(sys.argv)>1 else None,
        "options": sys.argv[4:], "palette_version": P["palette_version"],
        "versions": {"python": sys.version.split()[0], "matplotlib": mpl.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "source_sha256": {p.name: digest(p) for p in
                          sorted((ROOT / "recipes").glob("*.py")) + sorted(ROOT.glob("*.json"))},
        "white_background": True, "png_dpi": 300, "files": {}
    }
    try:
        for path in paths[:-1]:
            fig.savefig(path, facecolor="white", transparent=False, dpi=300,
                        bbox_inches="tight", pad_inches=0.12)
            metadata["files"][path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
        paths[-1].write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        plt.close(fig)
