"""Convert an editable SVG to PDF and a white-background 300 dpi PNG."""
from pathlib import Path
import sys
import fitz

path=Path(sys.argv[1])
with fitz.open(path) as svg, fitz.open("pdf",svg.convert_to_pdf()) as pdf:
    pdf.save(path.with_suffix(".pdf"))
    pdf[0].get_pixmap(dpi=300,alpha=False).save(path.with_suffix(".png"))
