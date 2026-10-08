# Stage1 encoder embedding figure

This eight-panel figure uses 20,000 synthetic paired RNA–ATAC cells. The
bundled `source_data.csv` contains the UMAP coordinates, true and predicted
phase, circular error, and posterior concentration used in every panel. The
renderer redraws the panels; it does not refit ClockVAE or recompute UMAP.
These high-dimensional encoder embeddings are descriptive and are not the
model's one-angle circular latent variable.

The frozen `checkpoint_figure.png`, `.svg`, and `.pdf` are retained unchanged.
Their source and SHA-256 values are listed in `figure_provenance.json`. Its
renderer hash records the original private snapshot; the relocated renderer
only changes the palette lookup path, and its current hash is retained in the internal relocation record. The renderer
checks the complete source and palette hashes and writes only to a
new output directory. It uses NumPy, pandas, Matplotlib, and Pillow. The
direct package versions from the tested environment are recorded in
`requirements.txt`; this is not a full environment lock or a clean-install
validation. The figure was checked locally with Python 3.11.4, NumPy 2.2.5,
pandas 2.2.2, Matplotlib 3.10.8, and Pillow 12.3.0.

From the repository root with the listed Python dependencies installed:

```powershell
python packages/clockvae/figures/embedding_story/render_embedding_story.py --output ../embedding_story_render
```

The command creates `visualization/` in that new directory, with PNG, SVG,
PDF, source data, figure manifest, visual QA, and a decision record. It
refuses an existing output directory. Font/backend versions can change file
metadata even when rendered pixels agree; compare the image and source data,
not only the PNG file hash. The local verification reproduced the frozen PNG
pixels exactly at 5640 × 1230 and 300 dpi with Matplotlib 3.10.8.

The author chose to retain these assets in the private GitHub candidate.
Manuscript placement and public release remain separate decisions.
