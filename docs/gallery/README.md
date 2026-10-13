# Gallery

We use this gallery to introduce selected ChronoRegNet outputs. These are
recorded figures, not outputs of the eight-cell Quick start. We distinguish
figures that readers can redraw from bundled tables from liver previews whose
complete inputs and plotting route are not yet available here.

## ClockVAE encoder states

[<img src="embedding_story/checkpoint_figure.png" alt="RNA, ATAC and joint encoder embeddings and phase diagnostics" width="900">](embedding_story/README.md)

We inspect the RNA, ATAC, and joint encoder representations of paired synthetic
cells alongside phase diagnostics. The eight panels use recorded UMAP
coordinates of high-dimensional states. They do not depict ClockVAE's
one-angle circular latent variable. We provide the
[source table and renderer](embedding_story/README.md) for a plotting-only redraw.

## Hep.PV TF regulatory-activity programs

[<img src="liver/hep_pv_tf_programs.png" alt="Hep.PV light- and dark-dominant TF regulatory-activity programs" width="900">](liver/README.md)

We show the selected Hep.PV light- and dark-dominant TF programs across
ClockVAE-predicted phase. The figure displays regulatory-activity curves,
dominant phase, mode contrast, and program strength. It does not establish
independent single-cell phase ground truth.

## Hep.PV regulatory dynamics

[<img src="liver/hep_pv_regulatory_dynamics.png" alt="Hep.PV TF expression, regulatory activity and dynamic edge strength" width="900">](liver/README.md)

We compare TF expression with inferred regulatory activity and display
selected phase-dependent regulatory edges in Hep.PV. The heatmap is a
row-scaled view of selected signed edge-strength profiles, not an absolute
comparison of edge magnitudes. See the [liver figure notes](liver/README.md)
for the evidence and availability boundary.

Benchmark figures remain available in the [phase-inference figure archive](../../benchmarks/phase_inference/figures/README.md)
and [GRN-inference figure archive](../../benchmarks/grn_inference/figures/README.md),
outside this gallery.
