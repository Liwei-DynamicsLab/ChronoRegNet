# Tutorials

We start with a small input and then introduce the interfaces used for full analyses.

| Tutorial | Input | Result |
| --- | --- | --- |
| [Quick start](../quickstart.md) | Small example fixture | A bounded execution check |
| [ClockVAE phase inference](phase_inference.md) | Aligned RNA and gene activity with metadata | Phase, concentration and latent summaries |
| [Pooling and candidate support](pooling_and_skeleton.md) | Inferred phase, raw counts and candidate resources | Pooled observations and a candidate skeleton |
| [Continuous network inference](grn_inference.md) | Registered network inputs | Periodic TF–target weight functions |
| [Visualization](visualization.md) | Recorded outputs or source tables | Inspectable figures and source records |
| [Paper reproduction](../../reproduce/README.md) | The selected data and environments | Manuscript-specific analyses |

![ChronoRegNet workflow](../images/figure_1_workflow.png)

The workflow figure shows the scientific order. The input contracts and task manifests supply the exact file relationships needed to execute that order.
