# Configuration

We separate reusable software settings from the frozen settings of each paper experiment.

| Setting | Where to look |
| --- | --- |
| Available command flags and defaults | `chronoregnet <command> --help` |
| Model architecture and training options | The ClockVAE and CircaGRN modules in `src/chronoregnet` |
| Small example parameters | `examples/` |
| Manuscript settings and random seeds | The selected workflow under `reproduce/` |
| Third-party algorithm environment and version | Its own benchmark method directory |

For a new dataset, record feature selection, preprocessing fitted on training cells, the train/validation split, phase supervision, model parameters, random seed and checkpoint-selection rule. Changes to pooling size or the candidate skeleton change downstream inputs and must be reflected in the run configuration.

For the selected liver analysis, the panel contains 99 selected seed genes and 1,901 additional genes. The training random seed is 42; 99 is a gene count. The ZT regression weight is 0.1, the selected ClockVAE checkpoint is epoch 133, pooling uses 30 neighbors plus the center, and the five network fits use their epoch-500 checkpoints. The complete selected settings belong to the liver reproduction records.

A new configuration is a new experiment. Keep its outputs in a separate user-selected directory and compare results before adopting them for a manuscript.
