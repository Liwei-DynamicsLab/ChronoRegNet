# Conda build recipe

This recipe builds the local ChronoRegNet source tree. From the repository root,
in an environment with conda-build installed:

```sh
conda build packaging/conda -c conda-forge
```

The recipe includes import, command-line and numerical smoke checks. It does not
bundle genome assemblies, motif databases, benchmark methods or paper datasets.
CPU and CUDA dependency selections are recorded separately in `envs/`.

The recipe is a local build definition. A successful build and channel publication
must be recorded before documenting a public `conda install chronoregnet` route.
