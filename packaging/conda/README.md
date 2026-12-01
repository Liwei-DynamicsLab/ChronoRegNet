# Conda build recipe

This recipe builds the local ChronoRegNet source tree. From the repository root,
in an environment with conda-build installed:

```sh
conda build packaging/conda -c conda-forge
```

The recipe includes import, command-line and numerical smoke checks. It does not
bundle genome assemblies, motif databases, benchmark methods or paper datasets.
CPU and CUDA dependency selections are recorded separately in `envs/`.

The build and recipe tests use Python 3.11 and a CPU build of PyTorch. This
keeps package validation independent of a GPU driver. The resulting noarch
package retains its general Python and PyTorch runtime requirements; the test
variant does not restrict users to CPU execution or validate a CUDA environment.

The recipe is a local build definition. A successful build and channel publication
must be recorded before documenting a public `conda install chronoregnet` route.

On Windows, use short physical paths for the source checkout, Conda package
cache and build root. Deep dependency files can exceed the Windows path limit;
a junction may not help because archive extraction can resolve it to the longer
physical path. The build root can be selected with `conda build --croot PATH`.

We built the noarch archive and installed it unchanged in a new Windows CPU
environment with 148 packages. Imports, CLI checks, numerical tests and the full
small example passed; all six diagnostic images were reviewed. The original
host's activation/sandbox wrapper returned exit 1, while its generated test
commands passed when run separately. Independent installation passed; an
unadapted end-to-end Windows build invocation is not yet certified.
