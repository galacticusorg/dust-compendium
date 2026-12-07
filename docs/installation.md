# Installation

```bash
pip install dust-compendium
```

That gives the library and the command line tool: the geometry, the tabulation
reader and writer, post-processing, plotting and comparison. Reading and
analysing an existing tabulation needs nothing further.

Computing *new* tabulations needs Hyperion, version 1.0 or later, which comes in
two parts.

## Hyperion's Python package

```bash
pip install 'dust-compendium[hyperion]'
```

The extra installs Hyperion 1.0 or later from PyPI, as a binary wheel. Earlier
releases will not do: 0.9.11 calls `np.string_` when writing a model, which
NumPy 2.0 removed.

## Hyperion's solvers

The radiative transfer itself is done by Fortran programs — `hyperion_cyl` for
the cylindrical grids used here, and `hyperion_cyl_mpi` for the parallel
version. They are not in the wheel, and must be built from source, at the same
version as the Python package:

```bash
git clone --branch v1.0.0 --recurse-submodules https://github.com/hyperion-rt/hyperion.git
cd hyperion
./configure --prefix=$PREFIX
make -j 8
make install
```

From 1.0, `configure` compiles with `-O2` and link-time optimization by default
when the compiler is gfortran. Earlier versions gave gfortran no optimization
flag at all, so a solver built from a pre-1.0 checkout runs at `-O0`. Measured on
these models, the 1.0 solvers are several times faster; see the changelog.
Rebuild any older solvers.

`configure` finds HDF5 through `h5fc` and MPI through `mpif90`, so both need to
be on `PATH` before running it. Put `$PREFIX/bin` on `PATH` afterwards;
`dust-compendium run` looks for the solver there and says so if it cannot find
one.

## Which step needs what

| step | Hyperion's Python package | a solver binary | the dust file |
|---|---|---|---|
| `validate` | no | no | no |
| `grains` | yes | no | — |
| `build` | yes | no | yes |
| `run` | no | yes | yes, if linked |
| `collect` | yes | no | yes |
| `plot`, `compare` | no | no | no |

`run` needs no Python package: everything physical is written into the model
inputs, so a cluster needs a much lighter installation than the machine which
prepared the campaign.

It does need the dust file, though, unless the models were built with
`--embed-dust`. Grain properties are the bulk of a model -- a Draine file is
12.8 MB against a 0.18 MB grid -- so `build` links to them rather than copying
them into every model, and tells the solver to link its output back to its input
rather than copying that. Measured at the compendium's settings, the two
together take a model from 13.0 MB of input and 13.0 MB of output down to 0.18
and 0.18: for the 15,860-model re-run, 5.8 GB instead of 410.

Both links are relative, so the dust file, the models and the outputs can be
moved or copied anywhere as long as they travel together and keep their layout
relative to each other -- solve on a cluster and collect on a laptop, for
instance. The inputs have to survive until `collect` has run. `--embed-dust`
turns both links off, for a model which has to travel on its own.

## The grain properties

The Draine and Kim, Martin & Hendry models the compendium configurations name
are published as tabulated optical properties rather than as files Hyperion can
read. The `hyperion-dust` package carries those tabulations with a
`setup.py build_dust` command to convert them, but that is written against
distutils, which Python 3.12 removed. So:

```bash
pip download --no-binary :all: --no-deps hyperion-dust
tar xzf hyperion-dust-0.1.0.tar.gz
dust-compendium grains hyperion-dust-0.1.0
```

That writes the five files into `hyperion-dust-0.1.0/dust_files`, which is where
the configurations look for them. It takes a couple of seconds.

`hyperion-dust` 0.2 and later can now build these files itself, through
`hyperion_dust.get_dust_filename`. Its files are identical to the ones `grains`
writes, dataset for dataset, so either may be used.

## On a cluster

A real campaign is tens of thousands of models and hundreds of gigabytes of
intermediate output, so it wants a cluster. The work splits naturally: prepare
the campaign where it is convenient, solve it where the processors are.

```bash
# wherever the campaign is being prepared
dust-compendium build config.yaml -o models
rsync -a models/ cluster:~/campaign/models/

# on the cluster
dust-compendium run     config.yaml -m models -o output --scheduler slurm ...
dust-compendium collect config.yaml -o output -t attenuations.hdf5
```

Collecting on the cluster is usually the right way round: the solved models are
much larger than the tabulation they reduce to, and copying them back to collect
elsewhere moves far more data than it needs to.

### An environment with conda

```bash
conda create -n dust-compendium -c conda-forge \
    python=3.12 gfortran hdf5 mpich pip
conda activate dust-compendium
which h5fc mpif90          # hyperion's configure needs both
```

HDF5 brings the Fortran wrappers that `configure` looks for, and MPI is needed
both to satisfy `configure` and to build the parallel solver, which a real
campaign does want -- see below.

```bash
pip install 'dust-compendium[hyperion]'   # the front-end is needed by `collect`, not by `run`

git clone --branch v1.0.0 --recurse-submodules https://github.com/hyperion-rt/hyperion.git
cd hyperion

./configure --prefix=$CONDA_PREFIX
make cyl_serial cyl_mpi            # these models are axisymmetric
make install
hyperion_cyl                       # prints its usage line
hyperion_cyl_mpi
```

### Why the parallel solver is not optional

One serial solver per job is the simpler arrangement, and for a campaign of
cheap models it is the right one. But the solver's cost climbs steeply with
optical depth, and at the published compendium's grid the most opaque models
need of order a week on a single core -- past most queue limits, so those models
would never finish. `run --tasks 16` brings that to around ten hours. It costs
no more core time; it only converts a wall-clock problem into a core-count one.

Checked rather than assumed: solving the same models serially and under
`mpirun -np 4` agrees to 0.55 sigma on the stored uncertainties, so the parallel
solver is not trading accuracy for speed.

### If `configure` cannot find an MPI compiler

```
configure: error: "h5pfc or mpif90 need to be present"
```

`configure` searches for exactly two names, `h5pfc` and `mpif90`. It has code
for `mpifort` as well, but nothing can ever select it, so an installation
providing only `mpifort` -- Open MPI 5 dropped the `mpif90` wrapper -- fails
here even though a usable compiler is present. Give it the name it looks for:

```bash
ln -s $(command -v mpifort) $CONDA_PREFIX/bin/mpif90
```

With `mpif90` but no `h5pfc`, `configure` compiles the parallel solver as
`HDF5_FLINKER=mpif90 HDF5_FC=mpif90 h5fc`, which is to say the serial HDF5
wrapper with the MPI compiler underneath. That works, and needs no
parallel-HDF5 build; the solver does its own I/O marshalling through ranks.

Build the solvers at the same version as the Python package. That package writes
the model inputs and the solver reads them, and keeping both at one version
removes a class of confusing failure. Installing into
`$CONDA_PREFIX` means activating the environment is enough to put the solver on
`PATH` with its libraries alongside.

conda-forge also carries a `hyperion-fortran` package, which would supply the
solvers without building anything. Check that its version matches the Python
package: a model input written by one version is not guaranteed to be read by
another. A mismatch shows
up immediately: the solver either refuses the input or writes an output with an
empty peeled group, which `run` reports rather than passing over.

### In a job script

```bash
source $(conda info --base)/etc/profile.d/conda.sh
conda activate dust-compendium
```

Activate in the script itself, not only in a login shell. Otherwise jobs fail
while interactive runs succeed, which is a tiresome thing to debug.

### Sizing a campaign first

`configs/calibration.yaml` is twelve models at production settings, spanning the
optical depth range, for finding out what a campaign will cost on a machine that
has not run one. Run it with `--limit 4` first, which takes the cheaper models
and serves as a smoke test of the scheduler before anything expensive is
submitted to it. Each solver writes its processor time at the end of its log.

## For development

```bash
pip install -e ".[dev,plots,docs]"
pre-commit run --all-files
pytest
```

Tests needing Hyperion, a solver binary, or published reference tabulations are
marked `hyperion`, `solver` and `reference`, and skip when those are absent. The
rest — the great majority — run anywhere.
