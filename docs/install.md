# Installation

pyoptics is a pure Python package, installed with setuptools via
`pyproject.toml`. No C compiler is needed: the optional compiled kernels
(ray trace, wave propagation method) are compiled by numba at run time if
the `fast` extra is installed.

## Step-by-step installation into a virtual environment

A virtual environment ("venv") is a private folder of Python packages that
belongs to one project. Installing pyoptics into a venv keeps it apart from
your system Python and from your other projects. If something goes wrong,
you can simply delete the folder and start again.

**1. Install the prerequisites**

You need Python 3.9 or newer and git:

- Debian/Ubuntu: `sudo apt install python3 python3-venv git`
- Fedora: `sudo dnf install python3 git`
- macOS: install Python from [python.org](https://www.python.org/downloads/)
  or Homebrew, then run `xcode-select --install` to get git.
- Windows: install Python from [python.org](https://www.python.org/downloads/)
  (tick "Add python.exe to PATH" in the installer) and install
  [git](https://git-scm.com/download/win).

Check that Python works by opening a terminal (on Windows: PowerShell) and
running `python3 --version` (on Windows: `py --version`).

**2. Download pyoptics**

    git clone https://github.com/aeberspaecher/pyoptics.git
    cd pyoptics

All following commands are run inside this `pyoptics` folder. This gives
the latest state of the master branch; for the release 1.0.0 run
`git checkout v1.0.0` (releases are git tags `vX.Y.Z`, listed with
`git tag`).

**3. Create the virtual environment**

This creates a folder called `.venv` in the project:

    python3 -m venv .venv        # Linux and macOS
    py -m venv .venv             # Windows

**4. Activate the virtual environment**

    source .venv/bin/activate    # Linux and macOS
    .venv\Scripts\Activate.ps1   # Windows PowerShell
    .venv\Scripts\activate.bat   # Windows cmd.exe

Your prompt now starts with `(.venv)`. While it does, `python` and `pip`
refer to the venv. You have to activate the venv again in every new terminal.
If PowerShell refuses to run the script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

**5. Install pyoptics**

    python -m pip install --upgrade pip
    python -m pip install -e ".[plot]"

`-e` means "editable": changes to the Python files take effect immediately
without reinstalling.

The part in brackets selects optional extras, which you can combine, for
example `".[plot,test]"`:

- `plot`: matplotlib, for the plotting tools
- `fast`: numba, for the compiled, multithreaded direct sum of the wave
  propagation method (`wpm`) and a compiled ray trace kernel (`raytrace`, several times
  faster ray traces and ray aiming, most for large lenses)
- `nufft`: finufft, for faster exact propagation onto tilted planes
  (`tilted`, rotations about a general axis)
- `cad`: build123d (with OpenCascade), for the STEP export of lens systems
  and ray fans (`cad`) and the models of lens mounts and manipulators
- `fem`: scikit-fem, for the finite element models of mounted lenses
  (`lens_mounts`, `manipulators`: deformation, vibration, shock, temperature)
- `hdf5`: h5py, for streaming large FDTD snapshot stacks to files (`fdtd`)
- `tie`: sympy and matplotlib, for the TIE module
- `notebooks`: matplotlib, JupyterLab and ipywidgets, for running the example
  notebooks (including the interactive one)
- `test`: pytest and pytest-xdist (and matplotlib, which some modules import),
  for running the tests
- `docs`: Sphinx and its extensions, for building this documentation

Use `python -m pip install -e .` if you want no extras at all.

**6. Check that it works**

    python -c "import pyoptics.wpm; print('pyoptics works')"

If it prints `pyoptics works`, you are done. With the `test` extra you can
also run the test suite with `python -m pytest -n auto test`, which runs it
in parallel on all cores (a few minutes on four cores).

When you are finished, leave the venv with `deactivate`.

## Troubleshooting

- `No module named venv` / `ensurepip is not available`: install
  `python3-venv` (Debian/Ubuntu).
- `ModuleNotFoundError: No module named 'pyoptics'`: the venv is not
  activated in this terminal; repeat step 4.

## Notes on numba

With the `fast` extra, the numba kernels are compiled on first use and
cached on disk, so the first call in a fresh installation takes a few
seconds longer. They use all CPU cores; set `NUMBA_NUM_THREADS` (or call
`pyoptics.utils.set_threads()`) to use fewer. Without numba, the same
results are computed with NumPy, more slowly.

## Building this documentation

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

The notebooks are rendered with the outputs stored in them; re-execute them
with `jupyter nbconvert` (see {doc}`examples`) to update the figures.
