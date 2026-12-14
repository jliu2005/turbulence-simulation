# turbulence-simulation

Simulating turbulent flows in 2D and 3D and mapping out their energy transfer (APC 524 final project).

This project investigates incompressible flows using numerical simulations of the Navier-Stokes equations and analyzes their kinetic energy, energy spectra, energy transfer, and viscous dissipation.

The repository includes:

- A two-dimensional periodic Navier-Stokes solver using the vorticity-streamfunction formulation.
- A two-dimensional wall-bounded Navier-Stokes solver supporting free-slip, no-slip, and moving-wall boundary conditions.
- A shared 2D solver API for selecting periodic or wall-bounded domains.
- A reusable three-dimensional Navier-Stokes solver using Fourier pseudo-spectral discretization.
- A three-dimensional Taylor-Green vortex simulation using a pseudo-spectral method.
- Postprocessing tools for kinetic-energy budget analysis, energy spectra, and spectral energy flux.
- Reproducible simulation examples and benchmark experiments.
- Automated testing, continuous integration, package installation, and Sphinx documentation.


## Contents

- [Repository layout](#repository-layout)
- [Environment setup](#environment-setup)
- [Quickstart](#quickstart)
- [Postprocessing API](#postprocessing-api)
- [Example notebook](#example-notebook)
- [Example figures](#example-figures)
- [Report figures](#report-figures)
- [Large data files](#large-data-files)
- [Running the tests](#running-the-tests)
- [Numerical assumptions and limitations](#numerical-assumptions-and-limitations)
- [Physical model](#physical-model)
- [Continuous integration and code quality](#continuous-integration-and-code-quality)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)



## Repository layout

| Path | Description |
|---|---|
| `src/ns2d.py` | Two-dimensional periodic incompressible Navier-Stokes solver. |
| `src/ns2d_walls.py` | Two-dimensional wall-bounded Navier-Stokes solver. |
| `src/solver2d.py` | Shared API for constructing periodic and wall-bounded 2D solvers. |
| `src/ns3d.py` | Three-dimensional incompressible Navier-Stokes solver. |
| `postprocessing/` | Kinetic-energy budget, energy spectra, spectral flux, and visualization tools. |
| `simulations/run_2d.py` | Example simulation comparing different viscosities. |
| `simulations/run_2d_cavity.py` | Lid-driven cavity benchmark. |
| `simulations/run_2d_wall_collision.py` | Vortex-wall collision experiment. |
| `simulations/run_2d_wall_decay.py` | Free-slip viscous decay benchmark. |
| `simulations/run_2d_wall_dissipation.py` | Near-wall energy dissipation analysis. |
| `simulations/make_report_figures.py` | One-command regeneration of every report figure, across all group simulations. |
| `Turb_Dissipation_simulation.ipynb` | 3D Taylor-Green vortex simulation and energy-budget analysis. |
| `Vortex_wall_collision.ipynb` | Interactive vortex-wall collision experiment. |
| `tests/` | Automated tests for solvers and postprocessing tools. |
| `figures/` | Reference figures and example simulation outputs. |
| `results/` | Simulation results and visualization outputs. |
| `docs/` | Sphinx documentation source. |
| `docs/legacy/` | Archived pre-refactor implementation, retained for reference only. |
| `.github/workflows/` | Automated testing, code quality checks, and documentation deployment. |
| `pyproject.toml` | Project metadata, package configuration, dependencies, pytest, and Ruff settings. |
| `requirements.txt` | Direct project dependencies. |
| `requirements-dev.txt` | Additional notebook, testing, documentation, and development tools. |
| `requirements-lock.txt` | Exact environment used to generate reference figures; retained for provenance. |
| `conftest.py` | Pytest configuration. |
| `.pre-commit-config.yaml` | Repository maintenance and pre-commit hooks. |


## Environment setup

### Requirements

- Python 3.10 or newer
- pip
- NumPy, SciPy, Matplotlib (installed in step 4)

### 1. Clone the repository

```bash
git clone https://github.com/jliu2005/turbulence-simulation.git
cd turbulence-simulation
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

### 3. Activate the environment

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bat
.venv\Scripts\activate
```

### 4. Install the package

From the repository root, run:

```bash
python -m pip install --upgrade pip
python -m pip install .
```

This installs the turbulence-simulation package and its required dependencies using the configuration in `pyproject.toml`.

For development, notebook execution, and documentation builds, also install:

```bash
python -m pip install -r requirements-dev.txt
pre-commit install
```

The file `requirements-lock.txt` records the exact environment used to generate the reference figures. It is retained for reproducibility and is not intended for normal installation.

### 5. Configure Jupyter

```bash
python -m ipykernel install --user --name=taylor-green --display-name "Python (Taylor-Green)"
```

Open the notebook in VS Code or Jupyter and select **Python (Taylor-Green)** as the kernel.

### 6. Verify the installation

```bash
python --version
python -m pip show turbulence-simulation
python -c "import src.ns2d; import src.ns3d; import postprocessing.turbulence_budget; print('All imports successful')"
python -m pytest -q
```

Package installation and module imports were verified in a clean Python 3.12 virtual environment. All 78 automated tests passed.

## Quickstart

### 2D Navier-Stokes simulation

Run the following command from the repository root:

```bash
python -m simulations.run_2d
```

The simulation compares velocity and vorticity fields at three different kinematic viscosities:

- 0.05
- 0.01
- 0.005

The resulting figure is saved in `results/figures/viscosity_comparison.png`.

### Choosing 2D boundary conditions with `make_solver_2d`

Call `make_solver_2d(N=..., L=..., nu=..., boundaries=...)` with the number of points per side, box side length, kinematic viscosity, and boundary conditions. Run either example from the repository root.

**Periodic square.** Pass `"periodic"` to use the Fourier solver in both directions. Initialize vorticity on the returned grid, then advance by a time step.

```python
import numpy as np
from src.solver2d import make_solver_2d

flow = make_solver_2d(N=192, L=1.0, nu=0.001, boundaries="periodic")
omega0 = np.sin(2 * np.pi * flow.X) * np.sin(2 * np.pi * flow.Y)
flow.set_initial_vorticity(omega0)
flow.step(0.0001)
u, v = flow.velocity()
```

**Vortex–wall collision.** Pass a mapping with a `Wall` for each of the four sides. The experiment changes only the top wall and gives both runs the same initial vortex pair.

```python
from simulations.run_2d_wall_collision import initial_vorticity
from src.solver2d import Wall, make_solver_2d

params = dict(N=193, L=1.0, nu=0.001)
walls = dict.fromkeys(("left", "right", "bottom", "top"), Wall("free_slip"))
free = make_solver_2d(**params, boundaries=walls)
rigid = make_solver_2d(**params, boundaries={**walls, "top": Wall("no_slip")})

omega0 = initial_vorticity(free)
free.set_initial_vorticity(omega0)
rigid.set_initial_vorticity(omega0)
```

These examples have the same grid spacing. The periodic grid has spacing `L/N`, while the wall grid includes both endpoints and has spacing `L/(N-1)`. To reuse the initialized collision pair directly, call `matched_pair(193)` from the [collision driver](simulations/run_2d_wall_collision.py).

### 2D flow with solid walls

`NavierStokes2DWalls` evolves vorticity on a square grid with both endpoints included. Each side is impermeable. No-slip walls require positive viscosity. When constructing `NavierStokes2DWalls` directly, omitted sides default to stationary no-slip walls. The shared `make_solver_2d` constructor requires all four sides for a walled square. Use `Wall("free_slip")` for a flat stress-free wall or give a no-slip wall a constant tangential speed. Positive speeds point along increasing x on horizontal sides and increasing y on vertical sides.

```python
from src.ns2d_walls import NavierStokes2DWalls, Wall

solver = NavierStokes2DWalls(N=65, L=1, nu=0.01, walls={"top": Wall("no_slip", 1.0)})
for _ in range(250):
    solver.step(0.004)
u, v = solver.velocity()
```

Run the two benchmarks from the repository root:

```bash
python -m simulations.run_2d_wall_decay
python -m simulations.run_2d_cavity
```

Each command writes a PNG and a GIF to `figures/walls/`. Use `--output-dir PATH` to choose a destination or `--no-movie` to generate only the plot.

- **Free-slip decay.** Two vortices of opposite sign form an exact viscous decay mode. The benchmark compares numerical vorticity with the exact field at time 1 on 17, 33, and 65 nodes per side. [Decay and grid refinement](figures/walls/free_slip_decay.png) · [Field and exact midline animation](figures/walls/free_slip_decay.gif)
- **Lid-driven cavity.** A unit-speed top wall drives a unit square at Reynolds number 100. The benchmark compares steady centerline velocities on 33 and 65 nodes per side with Tables I and II of Ghia, Ghia, and Shin. It also halves the fine-grid time step during startup. [Centerline profiles and steady-state check](figures/walls/cavity_profiles.png) · [Startup animation](figures/walls/cavity_startup.gif) · [Reference profiles](https://doi.org/10.1016/0021-9991%2882%2990058-4)

The wall solver uses centered differences, a sine-transform Poisson solve, and explicit RK4. Each stage reconstructs vorticity on no-slip walls from the streamfunction and the wall speed (Thom's formula). The time step must resolve advection and viscous diffusion. The benchmark drivers give examples for their respective flows. The moving lid meets stationary sidewalls discontinuously. The solver sets velocity and vorticity to zero at the four corner nodes. Use interior velocity profiles to assess cavity accuracy.

#### Vortex pair colliding with a wall

[Open the Jupyter walkthrough](Vortex_wall_collision.ipynb) to follow the benchmarks, watch the collision, and recompute the energy-loss comparison.

Two counter-rotating vortices travel toward the top of a unit square. The two runs start from the same compactly supported streamfunction. The top wall is stationary and switches between free slip and no slip. The other three walls use free slip in both runs.

```bash
python -m simulations.run_2d_wall_collision
```

The driver requires FFmpeg with the H.264 encoder `libx264` on your PATH. It uses 193 nodes per side and kinematic viscosity 0.001. Both panels use the same time step, output times, and signed-vorticity scale. The view shows the upper part of the box. Red and blue show opposite senses of rotation, and the color scale saturates at ±75 to make the weaker vorticity near the wall visible. To repeat the experiment on another grid, use `--nodes 129 --output-dir results/walls-129`. [Side-by-side collision movie](figures/walls/vortex_wall_collision.mp4)

Run `python -m simulations.run_2d_wall_dissipation` to regenerate both energy figures in `figures/walls/` for the 129² and 193² grids. The driver samples kinetic energy and strain-based dissipation every 0.01 time units, through time 1.20.

##### Near-wall dissipation

The driver integrates the dissipation density over the full box and three strips along the upper wall, with trapezoidal weights at both edges of each strip. The table gives each strip’s share of whole-box dissipation accumulated through time 1.20. In both figures, the dotted lines mark closest approach at $t=0.59$ for no slip and $t=0.71$ for free slip. For each wall condition, the marker gives the saved time when the two cores on the 193² grid have their smallest mean distance from the upper wall. Both grids are shown against those same reference times.

| Grid | Upper wall | Peak advective CFL | L/32 | L/16 | L/8 |
|---|---|---:|---:|---:|---:|
| 129² | Free slip | 0.422537 | 10.07% | 18.06% | 26.40% |
| 129² | No slip | 0.422537 | 16.03% | 21.52% | 29.60% |
| 193² | Free slip | 0.436461 | 9.95% | 17.98% | 26.38% |
| 193² | No slip | 0.436461 | 15.95% | 21.51% | 29.72% |

Both wall conditions stayed below the 0.45 advective CFL target at every step on both grids. Neither run needed a shorter step. No slip increased the near-wall share at every width tested. The difference was largest in the narrowest strip, about 6 percentage points on both grids.

The diamonds in the left panel mark the dissipation peaks in the top L/16 strip on the 193² grid. Each bracket runs from the peak time to closest approach and gives the time gap in parentheses. The no-slip rate peaks at $t=0.56$, 0.03 time units before closest approach at $t=0.59$. The free-slip rate peaks at $t=0.57$, 0.14 time units before closest approach at $t=0.71$. The two peaks occur one saved snapshot apart. The no-slip peak is about 2.2 times as high.

The dissipation rate depends on strain throughout the strip. The closest-approach marker uses the positions of the two tracked cores. In the no-slip run, strong wall shear develops during approach and drives the larger dissipation peak. The free-slip wall has zero tangential stress, and strain in the fluid inside the strip still dissipates energy. In that run the strip rate is already declining as the cores reach their minimum wall distance.

By time 1.20 on the 193² grid, the strip dissipates 17.46% of the initial kinetic energy for no slip and 13.20% for free slip. After about time 0.78, the free-slip strip dissipates energy faster. The 129² grid gives cumulative losses of 17.30% and 13.18%, respectively. A kinetic-energy budget for the strip would also include the energy flux across its lower edge.

![Near-wall dissipation for the free-slip and no-slip dipole runs](figures/walls/vortex_wall_dissipation.png)

##### Whole-box kinetic-energy budget

We use the resolved kinetic-energy balance from the [Taylor–Green notebook](Turb_Dissipation_simulation.ipynb), with volume averages replaced by area averages. The dipole evolves without forcing and this balance uses the full velocity field, so there is no mean-shear production term. The walls are impermeable, so the net advective and pressure fluxes vanish. Viscous wall work also vanishes because the velocity is zero on the stationary no-slip wall and the tangential stress is zero on the free-slip walls. The instantaneous and cumulative balances are

$$
-\frac{\mathrm{d}K}{\mathrm{d}t}=\epsilon(t),
\qquad K(0)-K(t)=\int_0^t \epsilon(s)\,\mathrm{d}s,
$$

where the box averages are

$$
K(t)=\tfrac12\langle u^2+v^2\rangle,
\qquad \epsilon(t)=\langle 2\nu S:S\rangle.
$$

Here $S$ is the symmetric part of the velocity gradient. The top panels compare the loss rate estimated by finite differences of $K$ (solid) with the dissipation rate computed from strain (dashed). The middle panels compare the measured energy loss with the time integral of dissipation, computed with the same trapezoidal rule as in the Taylor–Green notebook. The bottom panels show the signed closure residual, accumulated dissipation minus measured loss. Each row is normalized by the initial kinetic energy. Negative residuals mean that the computed dissipation falls short of the measured loss. The residual includes errors from the discrete flow solution, strain estimate, and quadrature.

![Whole-box loss rates, cumulative losses, and signed closure residuals for free slip and no slip on both grids](figures/walls/vortex_wall_energy_budget.png)

By time 1.20 on the 193² grid, the no-slip run loses 81.67% of its initial kinetic energy, compared with 73.61% for free slip. The accumulated viscous dissipation accounts for 81.16% and 73.39% of the initial energy, respectively. Over the full time interval, the largest absolute residual drops from 1.490% to 0.506% of initial energy for no slip and from 0.538% to 0.237% for free slip when the grid is refined from 129² to 193².

### 3D simulation and energy-budget analysis

The notebook does all of this, but the analysis is a regular Python function and can be used from any script:

```python
import numpy as np
from postprocessing import plot_turbulence_budget

# A velocity field with shape (nt, 3, nx, ny, nz), components ordered [u, v, w].
# Get one by running the DNS in Turb_Dissipation_simulation.ipynb, or from your
# own solver as long as the grid is uniform and triply periodic.
velocity = ...  # float32 or float64, shape (nt, 3, nx, ny, nz)
times = ...  # shape (nt,) in seconds, strictly increasing
nu = 1 / 400  # kinematic viscosity
domain_lengths = (2 * np.pi, 2 * np.pi, 2 * np.pi)

results, fig, axes = plot_turbulence_budget(
    velocity=velocity,
    nu=nu,
    times=times,
    domain_lengths=domain_lengths,
    component_axis=1,
    dealias=True,
    show=True,
)

print(results["KE"][0], results["dissipation"].max())
```

If you would rather not store the snapshots in memory, note that `velocity` is indexed along axis 0 only, so a memory-mapped or lazily generated array of the same shape also works.

The same analysis stage by stage, which is what `plot_turbulence_budget` does internally. Use this when you want an intermediate field - the velocity gradients, say - instead of only the time series:

```python
from postprocessing import (
    preprocess_data,
    filter_velocity,
    calculate_velocity_gradients,
    calculate_kinetic_energy_history,
    calculate_dissipation,
    calculate_transport,
    calculate_production,
    calculate_energy_budget,
    plot_budget_panels,
)

velocity, times, operators = preprocess_data(
    velocity=velocity, times=times, domain_lengths=domain_lengths
)

# One snapshot, fully resolved: filtered field, its nine gradients, its K field.
u_filtered, u_hat = filter_velocity(velocity[0], operators)
gradients = calculate_velocity_gradients(u_hat, operators)  # d u_i / d x_j

# The budget terms, each plotted by its own function.
kinetic_energy = calculate_kinetic_energy_history(velocity, operators, times)
production, _, _ = calculate_production(times, show=False)
transport_mean, transport_rms, _, _ = calculate_transport(
    velocity, nu, operators, times, show=False
)
dissipation, _, _ = calculate_dissipation(velocity, nu, operators, times, show=False)

cumulative_dissipation, residual = calculate_energy_budget(
    kinetic_energy, dissipation, times
)
fig, axes = plot_budget_panels(
    times,
    production,
    transport_mean,
    transport_rms,
    dissipation,
    kinetic_energy,
    cumulative_dissipation,
    grid_shape=operators["shape"],
    show=False,
)
```

This reproduces `results` exactly - the test suite asserts the two paths agree
bit-for-bit - at the cost of passing `operators` around and filtering each
snapshot once per term. `show=False` keeps the term functions quiet so only the
figure you asked for is displayed.

### Standalone 3D Navier-Stokes solver

The 3D solver is available as an independent Python module.
It uses Fourier pseudo-spectral discretization, pressure
projection, 2/3-rule dealiasing, and Heun (RK2) time integration.

```python
from src.ns3d import NavierStokes3D

solver = NavierStokes3D(N=32, nu=1 / 400)
solver.set_taylor_green()

for _ in range(100):
    solver.step(dt=0.02)

velocity = solver.velocity()
vorticity = solver.vorticity()
energy = solver.kinetic_energy()
```

The velocity and vorticity fields have shape `(3, N, N, N)`.

The solver is independent of visualization and postprocessing,
allowing it to be reused in other scripts and notebooks.

The explicit time integration method requires a sufficiently
small time step for numerical stability.

## Postprocessing API

### The pipeline, stage by stage

`plot_turbulence_budget` is a thin front end over the functions below, and each
of them is importable so you can drive the analysis yourself. The order matters
in one place only: everything consumes the `operators` dict built by
`preprocess_data`, and the closure step consumes the time series produced by the
term functions.

1. **`preprocess_data(velocity, dt | times, ...)`** - once, up front. Validates
   the field, normalises it to `(nt, 3, nx, ny, nz)` and builds the spectral
   `operators` (wavenumbers, `1/k^2`, the 2/3 mask, the grid shape).
2. **Per snapshot** - `filter_velocity(velocity[n], operators)` returns
   `(u_filtered, u_hat)`; feed `u_hat` to
   `calculate_velocity_gradients` and `u_filtered` to `calculate_kinetic_energy`.
   Differentiate the spectrum that came out of `filter_velocity`, or the field
   and its derivatives describe different flows.
3. **Budget terms** - independent of one another, any order:
   `calculate_production(times)`, `calculate_dissipation(...)`,
   `calculate_transport(...)` and `calculate_kinetic_energy_history(...)`. Each
   loops over every snapshot and returns its own plot as well as its history.
4. **Global closure** - `calculate_energy_budget(kinetic_energy, dissipation,
   times)`, then `plot_budget_panels` / `plot_energy_closure` /
   `plot_combined_terms`. Pass the **domain-mean** kinetic energy with shape
   `(nt,)`, which is what `calculate_kinetic_energy_history` returns - not the
   local `(nx, ny, nz)` field from `calculate_kinetic_energy`.
5. **`plot_turbulence_budget(...)`** - does 1-4 in exactly that order.

| Function | Needs | Returns |
|---|---|---|
| `preprocess_data` | raw field + `dt` or `times` | `(velocity, times, operators)` |
| `filter_velocity` | one snapshot, `operators` | `(u_filtered, u_hat)` |
| `calculate_velocity_gradients` | `u_hat`, `operators` | `d u_i / d x_j`, shape `(3, 3, nx, ny, nz)` |
| `calculate_kinetic_energy` | a velocity field | local `K`, component axis summed away |
| `calculate_kinetic_energy_history` | field, `operators` | domain-mean `K` per snapshot, `(nt,)` |
| `calculate_production` | `times` | zeros `(nt,)`, plus its figure |
| `calculate_dissipation` | field, `nu`, `operators`, `times` | `epsilon` `(nt,)`, plus its figure |
| `calculate_transport` | field, `nu`, `operators`, `times` | `(transport_mean, transport_rms)`, plus its figure |
| `calculate_energy_budget` | the histories from the two rows above | cumulative dissipation, closure residual |
| `plot_budget_panels` | the histories | the 2x2 overview figure |
| `plot_energy_closure` | energy and residual | the two-panel closure figure |
| `plot_combined_terms` | production, `T_rms`, `epsilon` | the magnitude-comparison figure |
| `plot_turbulence_budget` | raw field + `nu` + `dt`/`times` | `results`, `fig`, `axes` |

Every function's docstring states the shapes, units and assumptions;
`docs/` renders them, and `docs/legacy/turbulence_budget_monolith.py` keeps the
original single-function version side-by-side for reference.

### `plot_turbulence_budget(...)`

```python
results, fig, axes = plot_turbulence_budget(
    velocity,
    nu,
    dt=None,
    times=None,
    domain_lengths=(2 * np.pi, 2 * np.pi, 2 * np.pi),
    component_axis=1,
    dealias=True,
    show=True,
    save_prefix=None,
)
```

#### Parameters

| Name | Type | Default | Meaning |
|---|---|---|---|
| `velocity` | `np.ndarray` | required | Velocity snapshots in physical space, shape `(nt, 3, nx, ny, nz)`, or `(nt, nx, ny, nz, 3)` with `component_axis=-1`. Components ordered `[u, v, w]`. |
| `nu` | `float` | required | Kinematic viscosity, m²/s. Must be non-negative. |
| `dt` | `float` | `None` | Time between snapshots, s. Required if `times` is not given. |
| `times` | `np.ndarray` | `None` | Explicit snapshot times, s. Use instead of `dt` for irregular sampling. Must be strictly increasing. |
| `domain_lengths` | `tuple` | `(2π, 2π, 2π)` | Physical domain size `(Lx, Ly, Lz)`, m. Assumes a uniform periodic Cartesian grid. |
| `component_axis` | `int` | `1` | Axis holding the three velocity components. |
| `dealias` | `bool` | `True` | Apply the 2/3-rule spectral filter to the velocity and to all nonlinear products. |
| `show` | `bool` | `True` | Call `plt.show()`. Each term figure is displayed by its own function, so `show=True` displays once per figure rather than once in total; set `False` in scripts and tests. |
| `save_prefix` | `str` | `None` | Write `<prefix>budget.png`, `<prefix>closure.png`, `<prefix>terms.png`, `<prefix>production.png`, `<prefix>transport.png` and `<prefix>dissipation.png` at 150 dpi. |

#### Returns

`results` is a dictionary of 1-D arrays, one value per snapshot:

| Key | Quantity | Units |
|---|---|---|
| `times` | Snapshot times | s |
| `KE` | Domain-mean resolved kinetic energy, $K = \tfrac{1}{2}\left(u^2 + v^2 + w^2\right)$ | m²/s² |
| `production` | Production by mean shear - **identically zero for this configuration**, see [limitations](#numerical-assumptions-and-limitations) | m²/s³ |
| `transport_mean` | Signed domain mean of the transport term (a periodic-domain diagnostic: this should be ~0) | m²/s³ |
| `transport_rms` | RMS of the transport term - the physically meaningful transport magnitude | m²/s³ |
| `dissipation` | $\epsilon = 2 \nu S_{ij} S_{ij}$ | m²/s³ |
| `cumulative_dissipation` | Trapezoidal time integral of $\epsilon$ | m²/s² |
| `energy_budget_residual` | $KE + \int \epsilon\,dt - KE(0)$, i.e. the closure error | m²/s² |
| `figures` | Dict of the six matplotlib figures: `budget`, `closure`, `terms`, `production`, `transport`, `dissipation` | - |

`fig` and `axes` are the four-panel budget figure and its axes, for further styling.

#### Definitions used

Dissipation:

$$
\epsilon = 2 \nu S_{ij} S_{ij}, \qquad S_{ij} = \tfrac{1}{2}\left(\partial_j u_i + \partial_i u_j\right)
$$

Transport (pressure transport plus viscous diffusion):

$$
T = -\nabla \cdot \left[(K + p)\,\mathbf{u}\right] + \nu \nabla^2 K
$$

Kinetic energy:

$$
K = \tfrac{1}{2}\left(u^2 + v^2 + w^2\right)
$$

The pressure is obtained from a spectral Poisson solve of $\nabla^2 p = -\partial_i u_j\, \partial_j u_i$ with the $k = 0$ mode suppressed, so only the pressure *fluctuation* enters the transport term.

## Example notebook

[`Turb_Dissipation_simulation.ipynb`](Turb_Dissipation_simulation.ipynb) is the worked example. It is self-contained: it runs the DNS, keeps the snapshots in memory, and passes them to the module, so no data download is required.

| Section | Contents |
|---|---|
| 0. Setup | Imports the module from the repository (no copy-pasted function any more). |
| 1. DNS | Pseudo-spectral Taylor-Green run with a `PRESET` switch (`quick` = N 32, a few seconds; `full` = N 64, ~20-40 s). |
| 2. Kinetic energy budget | One call to `plot_turbulence_budget`, plus a numeric summary of `results`. |
| 3. Spectra | $E(k)$ and the spectral flux $\Pi(k)$ for context. |
| 4. Your own data | Loading an existing `.npz` and calling the function on it. |
| 5. Assumptions | What the analysis assumes and where it must be adapted. |

The committed notebook contains **no cell outputs**. That is deliberate: an embedded `to_jshtml()` animation had grown the file to 27 MB, which makes a pull request unreviewable and slows every future clone. Run the notebook to see the plots, or look at [`figures/`](figures/) for the saved versions.

## Example figures

Produced by `Turb_Dissipation_simulation.ipynb` with `PRESET = "full"` (`N = 64`, `nu = 1/400`, 151 snapshots) and `SAVE_FIG_PREFIX = "figures/demo_"`.

![Turbulence budget](figures/demo_budget.png)

Dissipation peaks near $t = 7$ as the vortex breakdown completes, and the sum of kinetic energy plus cumulative dissipation stays flat against its initial value: the budget closes.

![Energy budget closure error](figures/demo_closure.png)

![Production, transport and dissipation](figures/demo_terms.png)

`SAVE_FIG_PREFIX` also writes `demo_production.png`, `demo_transport.png` and
`demo_dissipation.png`: the same three series drawn one figure each, which is
what the individual `calculate_*` functions return. They are not committed
because they repeat panels already shown above.

Reference values from that run:

| Quantity | Value |
|---|---|
| Initial kinetic energy | 0.125000 m²/s² (exact: 0.125) |
| Final kinetic energy at t = 30 s | 0.009295 m²/s² |
| Peak dissipation | 1.108e-02 m²/s³ at t = 7.0 s |
| Peak transport RMS | 6.556e-02 m²/s³ |
| Mean signed transport | 6e-20 m²/s³ (i.e. zero, as required on a periodic domain) |
| Max energy closure error | 2.6e-05 m²/s², about 2e-04 of the initial energy |
| DNS wall time | ~19 s for 1500 steps on a laptop CPU, plus ~4 s of post-processing |

## Report figures

Every figure the group cites in the report can be regenerated with one command, from the repository root:

```bash
python -m simulations.make_report_figures          # all cases, about a minute
python -m simulations.make_report_figures --list   # show the cases and their owners
```

[`simulations/make_report_figures.py`](simulations/make_report_figures.py) drives all five distinct flow simulations, runs the kinetic-energy budget on every one the pipeline can analyse exactly (the 3D Taylor-Green flow and the 2D periodic flow at three viscosities), and collects their postprocessing graphs into `figures/report/`, alongside a generated `manifest.md` that maps each file to its simulation, owner, and runtime.

| Case id | Simulation | Owner | Figures |
|---|---|---|---|
| `taylor-green-3d` | 3D Taylor-Green vortex DNS and kinetic-energy budget | E. Maier | `taylor_green_*.png` (6 panels) |
| `periodic-2d-budget` | Kinetic-energy budget of the 2D periodic flow at ν = 0.05, 0.01, 0.005 (run to t = 20) | J. Liu (budget: E. Maier) | `periodic_2d_nu<ν>_*.png` (6 panels per viscosity), `periodic_2d_budget_comparison.png` |
| `periodic-2d` | 2D periodic turbulence at three viscosities | J. Liu | `viscosity_comparison.png` |
| `cavity` | Lid-driven cavity at Re = 100, validated against Ghia et al. | A. Negron | `cavity_profiles.png` |
| `wall-decay` | Free-slip viscous decay against the exact solution | A. Negron | `free_slip_decay.png` |
| `wall-dissipation` | Vortex-dipole wall collision: near-wall dissipation and whole-box budget | A. Negron | `vortex_wall_dissipation.png`, `vortex_wall_energy_budget.png` |

How it behaves:

- Each case runs as an isolated, headless subprocess, so one failing simulation cannot stop the others. The script exits nonzero only if a case failed, and every figure or skip is reported in the manifest with the reason.
- The 3D case analyses the local `taylor_green_dns.npz` snapshots when that file exists — reproducing the committed reference figures exactly — and otherwise runs the quick `N = 32` DNS on the fly. Force a choice with `--taylor-green {npz,quick,full}`.
- Animations are opt-in: `--movies` adds the cavity and decay GIFs and the collision MP4 (the latter requires `ffmpeg` on PATH; without it the case is reported as skipped).
- The energy-budget pipeline needs a periodic grid, so the wall-bounded cases (cavity, decay, dipole) do not get its full budget; the dipole case plots its own whole-box closure instead.
- `--only <case-id,case-id>` reruns a subset; `--verbose` streams each simulation's console output.

`figures/report/` is generated output and git-ignored. Copy the specific figures you cite into `figures/` (or reference the versions already committed there) rather than committing the staging directory.

## Large data files

Simulation dumps are **not** stored in git:

- `*.npz`, `*.npy`, `*.h5`, `*.hdf5`, `*.nc` and `data/` are in `.gitignore`.
- The `full` preset writes a 475 MB float32 array (151 × 3 × 64³), which compresses to ~113 MB. That exceeds GitHub's **100 MB per-file hard limit**, so a push containing it is rejected by the server.
- Even files under the limit should be avoided: git keeps every version of a blob forever, so one committed dump makes all future clones heavier permanently.

To get data into the repository's history-free distribution channels:

1. **Regenerate it** (preferred): run the notebook with `PRESET = "full"`, or set `SAVE_NPZ = True` to write `taylor_green_dns.npz` locally.
2. **Attach a specific run to a [GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)** (2 GB per asset) and link it from this README, ideally with a checksum.
3. **Use Zenodo or Figshare** if the data needs a citable DOI.

If the team later needs large files tracked routinely, `git-lfs` is the right tool, but it must be set up *before* any such file enters the history, and it has storage and bandwidth quotas on the free tier.

## Running the tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The suite covers input validation, identities that hold exactly on a periodic domain (zero mean transport, zero viscosity implies zero dissipation), the `component_axis` and `dt`/`times` code paths, figure handling, the energy closure of a short `N = 16` DNS run, and the documented call order: driving `preprocess_data` and the `calculate_*` functions by hand must reproduce `plot_turbulence_budget` bit-for-bit, and the spectral gradients are checked against the analytical Taylor-Green derivatives. It uses small grids so the whole thing runs in a few seconds.

The 2D Navier-Stokes solver is tested for:

- Velocity recovery from vorticity.
- Incompressibility of the velocity field.
- Agreement with the analytical Taylor-Green vortex decay.
- Kinetic energy decay in unforced viscous flow.
- Rejection of invalid initial-condition shapes.

The 3D Navier-Stokes solver is tested for:

- Accuracy of forward and inverse Fourier transforms.
- Incompressibility after pressure projection and time integration.
- Correct initial kinetic energy of the Taylor-Green vortex.
- Agreement with an analytical viscous decay solution.
- Kinetic energy decay in unforced viscous flow.
- Rejection of invalid input parameters.

The tests use small computational grids to keep the
automated test suite computationally inexpensive.

To run only the 3D solver tests:

```bash
python -m pytest tests/test_ns3d.py -v
```

## Numerical assumptions and limitations

Read these before reusing the numbers in a write-up.

The following limitations apply specifically to the
Fourier-based energy-budget postprocessing module
and the triply periodic Taylor-Green simulation,
not to the wall-bounded 2D solver.

- **Uniform periodic Cartesian grid only.** All derivatives are Fourier-based. On a non-uniform or non-periodic mesh the function returns numbers without warning, but they are not correct.
- **Production is zero by construction, not by measurement.** The budget is decomposed about the domain mean. The Taylor-Green initial condition has zero mean velocity, and a triply periodic domain without body forces conserves the domain-averaged momentum, so there is no mean shear to extract energy from. For channel or boundary-layer flows, compute $P = -\overline{u_i u_j}\, \partial U_i / \partial x_j$ from the mean profile instead of using this panel; the code sets the term to zero explicitly.
- **Transport** is the divergence of a flux plus a diffusion term, so its domain average vanishes identically (measured at ~1e-20 m²/s³, i.e. machine precision). Use `transport_rms` to discuss transport magnitude.
- **Dealiasing.** With `dealias=True` the 2/3 rule is applied to the velocity and every nonlinear product, so the reported dissipation is that of the resolved, filtered field. Comparing dissipation across resolutions requires care near the cutoff.
- **Closure error is a solver diagnostic.** `energy_budget_residual` grows with time step and with snapshot spacing (the cumulative integral is trapezoidal). Treat a large residual as a sign to reduce `dt` or store snapshots more often, not as a physical term.
- **Memory.** The input is converted to float64 internally. A `full`-preset array is 475 MB as float32 and ~950 MB after conversion, before temporary gradient arrays are allocated. Slice the snapshot axis, or process in chunks, for larger datasets.
- **Units.** The simulation is nondimensional (spectral-code units with $L = 2\pi$ and $\nu = 1/400$). Axis labels carry m²/s² and m²/s³ for readability; drop them when comparing against nondimensional literature values.

## Physical model

### Two-dimensional periodic Navier-Stokes solver

The 2D solver uses the vorticity-streamfunction formulation of the incompressible Navier-Stokes equations on a periodic square domain.

The governing equations are:

$$
\frac{\partial \omega}{\partial t}
+ \mathbf{u}\cdot\nabla\omega
= \nu\nabla^2\omega
$$

$$
\nabla^2\psi=-\omega
$$

The velocity components are recovered from the streamfunction:

$$
u=\frac{\partial\psi}{\partial y},
\qquad
v=-\frac{\partial\psi}{\partial x}
$$

Numerical methods:

- Fourier pseudo-spectral spatial discretization.
- Fourth-order Runge-Kutta time integration (RK4).
- 2/3-rule dealiasing.
- Periodic boundary conditions.
- Zero mean velocity and no external forcing.

### Three-dimensional Taylor-Green vortex simulation


This project implements a three-dimensional Taylor-Green vortex simulation using a pseudo-spectral Direct Numerical Simulation (DNS) approach.

The simulation solves the incompressible Navier-Stokes equations in a triply periodic domain and investigates the evolution of turbulent kinetic energy, nonlinear energy transfer, and viscous dissipation.

The simulation includes:

- Three-dimensional velocity-field evolution.
- Fourier-based pseudo-spectral numerical methods.
- Nonlinear energy transfer between spatial scales.
- Turbulent kinetic energy calculations.
- Energy spectra and spectral energy flux.
- Production, transport, and dissipation diagnostics (with the production caveat noted above).
- Time-dependent visualization of turbulence development.

#### Governing equations

Continuity equation:

$$
\nabla \cdot \mathbf{u} = 0
$$

Momentum equation:

$$
\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u}
$$

where $\mathbf{u}$ is the velocity vector, $p$ the pressure, $\rho$ the density and $\nu$ the kinematic viscosity. The flow is incompressible with constant density.

#### Initial condition

The classical Taylor-Green vortex:

$$
u = \sin(x)\cos(y)\cos(z), \qquad v = -\cos(x)\sin(y)\cos(z), \qquad w = 0
$$

which produces a structured three-dimensional vortical flow that evolves through nonlinear interactions and viscous effects. The initial kinetic energy per unit mass is:

$$
KE_0 = 0.125
$$

#### Computational domain

- Domain dimensions: $2\pi \times 2\pi \times 2\pi$
- Boundary conditions: periodic in all three directions
- Grid resolution: $N^3$
- Default resolution: $N = 32$ in the notebook's `quick` preset and $N = 64$ in the `full` preset and in `figures/`; `nu = 1/400` (Re $= 400$) with $\Delta t = 0.02$
- Time integration: Heun (RK2), explicit, with the nonlinear term in velocity-vorticity form and pressure projection in Fourier space
- Dealiasing: 2/3 rule

## Continuous integration and code quality

GitHub Actions automatically performs:

- Linting checks using Ruff.
- Formatting checks using Ruff.
- Unit tests using pytest.
- Documentation builds using Sphinx, published to GitHub Pages from `main` and also uploaded as a zip artifact on every run.

To run code quality checks locally:

```bash
python -m pip install ruff
ruff check .
ruff format --check .
```

To automatically format Python files:

```bash
ruff format .
```

## Documentation

The project uses [Sphinx](https://www.sphinx-doc.org/) with the
[furo](https://pradyunsg.me/furo/) theme to generate HTML documentation from the
source files in `docs/` and the docstrings in the code.

**Published site:** <https://jliu2005.github.io/turbulence-simulation/>

The front page, `docs/index.rst`, lists all three members' parts in a table and a
contents list, so every part is one click from the main page:

| Page | Author | Contents |
|---|---|---|
| `docs/energy_budget.rst` | E. Maier | Kinetic-energy budget: input contract, the pipeline in call order, the equations, the `results` dictionary, closure diagnostics, and the `postprocessing.turbulence_budget` API. |
| `docs/solvers.rst` | J. Liu | The 2D vorticity-streamfunction solver and the 3D velocity-pressure solver, their grid conventions, and their drivers. |
| `docs/wall_bounded_2d.rst` | A. Negron | The walled-square solver, the shared `make_solver_2d` constructor, and the decay, cavity and collision benchmarks. |

`docs/legacy/` is excluded from the build: it holds the frozen pre-refactor
implementation, which is a reference file rather than part of the API.

All three project components are integrated into the main branch. The documentation includes the solver APIs, energy-budget analysis pipeline, wall-bounded flow benchmarks, and associated usage instructions.

The complete documentation is automatically built using Sphinx and deployed to GitHub Pages through GitHub Actions.

### Building and viewing the documentation locally

```bash
python -m pip install -r requirements-dev.txt   # installs sphinx and furo
sphinx-build -b html -W --keep-going docs docs/_build/html
python -m http.server --directory docs/_build/html 8000
```

Then open <http://localhost:8000>. `sphinx.ext.autodoc` *imports* the modules it
documents, so `requirements.txt` has to be installed as well - which
`requirements-dev.txt` already does for you.

`-W` turns every warning into an error, which is what the workflow uses: a
malformed table or a broken include fails the build instead of silently dropping
content from a page. `--keep-going` still builds everything else, so you see all
problems at once. Delete `docs/_build/` if a page seems to show stale content.

### Publishing

`.github/workflows/docs.yml` builds the HTML on every push and pull request and
uploads it two ways: as the `sphinx-documentation` artifact on the run page, and
to GitHub Pages when the change lands on `main`. Pages source must be set to
**GitHub Actions** once in the repository settings (Settings → Pages); until then
the deploy job reports "Pages is not enabled" while the build stays green and the
artifact remains available.

The workflow also writes `.nojekyll` into the build output. That is not optional:
Sphinx emits `_static/` and `_sources/`, and Jekyll silently ignores
underscore-prefixed directories, so without that file the published site loads
with no CSS or search index.

## Contributing

Work on a branch and open a pull request rather than pushing to `main`, so changes are reviewed and nothing is lost:

```bash
git switch main
git pull                              # or: git fetch origin && git switch -c my-branch origin/main
git switch -c my-feature-branch
# ... edit, then:
python -m pytest -q
git add <paths>                       # never `git add -A` without checking `git status` first
git commit -m "Add short imperative description"
git push -u origin my-feature-branch
```

`git push` prints a URL that opens the pull request form directly.

House rules that keep the repository usable:

- Do not commit data dumps, virtual environments, `__pycache__`, `.DS_Store` or notebook outputs - they are git-ignored for a reason.
- Run `pre-commit install` once; the hooks catch oversized files and embedded notebook output before they are committed.
- Check `git status` before every commit, and confirm no `.npz` is staged.
- Keep changes focused: one branch, one topic.

## License

No license file has been chosen yet - please confirm with the repository owner before this project is shared more widely.
