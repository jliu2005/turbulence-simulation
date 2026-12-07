2D Flow with Impermeable Walls
==============================

**Part author:** A. Negron (`alexnegron <https://github.com/alexnegron>`__)

**Modules:** :mod:`src.ns2d_walls`, :mod:`src.solver2d`. Driver scripts
``simulations/run_2d_wall_decay.py``, ``simulations/run_2d_cavity.py``,
``simulations/run_2d_wall_collision.py``, ``simulations/run_2d_wall_dissipation.py``.

The periodic solvers in :mod:`src.ns2d` cannot represent a wall: a wall is where
the no-penetration condition is imposed by geometry and the tangential condition
is chosen, and it is where viscous dissipation concentrates. This part adds a
vorticity-streamfunction solver on a square with impermeable straight sides, a
shared constructor that hides the two grid conventions, and three benchmarks that
show the boundary handling is right before it is used for the collision study.

Design
------

The domain is a square whose sides are each covered by a
:class:`~src.ns2d_walls.Wall`, and each wall carries its own tangential
condition - free slip or no slip. Vorticity is advanced on the interior only;
the boundary values are reconstructed each step from the streamfunction, so the
discrete solution satisfies no-penetration exactly and the tangential condition
by construction on each side.

The grid is **endpoint-inclusive**, with spacing ``L / (N - 1)``: the wall nodes
are real degrees of freedom, unlike the periodic
:class:`~src.ns2d.NavierStokes2D` grid where spacing is ``L / N`` and every node
is interior. :func:`~src.solver2d.make_solver_2d` exists so a driver does not
have to remember which convention applies - pass ``boundaries="periodic"`` or a
mapping of all four sides to :class:`~src.ns2d_walls.Wall` instances, and it
returns the matching solver.

Because the walls are where the physics is, the solver exposes
:meth:`~src.ns2d_walls.NavierStokes2DWalls.dissipation_density` directly: the
local ``2 nu S:S`` on the full grid, which is what makes the near-wall
dissipation comparison below possible without finite-differencing the output.

Benchmarks and results
----------------------

Each driver documents itself, so ``--help`` explains what it checks. Every figure
below is committed under ``figures/walls/`` and is reproducible from the
repository alone.

**Decay against an exact solution.** Two counter-rotating vortices form an exact
viscous decay mode on a free-slip square, so the numerical vorticity can be
compared with the analytical field at time 1 on 17, 33 and 65 nodes per side.
This is the reference case for the wall reconstruction.

.. code-block:: bash

   python -m simulations.run_2d_wall_decay --no-movie

→ ``figures/walls/free_slip_decay.png``, ``free_slip_decay.gif``

**Lid-driven cavity.** An impulsively started unit lid drives a unit square at
Reynolds number 100. Steady centreline velocities on 33 and 65 nodes are compared
with Tables I and II of Ghia, Ghia & Shin
(`doi:10.1016/0021-9991(82)90058-4 <https://doi.org/10.1016/0021-9991(82)90058-4>`_),
and the fine-grid time step is halved during startup.

.. code-block:: bash

   python -m simulations.run_2d_cavity --grids 33 65 --no-movie

→ ``figures/walls/cavity_profiles.png``, ``cavity_startup.gif``

**Vortex pair colliding with a wall.** A dipole is aimed at two stationary,
impermeable top walls, once free-slip and once no-slip, from identical initial
data, and both runs are filmed from the same viewpoint on a shared signed
vorticity scale saturated at ±75. Primary vortex cores are tracked in flight and
their post-impact rebound is measured, along with the impact shear that explains
the difference in viscous loss.

.. code-block:: bash

   python -m simulations.run_2d_wall_collision --nodes 193

This needs FFmpeg with the ``libx264`` encoder on ``PATH``; both panels use the
same time step and output times, so the movie is a fair comparison frame by
frame.

→ ``figures/walls/vortex_wall_collision.mp4``, ``vortex_core_paths.png``,
``impact_shear_profiles.png``

**Near-wall dissipation on two grids.** The last driver integrates
:meth:`~src.ns2d_walls.NavierStokes2DWalls.dissipation_density` over the whole box
and over its top sixteenth, with trapezoidal weights at both edges of the strip,
sampling the same physical region every 0.01 time units on the 129² and 193²
grids.

.. code-block:: bash

   python -m simulations.run_2d_wall_dissipation

On the 193² grid the no-slip strip dissipates 17.46% of the initial kinetic energy
by time 1.20 against 13.20% for free slip; the no-slip rate peaks earlier and
higher, and after about time 0.78 the free-slip strip dissipates faster. The 129²
grid gives 17.30% and 13.18%, so the ordering is not a grid artefact.

→ ``figures/walls/vortex_wall_dissipation.png``

.. WALL-AUTOMODULES-BEGIN

API reference
-------------

.. automodule:: src.ns2d_walls
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: src.solver2d
   :members:
   :show-inheritance:

Shared constructor
~~~~~~~~~~~~~~~~~~

``src.solver2d`` exists because the two solvers disagree about where the grid
nodes are: the periodic solver uses spacing ``L / N`` and the walled one uses
``L / (N - 1)`` so the walls are real degrees of freedom. Building either from a
single call keeps that difference out of every driver.

Verification
------------

``tests/test_ns2d_walls.py``, ``tests/test_solver2d.py`` and
``tests/test_wall_collision.py`` cover wall input validation, the exact free-slip
decay, cavity steady state, trajectory tracking and rebound measurement, and the
two-grid dissipation comparison.
