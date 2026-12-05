2D and 3D Incompressible Navier-Stokes Solvers
==============================================

**Part author:** J. Liu (`jliu2005 <https://github.com/jliu2005>`__)

**Modules:** :mod:`src.ns2d`, :mod:`src.ns3d`. Driver script ``simulations/run_2d.py``.

Two independent solvers, one per dimensionality, both Fourier-based on a
uniform periodic grid and both deliberately free of plotting code so they can be
driven from a script or a notebook.

The 2D solver
-------------

:mod:`src.ns2d` integrates the vorticity-streamfunction form of the unforced
2D incompressible equations on a periodic square. Vorticity is the prognostic
variable, velocity is recovered from it by inverting the Laplacian in Fourier
space, the nonlinear term is evaluated pseudo-spectrally with 2/3-rule
dealiasing, and time stepping is classical RK4. The mean velocity is fixed to
zero, which is the same domain-mean decomposition that makes production
identically zero in :mod:`postprocessing.turbulence_budget`.

The grid is node-centred with spacing ``L / N``, ``N`` even and at least 8. For a
square with solid sides, spacing is ``L / (N - 1)`` instead - see
:func:`~src.solver2d.make_solver_2d`, which picks the right solver and grid
convention for either case.

.. automodule:: src.ns2d
   :members:
   :undoc-members:
   :show-inheritance:

The 3D solver
-------------

:mod:`src.ns3d` integrates the velocity-pressure form on a periodic cube. It
advances the velocity directly, projects each Fourier mode onto the
divergence-free subspace after the nonlinear term, dealiases with the 2/3 rule,
and steps with Heun's explicit RK2 method. ``set_taylor_green()`` loads the
classical three-dimensional initial condition that
`Turb_Dissipation_simulation.ipynb
<https://github.com/jliu2005/turbulence-simulation/blob/main/Turb_Dissipation_simulation.ipynb>`_
analyses, and ``kinetic_energy()`` returns the domain average consumed by the
budget in :mod:`postprocessing.turbulence_budget`.

Velocity and vorticity come out with shape ``(3, N, N, N)``. The explicit
integration requires a time step small enough for the advective term to stay
stable; the notebook uses ``dt = 0.02`` at ``N = 64``, a Courant number near 0.2.

.. automodule:: src.ns3d
   :members:
   :undoc-members:
   :show-inheritance:

Example driver
--------------

``simulations/run_2d.py`` runs the 2D solver at several viscosities from one
initial condition and writes ``results/figures/viscosity_comparison.png``:

.. code-block:: bash

   python simulations/run_2d.py

Verification
------------

``tests/test_ns2d.py`` and ``tests/test_ns3d.py`` check forward and inverse
transform accuracy, velocity recovery from vorticity, incompressibility after
projection and after time integration, agreement with the analytical
Taylor-Green viscous decay, monotone energy decay in unforced flow, and rejection
of invalid inputs. To run only the 3D solver tests:

.. code-block:: bash

   python -m pytest tests/test_ns3d.py -v
