Turbulence Simulation
=====================

Simulating turbulent flows and mapping out their energy transfer.

This is the documentation for the APC 524 final project. The three members each
built one part of the pipeline; every part is reachable from the table and the
contents list below. Source code, notebooks and figures live in the
`repository <https://github.com/jliu2005/turbulence-simulation>`_.

Project members
---------------

.. list-table::
   :header-rows: 1
   :widths: 22 45 33


   * - Member
     - First part
     - Documented modules
   * - `E. Maier <https://github.com/em1708>`__ (em1708)
     - Kinetic-energy budget of a 3D Taylor-Green flow, and the post-processing
       pipeline that measures it
     - :mod:`postprocessing.turbulence_budget`
   * - `J. Liu <https://github.com/jliu2005>`__ (jliu2005)
     - The 2D and 3D incompressible Navier-Stokes solvers that produce the
       velocity fields
     - :mod:`src.ns2d`, :mod:`src.ns3d`
   * - `A. Negron <https://github.com/alexnegron>`__ (alexnegron)
     - 2D flow with impermeable straight walls, and the benchmarks that verify
       it
     - :mod:`src.ns2d_walls`, :mod:`src.solver2d`.
       :meth:`~src.ns2d_walls.NavierStokes2DWalls.set_initial_vorticity`,
       :meth:`~src.ns2d_walls.NavierStokes2DWalls.step`,
       :meth:`~src.ns2d_walls.NavierStokes2DWalls.velocity`

How the parts fit together
--------------------------

``src.ns2d`` / ``src.ns3d`` integrate a flow on a periodic grid,
``src.ns2d_walls`` / ``src.solver2d`` add solid boundaries to the 2D case, and
``postprocessing.turbulence_budget`` takes the output of either and turns the
saved velocity field into the resolved kinetic-energy budget: production,
transport, dissipation, and a global closure check that says how much of the
energy balance the numerics can actually account for.

A worked end-to-end example - DNS followed by the budget - is in
`Turb_Dissipation_simulation.ipynb
<https://github.com/jliu2005/turbulence-simulation/blob/main/Turb_Dissipation_simulation.ipynb>`_.

Reproducing the report figures
------------------------------

``python -m simulations.make_report_figures`` runs every flow simulation in
the project - the 3D Taylor-Green budget, the energy budget of the periodic
2D flow at three viscosities, the periodic 2D cases, the cavity
and decay benchmarks, and the dipole wall collision - and collects the
resulting graphs and a per-case manifest into ``figures/report/``. The case
list, owners, and command-line options are documented in the `README
<https://github.com/jliu2005/turbulence-simulation#report-figures>`_.

.. toctree::
   :caption: Project members
   :maxdepth: 2
   :numbered:

   energy_budget
   solvers
   wall_bounded_2d

Indices
-------

* :ref:`genindex` - every documented function, class and module
* :ref:`modindex` - the Python module index
* :ref:`search` - full-text search
