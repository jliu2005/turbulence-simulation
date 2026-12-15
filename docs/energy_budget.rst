Kinetic-Energy Budget of a 3D Taylor-Green Flow
===============================================

**Part author:** E. Maier (`em1708 <https://github.com/em1708>`__)

**Modules:** :mod:`postprocessing.turbulence_budget` (this page) using the field
produced by :mod:`src.ns3d`.

What this part does
-------------------

A turbulent flow does not destroy energy: a triply periodic pseudo-spectral
solver conserves it, and the only term that can remove resolved energy is
viscosity. This part takes a saved velocity field ``u(x, y, z, t)`` and
decomposes the evolution of its resolved kinetic energy into the four terms of
the budget - storage, production, transport and dissipation - and then reports
how well the sum closes. The closure residual is the deliverable: it converts
"here are four curves" into "here is how much of the energy balance these
numerics can actually account for".

Everything is differentiated spectrally, so the analysis is exact for a
band-limited periodic field and has no finite-difference truncation error. The
flip side is that it is silently wrong on any non-periodic or stretched mesh.

Input contract
--------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Requirement
     - Detail
   * - Array shape
     - ``(nt, 3, nx, ny, nz)``, or ``(nt, nx, ny, nz, 3)`` with
       ``component_axis=-1``. Components ordered ``[u, v, w]``. A doubly
       periodic 2D flow may be passed as ``(nt, 2, nx, ny)`` (or
       ``(nt, nx, ny, 2)``); it is analysed as a z-independent field with
       ``w = 0``, which gives the exact 2D budget.
   * - Grid
     - Uniform Cartesian, periodic in all three directions, of physical size
       ``domain_lengths = (Lx, Ly, Lz)``.
   * - Time base
     - ``dt`` or an explicit strictly increasing ``times`` array with one entry
       per snapshot. Irregular output sampling is supported.
   * - Viscosity
     - ``nu >= 0``. ``nu = 0`` is a valid call: dissipation and the integrated
       term then vanish identically, which the test suite uses as an identity
       check.
   * - dtype
     - Anything array-like; converted to ``float64``, so a ``float32`` dump
       roughly doubles in size on the way in.

The pipeline, in call order
---------------------------

Each stage consumes the output of the one before it. The order is:

1. :func:`~postprocessing.turbulence_budget.preprocess_data` - once, up front.
   Validates the field, normalises its shape and builds the ``operators`` dict:
   the wavenumber arrays, ``1/k^2`` with the zero mode suppressed, the 2/3
   dealiasing mask and the grid shape. Every other function takes ``operators``.
2. Per snapshot, in this order: :func:`~postprocessing.turbulence_budget.filter_velocity`
   applies the spectral filter and returns *both* the physical field and its
   spectrum; :func:`~postprocessing.turbulence_budget.calculate_velocity_gradients`
   differentiates that spectrum, and
   :func:`~postprocessing.turbulence_budget.calculate_kinetic_energy` forms
   ``K`` from that filtered field. Differentiating a spectrum that does not match
   the field used in the quadratic products makes the budget terms describe
   different flows.
3. The budget terms, independent of each other and therefore in any order:
   :func:`~postprocessing.turbulence_budget.calculate_production`,
   :func:`~postprocessing.turbulence_budget.calculate_dissipation`,
   :func:`~postprocessing.turbulence_budget.calculate_transport`, and
   :func:`~postprocessing.turbulence_budget.calculate_kinetic_energy_history`.
4. :func:`~postprocessing.turbulence_budget.calculate_energy_budget`, which needs
   the *domain-mean* kinetic energy with shape ``(nt,)`` - the trap in this API,
   so the mean series has its own function and the closure rejects a
   three-dimensional field with an error message that names it.
5. The figures: :func:`~postprocessing.turbulence_budget.plot_budget_panels`,
   :func:`~postprocessing.turbulence_budget.plot_energy_closure` and
   :func:`~postprocessing.turbulence_budget.plot_combined_terms`.

:func:`~postprocessing.turbulence_budget.plot_turbulence_budget` runs stages 1-5
in exactly that order. A test drives the stages by hand and asserts the two paths
agree bit-for-bit, so the documented order cannot drift away from the wrapper.

Definitions used
----------------

Resolved kinetic energy, and the strain-rate tensor:

.. math::

   K = \tfrac{1}{2}\left(u^2 + v^2 + w^2\right), \qquad
   S_{ij} = \tfrac{1}{2}\left(\partial_j u_i + \partial_i u_j\right)

Viscous dissipation, computed from the full nine-component contraction:

.. math::

   \epsilon = 2 \nu\, S_{ij} S_{ij}

Transport, as pressure transport plus viscous diffusion of ``K``, where the
pressure comes from a spectral Poisson solve of the velocity-gradient self
contraction and its ``k = 0`` mode is suppressed so only the pressure
*fluctuation* enters the flux:

.. math::

   T = -\nabla \cdot\left[(K + p)\,\mathbf{u}\right] + \nu \nabla^2 K,
   \qquad
   \nabla^2 p = -\partial_i u_j\, \partial_j u_i

The budget that is then tested, with production ``P`` and the domain-averaged
transport both zero in this configuration:

.. math::

   \frac{\mathrm{d}K}{\mathrm{d}t} = P + T - \epsilon
   \quad\Longrightarrow\quad
   K(t) + \int_0^t \epsilon\,\mathrm{d}t' - K(0) = 0

The left-hand side is ``energy_budget_residual``, with the time integral taken by
the trapezoidal rule on the snapshot times.

Results dictionary
------------------

Every entry is a 1-D array with one value per snapshot, plus a dict of figures:

.. list-table::
   :header-rows: 1
   :widths: 30 55 15

   * - Key
     - Quantity
     - Units
   * - ``times``
     - Snapshot times
     - s
   * - ``KE``
     - Domain-mean resolved kinetic energy
     - m\ :sup:`2`\ s\ :sup:`-2`
   * - ``production``
     - Production by mean shear - **identically zero here**
     - m\ :sup:`2`\ s\ :sup:`-3`
   * - ``transport_mean``
     - Signed domain mean of ``T``; a periodic-domain diagnostic, so ~0
     - m\ :sup:`2`\ s\ :sup:`-3`
   * - ``transport_rms``
     - RMS of ``T``, the physically meaningful transport magnitude
     - m\ :sup:`2`\ s\ :sup:`-3`
   * - ``dissipation``
     - Mean ``epsilon``
     - m\ :sup:`2`\ s\ :sup:`-3`
   * - ``cumulative_dissipation``
     - Trapezoidal integral of ``epsilon``
     - m\ :sup:`2`\ s\ :sup:`-2`
   * - ``energy_budget_residual``
     - Closure error
     - m\ :sup:`2`\ s\ :sup:`-2`
   * - ``figures``
     - ``budget``, ``closure``, ``terms``, ``production``, ``transport``,
       ``dissipation``
     - -

Reference values from the `example notebook
<https://github.com/jliu2005/turbulence-simulation/blob/main/Turb_Dissipation_simulation.ipynb>`_
at ``N = 64``, ``nu = 1/400``, 151 snapshots to ``t = 30``:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Value
   * - Initial kinetic energy
     - 0.125000 (exact: 0.125)
   * - Final kinetic energy
     - 0.009295
   * - Peak dissipation, and its time
     - 1.108e-02 at t = 7.0
   * - Peak transport RMS
     - 6.556e-02
   * - Mean signed transport
     - 6e-20, i.e. zero, as a periodic domain requires
   * - Maximum closure error
     - 2.6e-05, about 2e-04 of the initial energy

Reading the closure
-------------------

The residual measures integration and filtering error, not missing physics. Three
signatures matter:

* A residual flat at ~1e-5 of ``KE(0)`` means the time step and the snapshot
  interval resolve the dissipation peak.
* A residual that jumps at the dissipation peak means the snapshots are too far
  apart for the trapezoidal rule, not that energy went somewhere.
* A ``transport_mean`` that is *not* near machine precision means the field is not
  periodic or the mask was switched off, because the domain average of a spectral
  divergence is exactly its ``k = 0`` mode.

Limitations
-----------

* **Production is zero by decomposition, not by measurement.** The budget is
  decomposed about the domain mean; the Taylor-Green initial condition has zero
  mean velocity and a triply periodic box without body forces conserves its
  domain-averaged momentum, so ``-<u_i><u_j> dU_i/dx_j`` vanishes identically. For
  channel or boundary-layer data this term must be computed from the mean profile;
  see :mod:`src.ns2d_walls` for how this project treats a wall-bounded case.
* **Dissipation is of the resolved field.** With ``dealias=True`` the filter is
  applied to the velocity and to every nonlinear product, so comparing runs of
  different resolution needs care near the cutoff.
* **Units are nominal.** The simulation is non-dimensional; the axis labels carry
  m\ :sup:`2`\ s\ :sup:`-2` and m\ :sup:`2`\ s\ :sup:`-3` for readability.

Verification
------------

``tests/test_turbulence_budget.py`` checks, on grids small enough to run in
seconds: input validation; the identities that hold exactly on a periodic domain
(zero mean transport, zero viscosity implies zero dissipation, ``KE`` of the
analytical initial condition); that spectral derivatives reproduce the
analytical Taylor-Green gradients and a divergence-free field; energy decay and
budget closure of a short ``N = 16`` DNS run; and that the step-by-step pipeline
reproduces the one-call wrapper exactly.

API reference
-------------

.. automodule:: postprocessing.turbulence_budget
   :members:
   :show-inheritance:
