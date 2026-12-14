"""
Post-processing diagnostics for three-dimensional turbulence simulations.

This module turns a saved velocity field ``u(x, y, z, t)`` into the resolved
kinetic-energy budget: kinetic energy, production, transport and viscous
dissipation, together with a global energy-closure diagnostic.

The derivatives are computed spectrally (Fourier), so the analysis assumes a
uniform, triply periodic Cartesian grid -- the same configuration produced by
the Taylor-Green vortex DNS in ``Turb_Dissipation_simulation.ipynb``. On a
non-periodic or stretched mesh every term below is wrong, silently.

Doubly periodic 2D flows (``src.ns2d.NavierStokes2D``) are supported too: pass
a 4D field ``(nt, 2, nx, ny)`` and it is analysed as a z-independent 3D field
with ``w = 0``, which gives the exact 2D budget. Walled flows are still out of
scope.

Call order
----------
Every function can be used on its own, but they consume each other's output in
one direction. The order is:

1. ``preprocess_data(velocity, dt | times, ...)`` -- once, up front. Returns the
   shape-normalised velocity, the snapshot times and the ``operators`` dict
   (wavenumbers, ``1/k^2``, the dealiasing mask and the grid shape). Every other
   function needs ``operators``.
2. Per snapshot (optional, and done for you by the term functions):
   ``filter_velocity(velocity[n], operators)`` -> ``(u_filtered, u_hat)``, then
   ``calculate_velocity_gradients(u_hat, operators)`` and
   ``calculate_kinetic_energy(u_filtered)``. Always differentiate the ``u_hat``
   that ``filter_velocity`` returned: mixing a filtered field with the
   derivatives of an unfiltered spectrum makes the budget terms inconsistent.
3. The budget terms, one history per call, in any order relative to each other:
   ``calculate_production(times)``,
   ``calculate_dissipation(velocity, nu, operators, times)``,
   ``calculate_transport(velocity, nu, operators, times)`` and
   ``calculate_kinetic_energy_history(velocity, operators, times)``.
4. The global closure, which needs the time series from step 3 (and kinetic
   energy as a domain *mean* per snapshot, not the local field):
   ``calculate_energy_budget(kinetic_energy, dissipation, times)``, then the
   ``plot_*`` helpers.
5. ``plot_turbulence_budget(...)`` performs steps 1-4 in exactly that order and
   returns the assembled ``results`` dict plus the four-panel budget figure.

Example
-------
>>> import numpy as np
>>> from postprocessing import plot_turbulence_budget
>>> dns = np.load("taylor_green_dns.npz")            # doctest: +SKIP
>>> results, fig, axes = plot_turbulence_budget(     # doctest: +SKIP
...     velocity=dns["velocity"],
...     nu=float(dns["nu"]),
...     times=dns["times"],
...     domain_lengths=tuple(dns["domain_lengths"]),
...     component_axis=1,
... )

Definitions used
----------------
Kinetic energy::

    K = 0.5 * (u^2 + v^2 + w^2)

Dissipation, with ``S_ij = 0.5 * (d_j u_i + d_i u_j)``::

    epsilon = 2 * nu * S_ij * S_ij

Transport (pressure transport plus viscous diffusion)::

    T = -div[(K + p) u] + nu * laplacian(K)

The pressure is recovered from a spectral Poisson solve of
``laplacian(p) = -d_i(u_j) d_j(u_i)`` in which the ``k = 0`` mode is zeroed, so
only the pressure *fluctuation* enters the transport term.

Production follows the domain-mean decomposition used in the original
Taylor-Green calculation and is therefore set to zero -- see
``calculate_production`` before reusing that number for another flow.

Dependencies
------------
numpy, scipy, matplotlib (see ``requirements.txt``).
"""

import matplotlib.pyplot as plt
import numpy as np
import scipy.fft as sfft

__all__ = [
    "preprocess_data",
    "filter_velocity",
    "calculate_velocity_gradients",
    "calculate_kinetic_energy",
    "calculate_kinetic_energy_history",
    "calculate_production",
    "calculate_dissipation",
    "calculate_transport",
    "calculate_energy_budget",
    "plot_budget_panels",
    "plot_energy_closure",
    "plot_combined_terms",
    "plot_turbulence_budget",
]


# ============================================================
# 1. PREPROCESSING
# ============================================================


def preprocess_data(
    velocity,
    dt=None,
    times=None,
    domain_lengths=(2 * np.pi, 2 * np.pi, 2 * np.pi),
    component_axis=1,
    dealias=True,
):
    """Validate a saved velocity field and build its Fourier operators.

    Call this once before any other function in the module. It is the only
    place that knows how the grid is laid out, so the spectral operators are
    built a single time and reused by every snapshot.

    Parameters
    ----------
    velocity : ndarray
        Velocity snapshots in physical space, shape ``(nt, 3, nx, ny, nz)`` for
        ``component_axis=1`` (the default) or ``(nt, nx, ny, nz, 3)`` for
        ``component_axis=-1``. Components are ordered ``[u, v, w]``. Any
        array-like is accepted and converted to ``float64``, which roughly
        doubles the memory of a ``float32`` dump -- see the README's notes on
        large snapshot files.

        A 2D periodic flow is accepted as a 4D array, ``(nt, 2, nx, ny)``
        (or ``(nt, nx, ny, 2)`` with ``component_axis=-1``), components
        ``[u, v]``. It is embedded as a 3D field with ``w = 0`` on two
        identical z planes, so every z-derivative vanishes and each term
        takes its exact 2D form.
    dt : float, optional
        Time between snapshots [s]. Required if ``times`` is not given.
    times : ndarray, optional
        Explicit snapshot times [s], shape ``(nt,)``. Use this instead of ``dt``
        for irregularly sampled output. Must be finite and strictly increasing.
    domain_lengths : tuple of float
        Physical domain size ``(Lx, Ly, Lz)`` [m] of the periodic box.
        Defaults to ``(2*pi, 2*pi, 2*pi)``, the Taylor-Green setup. For a 2D
        field ``(Lx, Ly)`` is enough; ``Lz`` is ignored.
    component_axis : int
        Axis of ``velocity`` holding the three components. It is moved to
        position 1, so the returned array is always ``(nt, 3, nx, ny, nz)``.
    dealias : bool
        If True (default) the ``operators["mask"]`` implements the 2/3 rule;
        if False the mask is all True and products are left aliased.

    Returns
    -------
    velocity : ndarray
        The validated, shape-normalised field as ``(nt, 3, nx, ny, nz)`` float64
        (``nz = 2`` and ``w = 0`` for a 2D input).
    times : ndarray
        Snapshot times, shape ``(nt,)``.
    operators : dict
        Spectral bookkeeping, to be passed to every other function:

        ========== ====================================================
        ``KX`` …   3D wavenumber arrays, shape ``(nx, ny, nz)``
        ``K2``     ``KX**2 + KY**2 + KZ**2``
        ``K2inv``  ``1 / K2`` with the ``k = 0`` mode set to zero
        ``mask``   bool, True for modes kept by the 2/3 rule
        ``shape``  ``(nx, ny, nz)``, the physical-space grid
        ``planar`` True if the input was a 2D field
        ========== ====================================================

    Raises
    ------
    ValueError
        If ``velocity`` is not 5D with three components or 4D with two, if it or
        ``times`` contains non-finite values, if ``times`` is not strictly
        increasing or does not match ``nt``, if neither ``dt`` nor ``times`` is
        usable, or if a domain length is not positive.

    Notes
    -----
    The ``z`` direction is transformed with a real FFT, so ``KZ`` and the last
    axis of every spectral array have length ``nz // 2 + 1``. The 2/3 cut is
    applied to mode *indices* (``|i| <= nx // 3``, and ``i <= nz // 3`` for the
    half-spectrum), which makes the filter independent of the physical domain
    size.
    """

    velocity = np.asarray(velocity, dtype=float)

    planar = velocity.ndim == 4
    if planar:
        # A 2D flow is analysed as a 3D field that does not vary along z and
        # has w = 0. Two z planes are the fewest the 3D code accepts; every
        # z-derivative is then exactly zero, so each budget term reduces to its
        # 2D form and domain means are unchanged.
        velocity = np.moveaxis(velocity, component_axis, 1)
        if velocity.shape[1] != 2:
            raise ValueError(
                "A 2D field (4D array) needs exactly two velocity components."
            )
        nt2, _, nx2, ny2 = velocity.shape
        embedded = np.zeros((nt2, 3, nx2, ny2, 2))
        embedded[:, :2] = velocity[..., np.newaxis]
        velocity = embedded
        component_axis = 1
        if len(domain_lengths) == 2:
            domain_lengths = (*domain_lengths, 1.0)  # Lz has no effect
    elif velocity.ndim != 5:
        raise ValueError(
            "velocity must be a 5D array: (nt, 3, nx, ny, nz) or (nt, nx, ny, nz, 3)"
            " for a 3D flow, or a 4D array (nt, 2, nx, ny) or (nt, nx, ny, 2)"
            " for a 2D flow."
        )

    velocity = np.moveaxis(velocity, component_axis, 1)
    nt, ncomp, nx, ny, nz = velocity.shape

    if ncomp != 3:
        raise ValueError("Exactly three velocity components are required.")
    if nt < 1 or min(nx, ny, nz) < 2:
        raise ValueError("Invalid number of snapshots or grid dimensions.")
    if not np.all(np.isfinite(velocity)):
        raise ValueError("velocity contains NaN or infinite values.")

    if times is None:
        if dt is None or dt <= 0:
            raise ValueError("Provide a positive dt or an array of times.")
        times = np.arange(nt) * dt
    else:
        times = np.asarray(times, dtype=float)
        if times.shape != (nt,):
            raise ValueError("times must contain one value per snapshot.")
        if not np.all(np.isfinite(times)):
            raise ValueError("times must contain finite values.")
        if nt > 1 and np.any(np.diff(times) <= 0):
            raise ValueError("times must be strictly increasing.")

    if len(domain_lengths) != 3:
        raise ValueError("domain_lengths must contain (Lx, Ly, Lz).")

    Lx, Ly, Lz = domain_lengths
    if min(Lx, Ly, Lz) <= 0:
        raise ValueError("Domain lengths must be positive.")

    kx = 2 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    kz = 2 * np.pi * np.fft.rfftfreq(nz, d=Lz / nz)

    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    K2 = KX**2 + KY**2 + KZ**2
    K2inv = np.zeros_like(K2)
    K2inv[K2 > 0] = 1.0 / K2[K2 > 0]

    if dealias:
        ix = np.fft.fftfreq(nx) * nx
        iy = np.fft.fftfreq(ny) * ny
        iz = np.fft.rfftfreq(nz) * nz
        IX, IY, IZ = np.meshgrid(ix, iy, iz, indexing="ij")
        mask = (np.abs(IX) <= nx // 3) & (np.abs(IY) <= ny // 3) & (IZ <= nz // 3)
    else:
        mask = np.ones_like(K2, dtype=bool)

    operators = {
        "KX": KX,
        "KY": KY,
        "KZ": KZ,
        "K2": K2,
        "K2inv": K2inv,
        "mask": mask,
        "shape": (nx, ny, nz),
        "planar": planar,
    }

    return velocity, times, operators


def filter_velocity(velocity_snapshot, operators):
    """Apply the dealiasing filter to one snapshot, forward and inverted.

    Parameters
    ----------
    velocity_snapshot : ndarray
        A single snapshot of shape ``(3, nx, ny, nz)`` -- i.e. ``velocity[n]``
        as returned by ``preprocess_data``.
    operators : dict
        The operators from ``preprocess_data``. ``operators["mask"]`` decides
        which modes survive; with ``dealias=False`` it is all True and this
        function only round-trips the field.

    Returns
    -------
    filtered_velocity : ndarray
        The masked field back in physical space, ``(3, nx, ny, nz)``. Use this
        for any quadratic quantity (``K``, ``(K + p) u``, ``S_ij S_ij``).
    velocity_hat : ndarray
        The masked complex spectrum, ``(3, nx, ny, nz // 2 + 1)``. Pass this to
        ``calculate_velocity_gradients`` so the derivatives are taken of the
        same field the products are formed from.

    Notes
    -----
    Returning both saves the caller a second forward transform: the truncated
    spectrum and its inverse transform are two views of one filtering pass.
    """

    velocity_hat = sfft.rfftn(velocity_snapshot, axes=(-3, -2, -1)) * operators["mask"]

    filtered_velocity = sfft.irfftn(
        velocity_hat,
        s=operators["shape"],
        axes=(-3, -2, -1),
    )
    return filtered_velocity, velocity_hat


def calculate_velocity_gradients(velocity_hat, operators):
    """Differentiate a spectral velocity field in each direction.

    Parameters
    ----------
    velocity_hat : ndarray
        Complex spectrum of one snapshot, ``(3, nx, ny, nz // 2 + 1)``, as
        returned by ``filter_velocity``.
    operators : dict
        The operators from ``preprocess_data``; only ``KX``, ``KY``, ``KZ`` and
        ``shape`` are used.

    Returns
    -------
    gradients : ndarray
        Real array of shape ``(3, 3, nx, ny, nz)`` with
        ``gradients[i, j] = d u_i / d x_j`` (``j = 0, 1, 2`` for ``x, y, z``).

    Notes
    -----
    ``d/dx_j`` becomes multiplication by ``i * K_j``, which is exact for a
    periodic band-limited field -- there is no finite-difference truncation
    error, but there is also no valid result if the field is not periodic.
    """

    wave_numbers = [
        operators["KX"],
        operators["KY"],
        operators["KZ"],
    ]
    gradients = np.empty((3, 3, *operators["shape"]))

    for i in range(3):
        for j, wave_number in enumerate(wave_numbers):
            gradients[i, j] = sfft.irfftn(
                1j * wave_number * velocity_hat[i],
                s=operators["shape"],
                axes=(-3, -2, -1),
            )
    return gradients


# ============================================================
# 2. INDIVIDUAL BUDGET CALCULATIONS + THEIR PLOTS
#
# Each function returns its calculated history and its own
# Matplotlib figure/axes. Each can be called independently
# after preprocess_data().
# ============================================================


def calculate_kinetic_energy(velocity):
    """Return the local kinetic-energy field of one snapshot.

    ``K = 0.5 * (u**2 + v**2 + w**2)`` [m^2/s^2], summed over the component
    axis only.

    Parameters
    ----------
    velocity : ndarray
        Velocity with the component axis first: shape ``(3, nx, ny, nz)`` for a
        single snapshot, or ``(nt, 3, nx, ny, nz)`` for a whole run. Pass the
        field returned by ``filter_velocity`` if the rest of the budget is
        dealiased.

    Returns
    -------
    kinetic_energy : ndarray
        The component-summed field with the component axis removed:
        ``(nx, ny, nz)``, or ``(nt, nx, ny, nz)`` for stacked input.

    See Also
    --------
    calculate_kinetic_energy_history : the domain-mean time series that
        ``calculate_energy_budget`` expects.

    Notes
    -----
    This is a *field*, not a time series. ``results["KE"]`` in
    ``plot_turbulence_budget`` is ``np.mean`` of this array per snapshot.
    """
    return 0.5 * np.sum(velocity**2, axis=0)


def calculate_kinetic_energy_history(velocity, operators, times=None):
    """Return the domain-mean kinetic energy of every snapshot.

    Parameters
    ----------
    velocity : ndarray
        Preprocessed field, ``(nt, 3, nx, ny, nz)``, from ``preprocess_data``.
    operators : dict
        The operators from ``preprocess_data``; the dealiasing mask is applied
        before ``K`` is formed, so this is the energy of the resolved field.
    times : ndarray, optional
        Only accepted for symmetry with the other ``calculate_*`` functions;
        the length of the output follows ``velocity`` along axis 0.

    Returns
    -------
    kinetic_energy : ndarray
        Shape ``(nt,)`` [m^2/s^2], one domain average per snapshot. This is the
        array to hand to ``calculate_energy_budget``.

    Notes
    -----
    Each snapshot is filtered once; the spectrum is discarded because the
    quadratic ``u_i u_i`` is evaluated in physical space.
    """

    count = velocity.shape[0]
    if times is not None and len(times) != count:
        raise ValueError("times must contain one value per snapshot.")

    kinetic_energy = np.zeros(count)
    for n in range(count):
        filtered_velocity, _ = filter_velocity(velocity[n], operators)
        kinetic_energy[n] = np.mean(calculate_kinetic_energy(filtered_velocity))
    return kinetic_energy


def calculate_production(times, show=True, save_path=None):
    """
    Calculate and plot production for the current Taylor-Green setup.

    Parameters
    ----------
    times : ndarray
        Snapshot times [s], shape ``(nt,)``. Only sets the length of the
        returned history.
    show : bool
        If True (default), call ``plt.show()`` for the production panel.
    save_path : str, optional
        If given, write the figure to this path at 150 dpi.

    Returns
    -------
    production : ndarray
        Zeros, shape ``(nt,)`` [m^2/s^3].
    fig : matplotlib.figure.Figure
        The production panel.
    ax : matplotlib.axes.Axes
        Axes of ``fig``.

    Notes
    -----
    Production is zero by construction for the periodic, zero-mean-flow
    configuration. This is not a general mean-shear production model: the
    Taylor-Green initial condition has no mean velocity, and a triply periodic
    box without body forces conserves its domain-averaged momentum, so
    ``-<u_i><u_j> dU_i/dx_j`` vanishes identically. For channel, boundary-layer
    or forced flows you must compute that term from the mean profile instead of
    importing this zero.
    """

    production = np.zeros(len(times))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(times, production, linewidth=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Turbulent Kinetic Energy Production")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Production [m²/s³]")
    ax.text(
        0.03,
        0.90,
        "Zero by construction:\nno mean shear in this\nperiodic configuration",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return production, fig, ax


def calculate_dissipation(
    velocity,
    nu,
    operators,
    times,
    show=True,
    save_path=None,
):
    """
    Calculate and plot mean viscous dissipation over all snapshots.

    epsilon = 2 * nu * S_ij * S_ij

    Parameters
    ----------
    velocity : ndarray
        Preprocessed velocity array with shape (nt, 3, nx, ny, nz).
    nu : float
        Kinematic viscosity [m^2/s]. Must be non-negative.
    operators : dict
        Fourier operators returned by preprocess_data().
    times : ndarray
        Snapshot times.
    show : bool
        Whether to display the figure.
    save_path : str, optional
        If supplied, save the figure to this path.

    Returns
    -------
    dissipation : ndarray
        ``epsilon`` averaged over the domain, shape ``(nt,)`` [m^2/s^3].
    fig : matplotlib.figure.Figure
        The dissipation panel.
    ax : matplotlib.axes.Axes
        Axes of ``fig``.

    Raises
    ------
    ValueError
        If ``nu`` is negative.

    Notes
    -----
    ``S_ij`` is the symmetric part of ``d u_i / d x_j``, so the contraction
    ``S_ij S_ij`` sums all nine components of the strain rate. Because the
    snapshot is filtered before it is differentiated, the result is the
    dissipation of the resolved field, not of the raw dump.
    """

    if nu < 0:
        raise ValueError("Kinematic viscosity cannot be negative.")

    dissipation = np.zeros(len(times))

    for n in range(len(times)):
        filtered_velocity, velocity_hat = filter_velocity(velocity[n], operators)
        gradients = calculate_velocity_gradients(velocity_hat, operators)

        strain_rate = 0.5 * (gradients + np.swapaxes(gradients, 0, 1))
        epsilon_local = 2 * nu * np.sum(strain_rate**2, axis=(0, 1))
        dissipation[n] = np.mean(epsilon_local)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(times, dissipation, linewidth=2)
    ax.set_title("Viscous Dissipation")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"Mean dissipation $\epsilon$ [m²/s³]")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return dissipation, fig, ax


def calculate_transport(
    velocity,
    nu,
    operators,
    times,
    show=True,
    save_path=None,
):
    """
    Calculate and plot kinetic-energy transport over all snapshots.

    T = -div[(K + p)u] + nu * laplacian(K)

    Parameters
    ----------
    velocity : ndarray
        Preprocessed velocity array with shape (nt, 3, nx, ny, nz).
    nu : float
        Kinematic viscosity [m^2/s]. Must be non-negative.
    operators : dict
        Fourier operators returned by preprocess_data().
    times : ndarray
        Snapshot times.
    show : bool
        Whether to display the figure.
    save_path : str, optional
        If supplied, save the figure to this path.

    Returns
    -------
    transport_mean : ndarray
        Signed domain average of ``T``, shape ``(nt,)`` [m^2/s^3].
    transport_rms : ndarray
        Root-mean-square of ``T``, shape ``(nt,)`` [m^2/s^3].
    fig : matplotlib.figure.Figure
        The transport panel, showing both series.
    ax : matplotlib.axes.Axes
        Axes of ``fig``.

    Raises
    ------
    ValueError
        If ``nu`` is negative.

    Notes
    -----
    Per snapshot the term is assembled from three spectral operations: the
    pressure Poisson solve ``laplacian(p) = -d_i(u_j) d_j(u_i)`` (source built
    from ``calculate_velocity_gradients``, ``k = 0`` suppressed by ``K2inv``),
    the divergence of the flux ``(K + p) u``, and ``nu * laplacian(K)``.

    Returns the signed spatial mean and RMS of local transport. On a periodic
    domain the mean of a divergence is exactly the ``k = 0`` mode, so
    ``transport_mean`` should sit at machine precision (~1e-19) and
    ``transport_rms`` is the physically meaningful magnitude.
    """

    if nu < 0:
        raise ValueError("Kinematic viscosity cannot be negative.")

    KX = operators["KX"]
    KY = operators["KY"]
    KZ = operators["KZ"]
    K2 = operators["K2"]
    K2inv = operators["K2inv"]
    mask = operators["mask"]
    shape = operators["shape"]

    def fft3(field):
        return sfft.rfftn(field, axes=(-3, -2, -1))

    def ifft3(field_hat):
        return sfft.irfftn(field_hat, s=shape, axes=(-3, -2, -1))

    transport_mean = np.zeros(len(times))
    transport_rms = np.zeros(len(times))

    for n in range(len(times)):
        filtered_velocity, velocity_hat = filter_velocity(velocity[n], operators)
        kinetic_energy = calculate_kinetic_energy(filtered_velocity)
        gradients = calculate_velocity_gradients(velocity_hat, operators)

        # Pressure Poisson equation.
        pressure_source = np.zeros(shape)
        for i in range(3):
            for j in range(3):
                pressure_source -= gradients[i, j] * gradients[j, i]

        pressure_source_hat = fft3(pressure_source) * mask
        pressure_hat = -pressure_source_hat * K2inv
        pressure = ifft3(pressure_hat)

        # Pressure transport plus viscous diffusion.
        energy_flux = (kinetic_energy + pressure) * filtered_velocity
        flux_hat = fft3(energy_flux) * mask

        divergence_hat = 1j * (KX * flux_hat[0] + KY * flux_hat[1] + KZ * flux_hat[2])

        kinetic_energy_hat = fft3(kinetic_energy) * mask
        laplacian_kinetic_energy = ifft3(-K2 * kinetic_energy_hat)

        transport_local = -ifft3(divergence_hat) + nu * laplacian_kinetic_energy

        transport_mean[n] = np.mean(transport_local)
        transport_rms[n] = np.sqrt(np.mean(transport_local**2))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(
        times,
        transport_rms,
        linewidth=2,
        label="RMS local transport",
    )
    ax.plot(
        times,
        transport_mean,
        "--",
        linewidth=1.5,
        label="Mean signed transport",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Kinetic Energy Transport")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Transport [m²/s³]")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return transport_mean, transport_rms, fig, ax


# ============================================================
# 3. COMBINE THE ENERGY-BUDGET RESULTS
# ============================================================


def calculate_energy_budget(kinetic_energy, dissipation, times):
    """Integrate dissipation and form the global energy-closure residual.

    Parameters
    ----------
    kinetic_energy : ndarray
        Domain-mean kinetic energy per snapshot, shape ``(nt,)`` [m^2/s^2].
        Pass ``calculate_kinetic_energy_history`` (or ``np.mean`` of the local
        field per snapshot); the local ``(nx, ny, nz)`` field is rejected.
    dissipation : ndarray
        ``epsilon`` per snapshot, shape ``(nt,)`` [m^2/s^3], from
        ``calculate_dissipation``.
    times : ndarray
        Snapshot times [s], shape ``(nt,)``. May be irregularly spaced.

    Returns
    -------
    cumulative_dissipation : ndarray
        Running trapezoidal integral of ``epsilon`` from ``times[0]``, shape
        ``(nt,)`` [m^2/s^2]. Starts at exactly zero.
    energy_budget_residual : ndarray
        ``kinetic_energy + cumulative_dissipation - kinetic_energy[0]``, shape
        ``(nt,)`` [m^2/s^2].

    Raises
    ------
    ValueError
        If the three inputs do not have the same length, or if
        ``kinetic_energy`` is not one-dimensional.

    Notes
    -----
    Production and the domain-mean transport are both zero here, so the exact
    statement being tested is ``dKE/dt = -epsilon`` and the residual measures
    time-integration and filtering error rather than missing physics: it grows
    if ``dt`` is too large or the snapshots are too far apart for the
    trapezoidal rule to resolve the dissipation peak.
    """

    kinetic_energy = np.asarray(kinetic_energy, dtype=float)
    dissipation = np.asarray(dissipation, dtype=float)
    times = np.asarray(times, dtype=float)

    if kinetic_energy.ndim != 1:
        raise ValueError(
            "kinetic_energy must be the domain-mean history with shape (nt,), "
            "not the local field. Use calculate_kinetic_energy_history()."
        )
    if not dissipation.shape == times.shape == kinetic_energy.shape:
        raise ValueError(
            "kinetic_energy, dissipation and times must all have shape (nt,)."
        )

    cumulative_dissipation = np.zeros(len(times))

    if len(times) > 1:
        cumulative_dissipation[1:] = np.cumsum(
            0.5 * (dissipation[1:] + dissipation[:-1]) * np.diff(times)
        )

    energy_budget_residual = kinetic_energy + cumulative_dissipation - kinetic_energy[0]
    return cumulative_dissipation, energy_budget_residual


def plot_energy_closure(
    times,
    kinetic_energy,
    cumulative_dissipation,
    energy_budget_residual,
    show=True,
    save_path=None,
):
    """Plot the global energy budget and its closure residual side by side.

    Parameters
    ----------
    times : ndarray
        Snapshot times [s], shape ``(nt,)``.
    kinetic_energy : ndarray
        Domain-mean kinetic energy [m^2/s^2], shape ``(nt,)``.
    cumulative_dissipation : ndarray
        Trapezoidal integral of ``epsilon`` [m^2/s^2], shape ``(nt,)``.
    energy_budget_residual : ndarray
        Closure error [m^2/s^2], shape ``(nt,)``.
    show : bool
        If True (default), call ``plt.show()``.
    save_path : str, optional
        If given, write the figure to this path at 150 dpi.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Two-panel figure.
    axes : ndarray
        ``axes[0]`` is the energy budget, ``axes[1]`` the closure error.

    Notes
    -----
    Read the two panels together: the left one shows the physics (energy leaves
    the resolved field and accumulates as dissipation, so their sum should stay
    flat at ``KE(0)``), the right one shows how far that statement is from
    exact. A flat residual at ~1e-5 of ``KE(0)`` means the time integration and
    the dealiasing filter are consistent; a residual that jumps at the
    dissipation peak means the snapshots are too sparse to integrate ``epsilon``
    with the trapezoidal rule.
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(times, kinetic_energy, linewidth=2, label="Kinetic energy")
    ax.plot(
        times,
        cumulative_dissipation,
        linewidth=2,
        label="Cumulative dissipation",
    )
    ax.plot(
        times,
        kinetic_energy + cumulative_dissipation,
        "--",
        linewidth=1.5,
        label="KE + cumulative dissipation",
    )
    ax.axhline(
        kinetic_energy[0],
        color="black",
        linestyle=":",
        label="Initial KE",
    )
    ax.set_title("Global Energy Budget")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Energy [m²/s²]")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(times, energy_budget_residual, linewidth=2)
    ax.axhline(0, color="black", linestyle="--")
    ax.set_title("Energy Budget Closure Error")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Energy residual [m²/s²]")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return fig, axes


def plot_combined_terms(
    times,
    production,
    transport_rms,
    dissipation,
    show=True,
    save_path=None,
):
    """Plot production, RMS transport, and dissipation together.

    Parameters
    ----------
    times : ndarray
        Snapshot times [s], shape ``(nt,)``.
    production : ndarray
        Production [m^2/s^3], shape ``(nt,)``. Flat here -- see
        ``calculate_production``.
    transport_rms : ndarray
        RMS transport [m^2/s^3], shape ``(nt,)``. The signed mean is not
        plotted because it is zero on a periodic domain.
    dissipation : ndarray
        Mean dissipation [m^2/s^3], shape ``(nt,)``.
    show : bool
        If True (default), call ``plt.show()``.
    save_path : str, optional
        If given, write the figure to this path at 150 dpi.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Single-axis comparison figure.
    ax : matplotlib.axes.Axes
        Axes of ``fig``.

    Notes
    -----
    The three series share an axis, which is the point: transport exceeds
    dissipation by roughly the ratio of the integral to the dissipation scale,
    and a budget in which production is not negligible would show it here.
    """

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(times, production, label="Production", linewidth=2)
    ax.plot(
        times,
        transport_rms,
        label="RMS local transport",
        linewidth=2,
    )
    ax.plot(times, dissipation, label="Dissipation", linewidth=2)
    ax.axhline(
        0,
        color="black",
        linestyle="--",
        linewidth=1,
        alpha=0.6,
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Budget term magnitude [m²/s³]")
    ax.set_title("Production, RMS Transport, and Dissipation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return fig, ax


def plot_budget_panels(
    times,
    production,
    transport_mean,
    transport_rms,
    dissipation,
    kinetic_energy,
    cumulative_dissipation,
    grid_shape=None,
    show=True,
    save_path=None,
):
    """Plot the four budget panels in one 2x2 overview figure.

    Parameters
    ----------
    times : ndarray
        Snapshot times [s], shape ``(nt,)``.
    production : ndarray
        Production [m^2/s^3], shape ``(nt,)``.
    transport_mean : ndarray
        Signed domain-mean transport [m^2/s^3], shape ``(nt,)``.
    transport_rms : ndarray
        RMS transport [m^2/s^3], shape ``(nt,)``.
    dissipation : ndarray
        Mean dissipation [m^2/s^3], shape ``(nt,)``.
    kinetic_energy : ndarray
        Domain-mean kinetic energy [m^2/s^2], shape ``(nt,)``.
    cumulative_dissipation : ndarray
        Trapezoidal integral of ``epsilon`` [m^2/s^2], shape ``(nt,)``.
    grid_shape : tuple of int, optional
        ``(nx, ny, nz)``, or ``(nx, ny)`` for a 2D flow, used only for the
        figure title. Usually ``operators["shape"]``.
    show : bool
        If True (default), call ``plt.show()``.
    save_path : str, optional
        If given, write the figure to this path at 150 dpi.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The 2x2 budget figure.
    axes : ndarray
        ``axes[0, 0]`` production, ``axes[0, 1]`` transport,
        ``axes[1, 0]`` dissipation, ``axes[1, 1]`` global energy budget.

    Notes
    -----
    This is the figure ``plot_turbulence_budget`` returns as ``fig`` and
    ``axes``. A production term that is identically zero would be plotted as a
    flat line on an auto-scaled axis, so its panel is given the dissipation
    scale instead and can be compared visually with the other terms.
    """

    production_scale = max(
        float(np.max(np.abs(dissipation))),
        float(np.max(np.abs(transport_rms))),
        1e-30,
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")

    # Production
    ax = axes[0, 0]
    ax.plot(times, production, linewidth=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylim(-production_scale, production_scale)
    ax.set_title("Turbulent Kinetic Energy Production")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Production [m²/s³]")
    ax.text(
        0.03,
        0.90,
        "Zero by construction:\nno mean shear in this\nperiodic configuration",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        color="black",
    )
    ax.grid(alpha=0.3)

    # Transport
    ax = axes[0, 1]
    ax.plot(times, transport_rms, linewidth=2, label="RMS local transport")
    ax.plot(
        times,
        transport_mean,
        "--",
        linewidth=1.5,
        label="Mean signed transport",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Kinetic Energy Transport")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Transport [m²/s³]")
    ax.legend()
    ax.grid(alpha=0.3)

    # Dissipation
    ax = axes[1, 0]
    ax.plot(times, dissipation, linewidth=2)
    ax.set_title("Viscous Dissipation")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(r"Mean dissipation $\epsilon$ [m²/s³]")
    ax.grid(alpha=0.3)

    # Global energy budget
    ax = axes[1, 1]
    ax.plot(times, kinetic_energy, linewidth=2, label="Kinetic energy")
    ax.plot(
        times,
        cumulative_dissipation,
        linewidth=2,
        label="Cumulative dissipation",
    )
    ax.plot(
        times,
        kinetic_energy + cumulative_dissipation,
        "--",
        linewidth=1.5,
        label="KE + cumulative dissipation",
    )
    ax.axhline(kinetic_energy[0], color="black", linestyle=":", label="Initial KE")
    ax.set_title("Global Energy Budget")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Energy [m²/s²]")
    ax.legend()
    ax.grid(alpha=0.3)

    if grid_shape is not None:
        grid = " × ".join(str(n) for n in grid_shape)
        fig.suptitle(f"Turbulence Budget | Grid: {grid}", fontsize=15)

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()

    return fig, axes


# ============================================================
# 4. MAIN FUNCTION: RUN THE FULL ANALYSIS
# ============================================================


def plot_turbulence_budget(
    velocity,
    nu,
    dt=None,
    times=None,
    domain_lengths=(2 * np.pi, 2 * np.pi, 2 * np.pi),
    component_axis=1,
    dealias=True,
    show=True,
    save_prefix=None,
):
    """
    Run the complete turbulence-budget analysis.

    This is the one-call front end for the pipeline described in the module
    docstring: ``preprocess_data``, then the per-term functions, then
    ``calculate_energy_budget`` and the ``plot_*`` helpers. Pass the raw saved
    field -- the function calls ``preprocess_data`` itself and does not accept
    an ``operators`` dict.

    Parameters
    ----------
    velocity : np.ndarray
        Velocity snapshots in physical space.

        Expected shape:
            (nt, 3, nx, ny, nz)

        Alternatively, use component_axis=-1 for:
            (nt, nx, ny, nz, 3)

        A 2D periodic flow may be passed as (nt, 2, nx, ny) or, with
        component_axis=-1, (nt, nx, ny, 2); see ``preprocess_data``.

        Components are ordered [u, v, w]. Integer or float32 input is
        converted to float64 internally, which roughly doubles the memory
        footprint of the array; see the notes in the project README before
        analysing very large snapshot files.

    nu : float
        Kinematic viscosity [m^2/s].
    dt : float, optional
        Time interval between snapshots [s].
        Required if times is not provided.
    times : np.ndarray, optional
        Actual time corresponding to each snapshot [s].
        Use this instead of dt for irregularly spaced snapshots.
    domain_lengths : tuple
        Physical domain dimensions (Lx, Ly, Lz) [m].
        Assumes a uniform, periodic Cartesian grid.
    component_axis : int
        Axis containing the three velocity components.
        Default: 1.
    dealias : bool
        Apply the 2/3-rule spectral dealiasing filter
        to nonlinear products and velocity fields.
    show : bool
        Display plots if True. If False, no figure is displayed, which is
        what you want when calling this from a script or a test.
    save_prefix : str, optional
        If given, every figure is written to disk as
        ``<save_prefix><name>.png`` with names ``budget``, ``closure``,
        ``terms``, ``production``, ``transport`` and ``dissipation``. Figures
        are also returned in ``results["figures"]`` so callers can save or
        restyle them themselves.

    Returns
    -------
    results : dict
        Time histories of:
            KE
            production
            transport_mean
            transport_rms
            dissipation
            cumulative_dissipation
            energy_budget_residual
        plus
            figures
                dict of the matplotlib figures that were created
                ("budget", "closure", "terms", "production", "transport",
                "dissipation").

    fig : matplotlib.figure.Figure
        The 2x2 budget figure (production, transport, dissipation, global
        energy budget).
    axes : np.ndarray
        Matplotlib axes of ``fig``, shape ``(2, 2)``.

    Raises
    ------
    ValueError
        From ``preprocess_data`` for a malformed field or time base, or if
        ``nu`` is negative.

    Notes
    -----
    Uses Fourier spectral derivatives and assumes periodic
    boundary conditions.

    Production follows the domain-mean decomposition used in
    the original Taylor-Green calculation. It is set to zero.
    This is not a general mean-shear production calculation: the Taylor-Green
    initial condition has zero mean velocity, and a triply periodic domain
    without body forces keeps the domain-averaged momentum constant, so the
    production of resolved kinetic energy by a mean shear is identically zero
    for this configuration. For wall-bounded or channel flows this term must
    be computed from the mean velocity profile instead of being hard-coded.

    Transport includes pressure transport and viscous
    diffusion. Its signed volume average should be
    approximately zero for a periodic domain.

    Dissipation:
        epsilon = 2 * nu * S_ij * S_ij

    Transport:
        T = -div[(K+p)u] + nu * laplacian(K)

    Kinetic energy:
        K = 0.5 * (u^2 + v^2 + w^2)

    The pressure is recovered from a Poisson solve,
    ``laplacian(p) = -d_i(u_j) d_j(u_i)``, with the mean removed by
    construction (the k = 0 mode is set to zero).

    Each term function draws and optionally shows its own figure, so
    ``show=True`` displays once per figure rather than once in total. In a
    notebook with the inline backend that is what you want; if you intend to
    restyle the returned figures afterwards, pass ``show=False`` and display
    them yourself, because the inline backend closes figures once shown.
    """

    if nu < 0:
        raise ValueError("Kinematic viscosity cannot be negative.")

    # 1. Preprocess once; calculation functions receive the prepared data.
    velocity, times, operators = preprocess_data(
        velocity=velocity,
        dt=dt,
        times=times,
        domain_lengths=domain_lengths,
        component_axis=component_axis,
        dealias=dealias,
    )

    # 2. Kinetic energy history.
    kinetic_energy = calculate_kinetic_energy_history(velocity, operators, times)

    # 3. Run each budget calculation. Each function creates its own plot.
    production, production_fig, production_ax = calculate_production(
        times,
        show=show,
        save_path=f"{save_prefix}production.png" if save_prefix else None,
    )

    transport_mean, transport_rms, transport_fig, transport_ax = calculate_transport(
        velocity,
        nu,
        operators,
        times,
        show=show,
        save_path=f"{save_prefix}transport.png" if save_prefix else None,
    )

    dissipation, dissipation_fig, dissipation_ax = calculate_dissipation(
        velocity,
        nu,
        operators,
        times,
        show=show,
        save_path=f"{save_prefix}dissipation.png" if save_prefix else None,
    )

    # 4. Global energy budget and closure.
    cumulative_dissipation, energy_budget_residual = calculate_energy_budget(
        kinetic_energy, dissipation, times
    )

    shape = operators["shape"]
    grid_shape = shape[:2] if operators["planar"] else shape  # (nx, ny) for 2D
    budget_fig, budget_axes = plot_budget_panels(
        times,
        production,
        transport_mean,
        transport_rms,
        dissipation,
        kinetic_energy,
        cumulative_dissipation,
        grid_shape=grid_shape,
        show=show,
        save_path=f"{save_prefix}budget.png" if save_prefix else None,
    )

    closure_fig, closure_axes = plot_energy_closure(
        times,
        kinetic_energy,
        cumulative_dissipation,
        energy_budget_residual,
        show=show,
        save_path=f"{save_prefix}closure.png" if save_prefix else None,
    )

    combined_fig, combined_ax = plot_combined_terms(
        times,
        production,
        transport_rms,
        dissipation,
        show=show,
        save_path=f"{save_prefix}terms.png" if save_prefix else None,
    )

    # 5. Package results.
    figures = {
        "budget": budget_fig,
        "production": production_fig,
        "transport": transport_fig,
        "dissipation": dissipation_fig,
        "closure": closure_fig,
        "terms": combined_fig,
    }

    results = {
        "times": times,
        "KE": kinetic_energy,
        "production": production,
        "transport_mean": transport_mean,
        "transport_rms": transport_rms,
        "dissipation": dissipation,
        "cumulative_dissipation": cumulative_dissipation,
        "energy_budget_residual": energy_budget_residual,
        "figures": figures,
    }

    # Return the four-panel budget figure and its axes.
    return results, budget_fig, budget_axes
