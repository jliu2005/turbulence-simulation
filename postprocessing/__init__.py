"""
Post-processing tools for the turbulence-simulation project.

The one-call entry point computes and plots the resolved kinetic-energy budget
(production, transport, dissipation and a global closure diagnostic) from a
saved 3D velocity field on a triply periodic grid::

    from postprocessing import plot_turbulence_budget

Each stage of the same pipeline is exported so it can be driven step by step --
useful when you only want a field (the velocity gradients, the local kinetic
energy) or only one budget term::

    from postprocessing import (
        preprocess_data,
        filter_velocity,
        calculate_velocity_gradients,
        calculate_kinetic_energy,
        calculate_kinetic_energy_history,
        calculate_production,
        calculate_dissipation,
        calculate_transport,
        calculate_energy_budget,
        plot_budget_panels,
        plot_energy_closure,
        plot_combined_terms,
    )

See ``postprocessing.turbulence_budget`` for the full call order and for the
assumptions (uniform periodic grid, spectral derivatives, zero production by
domain-mean decomposition).
"""

from .turbulence_budget import (
    calculate_dissipation,
    calculate_energy_budget,
    calculate_kinetic_energy,
    calculate_kinetic_energy_history,
    calculate_production,
    calculate_transport,
    calculate_velocity_gradients,
    filter_velocity,
    plot_budget_panels,
    plot_combined_terms,
    plot_energy_closure,
    plot_turbulence_budget,
    preprocess_data,
)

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

__version__ = "0.1.0"
