"""Compare viscous losses in three strips along the upper wall of the collision box."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from simulations.run_2d_wall_collision import (
    StepDiagnostics,
    closest_approach,
    core_paths,
    sampled_runs,
)

STRIP_FRACTIONS = (1 / 32, 1 / 16, 1 / 8)
REFERENCE_COLUMN = 1 + STRIP_FRACTIONS.index(1 / 16)


def dissipation_rates(density, h, strip_fractions=(1 / 16,)):
    """Return the whole-box rate followed by the rate for each top strip."""
    intervals = density.shape[1] - 1
    profile = trapezoid(density, dx=h, axis=0)
    rates = [trapezoid(profile, dx=h)]
    for fraction in strip_fractions:
        width = intervals * fraction
        if not (0 < fraction <= 1 and width == round(width)):
            raise ValueError("Choose a positive, grid-aligned strip within the box")
        strip = profile[-(int(width) + 1) :]
        rates.append(trapezoid(strip, dx=h))
    return rates


def compare(n):
    """Sample both walls and all three strips in a single paired run."""
    times, rates, energies = [], [], []
    diagnostics = StepDiagnostics()
    for t, free, rigid in sampled_runs(n, diagnostics):
        times.append(t)
        rates.append(
            [
                dissipation_rates(s.dissipation_density(), s.h, STRIP_FRACTIONS)
                for s in (free, rigid)
            ]
        )
        energies.append([s.kinetic_energy() for s in (free, rigid)])
    return np.array(times), np.array(rates), np.array(energies), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("figures/walls"))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.27, top=0.77, wspace=0.34)
    handles = []
    for n in (129, 193):
        t, rates, energies, diag = compare(n)
        print(
            f"{n}² peak CFL: free slip {diag.free_cfl:.6f}, no slip {diag.rigid_cfl:.6f}, "
            f"extra steps {diag.extra_steps}"
        )
        for i, (name, color) in enumerate(
            (("Free slip", "#126987"), ("No slip", "#b04729"))
        ):
            total = rates[:, i, 0]
            strip = rates[:, i, REFERENCE_COLUMN]
            shares = trapezoid(rates[:, i, 1:], x=t, axis=0) / trapezoid(total, x=t)
            for width, share in zip(STRIP_FRACTIONS, shares):
                print(f"{name}, {n}², L/{round(1 / width)}: strip/total={share:.2%}")
            total_loss = trapezoid(total, x=t)
            strip_loss = cumulative_trapezoid(strip, x=t, initial=0)
            fraction = 100 * strip / total
            e0 = energies[0, i]  # unit box, hence mean energy equals integrated energy
            kw = dict(color=color, linewidth=1.9)
            if n == 129:
                kw.update(
                    linestyle="none",
                    marker="o",
                    markerfacecolor="none",
                    markersize=5.5,
                    markevery=4,
                    zorder=3,
                )
            (line,) = axes[0].plot(t, strip, label=f"{name}, {n}²", **kw)
            handles.append(line)
            axes[1].plot(t, fraction, **kw)
            axes[2].plot(t, 100 * strip_loss / e0, **kw)
            print(
                f"{name}, {n}²: strip loss={strip_loss[-1]:.6f}, total loss={total_loss:.6f}, "
                f"strip/total={100 * strip_loss[-1] / total_loss:.2f}%, "
                f"strip/K0={100 * strip_loss[-1] / e0:.2f}%, peak strip rate={strip.max():.5f} "
                f"at t={t[strip.argmax()]:.2f}, peak fraction={fraction.max():.2f}%, "
                f"energy closure residual/K0={100 * (total_loss + energies[-1, i] - e0) / e0:.3f}%"
            )
    path_times, xy = core_paths(193)
    _, closest = closest_approach(xy)
    impact_time = path_times[closest]
    for ax in axes:
        marker = ax.axvline(
            impact_time,
            color="0.3",
            linestyle="--",
            linewidth=1,
            label=f"No-slip closest approach (t={impact_time:.2f})",
            zorder=1,
        )
    handles.append(marker)
    for ax, title, ylabel in zip(
        axes,
        (
            "Dissipation in the strip",
            "Share of total dissipation",
            "Energy dissipated in the strip",
        ),
        (
            "Energy loss per unit time",
            "Instantaneous share (%)",
            "% of initial kinetic energy",
        ),
    ):
        ax.set(title=title, ylabel=ylabel, xlabel="Time", xlim=(0, 1.2), ylim=(0, None))
        ax.grid(alpha=0.2)
    fig.suptitle("Vortex–wall collision  |  Within L/16 of the upper wall", fontsize=15)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "vortex_wall_dissipation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
