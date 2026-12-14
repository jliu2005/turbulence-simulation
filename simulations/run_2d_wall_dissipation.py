"""Plot whole-box energy closure and near-wall viscous losses for the dipole."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

from postprocessing.turbulence_budget import calculate_energy_budget
from simulations.run_2d_wall_collision import (
    StepDiagnostics,
    closest_approach,
    core_paths,
    sampled_runs,
)

STRIP_FRACTIONS = (1 / 32, 1 / 16, 1 / 8)
REFERENCE_COLUMN = 1 + STRIP_FRACTIONS.index(1 / 16)
WALL_STYLES = (("Free slip", "#126987"), ("No slip", "#b04729"))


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


def mark_closest_approaches(ax, approach_times):
    """Mark the closest-approach snapshot for each wall, in free-slip order."""
    return [
        ax.axvline(
            time,
            color=color,
            linestyle=":",
            linewidth=1.5,
            label=f"{name} closest approach (t={time:.2f})",
            zorder=2,
        )
        for (name, color), time in zip(WALL_STYLES, approach_times)
    ]


def mark_strip_peaks(ax, times, rates, approach_times):
    """Mark fine-grid strip-rate peaks and bracket their lead over closest approach."""
    strip_rates = rates[:, :, REFERENCE_COLUMN]
    max_rate = strip_rates.max()
    for i, ((_, color), offset) in enumerate(zip(WALL_STYLES, (-0.15, 0.11))):
        peak_index = strip_rates[:, i].argmax()
        peak_time = times[peak_index]
        peak_rate = strip_rates[peak_index, i]
        approach_time = approach_times[i]
        bracket_height = peak_rate + offset * max_rate
        ax.plot(
            peak_time,
            peak_rate,
            marker="D",
            markersize=5.5,
            color=color,
            markeredgecolor="white",
            zorder=5,
        )
        ax.vlines(peak_time, peak_rate, bracket_height, color=color, linewidth=0.9)
        ax.annotate(
            "",
            xy=(approach_time, bracket_height),
            xytext=(peak_time, bracket_height),
            arrowprops=dict(
                arrowstyle="|-|", color=color, linewidth=1, shrinkA=0, shrinkB=0
            ),
        )
        ax.annotate(
            f"{peak_time:.2f} → {approach_time:.2f} ({approach_time - peak_time:.2f})",
            xy=((peak_time + approach_time) / 2, bracket_height),
            xytext=(0, 5 if offset > 0 else -5),
            textcoords="offset points",
            ha="center",
            va="bottom" if offset > 0 else "top",
            fontsize=9,
            color=color,
        )
    ax.set_ylim(top=1.28 * max_rate)


def plot_whole_box_budget(runs, *, approach_times):
    """Plot resolved energy loss and closure with both closest approaches marked."""
    budget_fig, budget_axes = plt.subplots(
        3,
        len(runs),
        figsize=(10.4, 8.3),
        squeeze=False,
        sharex=True,
        sharey="row",
        gridspec_kw={"height_ratios": (1.4, 1.4, 1)},
    )
    budget_fig.subplots_adjust(
        left=0.12, right=0.97, bottom=0.09, top=0.81, wspace=0.12, hspace=0.19
    )
    for (n, (t, rates, energies, _)), (rate_ax, loss_ax, residual_ax) in zip(
        runs.items(), budget_axes.T
    ):
        rate_ax.set_title(f"{n} × {n} nodes")
        residual_ax.axhline(0, color="0.45", linewidth=0.9)
        for i, (name, color) in enumerate(WALL_STYLES):
            energy = energies[:, i]
            dissipation = rates[:, i, 0]
            cumulative_loss, residual = calculate_energy_budget(energy, dissipation, t)
            scale = 100 / energy[0]
            loss_rate = -np.gradient(energy, t, edge_order=2)
            for ax, measured, viscous in (
                (rate_ax, loss_rate, dissipation),
                (loss_ax, energy[0] - energy, cumulative_loss),
            ):
                ax.plot(
                    t,
                    scale * measured,
                    color=color,
                    linewidth=2.3,
                    label=f"{name}, measured loss",
                )
                ax.plot(
                    t,
                    scale * viscous,
                    color=color,
                    linewidth=1.6,
                    linestyle="--",
                    label=f"{name}, viscous dissipation",
                )
            residual_ax.plot(t, scale * residual, color=color, linewidth=1.9)
    for ax in budget_axes.flat:
        mark_closest_approaches(ax, approach_times)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    for ax in budget_axes[-1]:
        ax.set_xlabel("Time")
        ax.margins(x=0)
    budget_axes[0, 0].set(
        ylabel="Loss rate (% of initial KE\nper unit time)", ylim=(0, None)
    )
    budget_axes[1, 0].set(ylabel="Energy lost (% of initial KE)", ylim=(0, None))
    budget_axes[2, 0].set_ylabel("Residual (% of initial KE)")
    budget_fig.suptitle(
        "Whole-box kinetic-energy budget for the dipole collision", y=0.97, fontsize=15
    )
    budget_fig.legend(
        *budget_axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=3,
        frameon=False,
    )
    return budget_fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("figures/walls"))
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.27, top=0.77, wspace=0.34)
    handles = []
    runs = {}
    for n in (129, 193):
        runs[n] = compare(n)
        t, rates, energies, diag = runs[n]
        print(
            f"{n}² peak CFL: free slip {diag.free_cfl:.6f}, no slip {diag.rigid_cfl:.6f}, "
            f"extra steps {diag.extra_steps}"
        )
        for i, (name, color) in enumerate(WALL_STYLES):
            total = rates[:, i, 0]
            strip = rates[:, i, REFERENCE_COLUMN]
            shares = trapezoid(rates[:, i, 1:], x=t, axis=0) / trapezoid(total, x=t)
            for width, share in zip(STRIP_FRACTIONS, shares):
                print(f"{name}, {n}², L/{round(1 / width)}: strip/total={share:.2%}")
            cumulative_loss, residual = calculate_energy_budget(
                energies[:, i], total, t
            )
            total_loss = cumulative_loss[-1]
            strip_loss = cumulative_trapezoid(strip, x=t, initial=0)
            fraction = 100 * strip / total
            e0 = energies[0, i]  # unit box, hence mean energy equals integrated energy
            measured_loss = e0 - energies[:, i]
            residual = 100 * residual / e0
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
                f"whole-box KE loss/K0={100 * measured_loss[-1] / e0:.2f}%, "
                f"whole-box integrated dissipation/K0={100 * total_loss / e0:.2f}%, "
                f"final residual/K0={residual[-1]:+.3f}%, "
                f"max |residual|/K0={np.abs(residual).max():.3f}%"
            )
    path_times, xy = core_paths(193)
    distances, _ = closest_approach(xy)
    approach_times = path_times[distances.argmin(axis=0)]
    handles.extend(mark_closest_approaches(axes[0], approach_times))
    for ax in axes[1:]:
        mark_closest_approaches(ax, approach_times)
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
    times, rates, _, _ = runs[193]
    mark_strip_peaks(axes[0], times, rates, approach_times)
    fig.suptitle("Vortex–wall collision  |  Within L/16 of the upper wall", fontsize=15)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_dir / "vortex_wall_dissipation.png", dpi=150)
    plt.close(fig)

    budget_fig = plot_whole_box_budget(runs, approach_times=approach_times)
    budget_fig.savefig(args.output_dir / "vortex_wall_energy_budget.png", dpi=150)
    plt.close(budget_fig)


if __name__ == "__main__":
    main()
