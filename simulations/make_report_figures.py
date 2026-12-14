"""Generate every report figure from every flow simulation in the project.

This orchestrator runs (or analyses) each of the group's distinct flow
simulations, collects the postprocessing graphs they produce, and writes
everything to one directory together with a Markdown manifest that lists
which file came from which simulation, who built it, and how long it took.
It is the one command to rerun before writing or revising the report.

The six default cases are:

================  ==========================  ==============================
Case id           Simulation                  Figures
================  ==========================  ==============================
taylor-green-3d   3D Taylor-Green vortex DNS  budget, closure, terms and
                  + energy-budget pipeline    per-term panels (6 PNGs)
periodic-2d-      2D periodic turbulence,     the same 6 budget PNGs per
budget            three viscosities, run to   viscosity, plus one
                  t = 20 + energy-budget      comparison figure (19 PNGs)
                  pipeline
periodic-2d       2D periodic turbulence,     viscosity_comparison.png
                  three viscosities
cavity            Lid-driven cavity, Re=100   cavity_profiles.png
wall-decay        Free-slip viscous decay     free_slip_decay.png
                  benchmark
wall-dissipation  Vortex-dipole collision     vortex_wall_dissipation.png
                  with two wall conditions    vortex_wall_energy_budget.png
================  ==========================  ==============================

A seventh case, ``collision-movie`` (``vortex_wall_collision.mp4``), and the
GIFs of the cavity and decay runs need encoders that are slow or missing
on some machines, so they only run when you pass ``--movies``.

Usage
-----
Run from the repository root::

    python -m simulations.make_report_figures           # all default cases
    python -m simulations.make_report_figures --list    # show the cases
    python -m simulations.make_report_figures --only cavity,wall-decay
    python -m simulations.make_report_figures --output-dir /tmp/figs
    python -m simulations.make_report_figures --taylor-green quick
    python -m simulations.make_report_figures --movies --verbose

The Taylor-Green case reads the local ``taylor_green_dns.npz`` snapshot
file when it exists (fast: analysis only) and otherwise runs a quick
32-cubed DNS in its place. Force one or the other with
``--taylor-green {npz,quick,full}``.

Each 2D case is launched as an isolated subprocess, exactly as documented
in the README, so one failing simulation cannot take the rest of the run
down. Exit status is 0 when every selected case succeeds or is skipped by
design, and 1 when any case fails.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python simulations/...py`, too
    sys.path.insert(0, str(ROOT))

# Taylor-Green DNS presets, matching Turb_Dissipation_simulation.ipynb.
# "npz" is not a DNS setting: it means "analyse the saved full-preset run".
TG_PRESETS = {
    "quick": dict(N=32, t_end=20.0, snap_every=20),
    "full": dict(N=64, t_end=30.0, snap_every=10),
}
TG_DT = 0.02  # time step shared by both presets
TG_NU = 1 / 400  # kinematic viscosity, i.e. Re = 400

TaylorGreenMode = Literal["auto", "npz", "quick", "full"]

# Energy-budget runs of J. Liu's 2D periodic flow (simulations/run_2d.py):
# same grid, time step, initial vorticity and viscosities as that driver,
# but integrated to t = 20 instead of t = 1 so even the least viscous run
# loses about a third of its energy, and sampled for the budget pipeline.
P2D_VISCOSITIES = (0.05, 0.01, 0.005)
P2D_N = 64
P2D_DT = 0.005
P2D_T_END = 20.0
P2D_SNAP_EVERY = 20  # one snapshot per 0.1 time units


class CaseSkipped(Exception):
    """Raised by a case runner when a case cannot run on this machine."""


@dataclass(frozen=True)
class RunOptions:
    """Everything the case runners need for one invocation of the script.

    Attributes
    ----------
    output_dir
        Absolute directory that receives every figure and the manifest.
    movies
        Include the animated deliverables (GIFs, and the MP4 if ffmpeg is
        on PATH).
    taylor_green
        How to obtain the 3D velocity snapshots that the energy-budget
        pipeline analyses. See the module docstring.
    verbose
        Stream each subprocess's output to the console instead of
        capturing it.
    """

    output_dir: Path
    movies: bool
    taylor_green: TaylorGreenMode
    verbose: bool


@dataclass(frozen=True)
class Case:
    """One simulation (or saved dataset) and the figures it should yield.

    Attributes
    ----------
    id
        Slug used by ``--only`` and shown in the manifest.
    title
        One-line description of the flow for humans.
    owner
        Group member who built the simulation.
    deliverables
        File names the runner is expected to leave in ``output_dir``.
    runner
        Callable that performs the work and returns the files it created.
        Raise ``CaseSkipped`` with a reason if the case cannot run here.
    needs_movies
        When True, the case is excluded unless ``--movies`` was passed.
    """

    id: str
    title: str
    owner: str
    deliverables: tuple[str, ...]
    runner: Callable[[RunOptions], list[Path]]
    needs_movies: bool = False


def run_module(module: str, args: list[str], options: RunOptions) -> None:
    """Run ``python -m <module>`` from the repository root, headless.

    Parameters
    ----------
    module
        Dotted module name, e.g. ``"simulations.run_2d_cavity"``.
    args
        Command-line arguments passed on to the module.
    options
        Provides ``verbose`` (stream output) and nothing else; the working
        directory is always the repository root.

    Raises
    ------
    RuntimeError
        If the subprocess exits nonzero. The message ends with the last
        lines of its combined output, which is where the traceback is.
    """
    command = [sys.executable, "-m", module, *(str(a) for a in args)]
    print(f"    $ {' '.join(command)}")
    environment = {**os.environ, "MPLBACKEND": "Agg"}
    if options.verbose:
        completed = subprocess.run(command, cwd=ROOT, env=environment)
        tail = ""
    else:
        completed = subprocess.run(
            command, cwd=ROOT, env=environment, capture_output=True, text=True
        )
        tail = "\n".join(
            (completed.stdout + completed.stderr).strip().splitlines()[-8:]
        )
    if completed.returncode != 0:
        raise RuntimeError(f"{module} exited with {completed.returncode}: {tail}")


def _run_taylor_green_dns(preset: str):
    """Integrate the Taylor-Green vortex and collect velocity snapshots.

    Parameters
    ----------
    preset
        ``"quick"`` (32 cubed, seconds) or ``"full"`` (64 cubed, about a
        minute), matching the notebook presets of the same names.

    Returns
    -------
    velocity, times, nu, domain_lengths
        Snapshots of shape ``(nt, 3, N, N, N)`` as float32, their times,
        the viscosity, and the periodic cube's side lengths.
    """
    import numpy as np

    from src.ns3d import NavierStokes3D

    config = TG_PRESETS[preset]
    solver = NavierStokes3D(N=config["N"], nu=TG_NU)
    solver.set_taylor_green()
    snapshots = [solver.velocity().astype(np.float32)]
    times = [0.0]
    steps = round(config["t_end"] / TG_DT)
    for index in range(1, steps + 1):
        solver.step(TG_DT)
        if index % config["snap_every"] == 0:
            snapshots.append(solver.velocity().astype(np.float32))
            times.append(index * TG_DT)
    return (
        np.stack(snapshots),
        np.asarray(times),
        TG_NU,
        (solver.L, solver.L, solver.L),
    )


def case_taylor_green(options: RunOptions) -> list[Path]:
    """Analyse the 3D Taylor-Green DNS with the kinetic-energy pipeline."""
    import matplotlib.pyplot as plt
    import numpy as np

    from postprocessing import plot_turbulence_budget

    mode = options.taylor_green
    archive = ROOT / "taylor_green_dns.npz"
    if mode == "auto":
        mode = "npz" if archive.exists() else "quick"
    if mode == "npz":
        if not archive.exists():
            raise RuntimeError(
                f"no saved dataset at {archive}; use --taylor-green quick"
            )
        # allow_pickle only because legacy files store a metadata dict.
        dataset = np.load(archive, allow_pickle=True)
        velocity = dataset["velocity"]
        times = np.asarray(dataset["times"], dtype=float)
        nu = float(np.asarray(dataset["nu"]))
        domain = tuple(float(v) for v in np.asarray(dataset["domain_lengths"]))
    else:
        velocity, times, nu, domain = _run_taylor_green_dns(mode)

    prefix = options.output_dir / "taylor_green_"
    plot_turbulence_budget(
        velocity=velocity,
        nu=nu,
        times=times,
        domain_lengths=domain,
        component_axis=1,
        show=False,
        save_prefix=str(prefix),
    )
    plt.close("all")  # the pipeline keeps six figures alive; free them
    return sorted(options.output_dir.glob("taylor_green_*.png"))


def _run_periodic_2d(nu: float):
    """Integrate the run_2d.py flow at one viscosity and keep snapshots.

    Returns
    -------
    velocity, times, domain_lengths
        Snapshots of shape ``(nt, 2, N, N)``, their times, and ``(L, L)``.
    """
    import numpy as np

    from simulations.run_2d import initial_vorticity
    from src.ns2d import NavierStokes2D

    solver = NavierStokes2D(N=P2D_N, nu=nu)
    solver.set_initial_vorticity(initial_vorticity(solver))
    snapshots = [np.stack(solver.velocity())]
    times = [0.0]
    steps = round(P2D_T_END / P2D_DT)
    for index in range(1, steps + 1):
        solver.step(P2D_DT)
        if index % P2D_SNAP_EVERY == 0:
            snapshots.append(np.stack(solver.velocity()))
            times.append(index * P2D_DT)
    return np.stack(snapshots), np.asarray(times), (solver.L, solver.L)


def _viscosity_tag(nu: float) -> str:
    """File-name-safe viscosity label, e.g. 0.005 -> ``nu0p005``."""
    return "nu" + f"{nu:g}".replace(".", "p")


def case_periodic_2d_budget(options: RunOptions) -> list[Path]:
    """Energy budget of the 2D periodic flow at each of its three viscosities.

    Every viscosity gets the same six budget figures as the Taylor-Green
    case, prefixed ``periodic_2d_<nu tag>_``. One more figure,
    ``periodic_2d_budget_comparison.png``, overlays the energy decay and the
    dissipation rate of all three runs.
    """
    import matplotlib.pyplot as plt

    from postprocessing import plot_turbulence_budget

    runs = {}
    files: list[Path] = []
    for nu in P2D_VISCOSITIES:
        velocity, times, domain = _run_periodic_2d(nu)
        prefix = options.output_dir / f"periodic_2d_{_viscosity_tag(nu)}_"
        results, _, _ = plot_turbulence_budget(
            velocity=velocity,
            nu=nu,
            times=times,
            domain_lengths=domain,
            component_axis=1,
            show=False,
            save_prefix=str(prefix),
        )
        plt.close("all")
        runs[nu] = results
        files += sorted(options.output_dir.glob(f"{prefix.name}*.png"))

    figure, (energy_ax, dissipation_ax, residual_ax) = plt.subplots(
        1, 3, figsize=(15, 4.5), constrained_layout=True
    )
    for nu, results in runs.items():
        ke0 = results["KE"][0]
        label = f"ν = {nu:g}"
        energy_ax.plot(results["times"], results["KE"] / ke0, label=label)
        dissipation_ax.plot(results["times"], results["dissipation"] / ke0, label=label)
        residual_ax.plot(
            results["times"], results["energy_budget_residual"] / ke0, label=label
        )
    energy_ax.set(title="Kinetic energy", ylabel="K(t) / K(0)", ylim=(0, 1.05))
    dissipation_ax.set(title="Dissipation rate", ylabel="ε(t) / K(0)  [1/s]")
    dissipation_ax.set_yscale("log")
    residual_ax.set(
        title="Budget closure error",
        ylabel="[K(0) − K(t) − ∫ε dt] / K(0)",
    )
    for ax in (energy_ax, dissipation_ax, residual_ax):
        ax.set_xlabel("Time [s]")
        ax.grid(alpha=0.3)
        ax.legend()
    figure.suptitle(
        f"2D periodic turbulence, {P2D_N} × {P2D_N}: energy budget at three viscosities",
        fontsize=14,
    )
    comparison = options.output_dir / "periodic_2d_budget_comparison.png"
    figure.savefig(comparison, dpi=150)
    plt.close(figure)
    return files + [comparison]


def case_periodic_2d(options: RunOptions) -> list[Path]:
    """Run the 2D periodic turbulence case at three viscosities."""
    # run_2d.py predates the --output-dir convention and writes to a fixed
    # path, so copy its figure next to the rest of the report set.
    run_module("simulations.run_2d", [], options)
    generated = ROOT / "results" / "figures" / "viscosity_comparison.png"
    if not generated.exists():
        raise RuntimeError(f"run_2d did not produce {generated}")
    destination = options.output_dir / generated.name
    shutil.copy2(generated, destination)
    return [destination]


def case_cavity(options: RunOptions) -> list[Path]:
    """Run the impulsively started lid-driven cavity benchmark (Re=100)."""
    arguments = ["--output-dir", options.output_dir]
    if not options.movies:
        arguments.append("--no-movie")
    run_module("simulations.run_2d_cavity", arguments, options)
    names = ["cavity_profiles.png"] + (["cavity_startup.gif"] if options.movies else [])
    return _collected(options.output_dir, names)


def case_wall_decay(options: RunOptions) -> list[Path]:
    """Run the free-slip viscous-decay benchmark against the exact solution."""
    arguments = ["--output-dir", options.output_dir]
    if not options.movies:
        arguments.append("--no-movie")
    run_module("simulations.run_2d_wall_decay", arguments, options)
    names = ["free_slip_decay.png"] + (
        ["free_slip_decay.gif"] if options.movies else []
    )
    return _collected(options.output_dir, names)


def case_wall_dissipation(options: RunOptions) -> list[Path]:
    """Analyse the vortex-dipole wall collision's near-wall dissipation."""
    run_module(
        "simulations.run_2d_wall_dissipation",
        ["--output-dir", options.output_dir],
        options,
    )
    return _collected(
        options.output_dir,
        ["vortex_wall_dissipation.png", "vortex_wall_energy_budget.png"],
    )


def case_collision_movie(options: RunOptions) -> list[Path]:
    """Film the vortex-dipole collision for the free-slip / no-slip pair."""
    if shutil.which("ffmpeg") is None:
        raise CaseSkipped("rendering the MP4 needs ffmpeg on PATH")
    run_module(
        "simulations.run_2d_wall_collision",
        ["--output-dir", options.output_dir],
        options,
    )
    return _collected(options.output_dir, ["vortex_wall_collision.mp4"])


def _collected(output_dir: Path, names: list[str]) -> list[Path]:
    """Return the expected files that exist, failing if any are missing."""
    found = [output_dir / name for name in names]
    missing = [str(path) for path in found if not path.exists()]
    if missing:
        raise RuntimeError("expected figures missing: " + ", ".join(missing))
    return found


CASES: tuple[Case, ...] = (
    Case(
        id="taylor-green-3d",
        title="3D Taylor-Green vortex DNS and kinetic-energy budget",
        owner="E. Maier",
        deliverables=(
            "taylor_green_budget.png",
            "taylor_green_closure.png",
            "taylor_green_terms.png",
            "taylor_green_production.png",
            "taylor_green_transport.png",
            "taylor_green_dissipation.png",
        ),
        runner=case_taylor_green,
    ),
    Case(
        id="periodic-2d-budget",
        title="2D periodic turbulence energy budget at three viscosities",
        owner="J. Liu (budget code by E. Maier)",
        deliverables=(
            *(
                f"periodic_2d_{tag}_{name}.png"
                for tag in ("nu0p05", "nu0p01", "nu0p005")
                for name in (
                    "budget",
                    "closure",
                    "terms",
                    "production",
                    "transport",
                    "dissipation",
                )
            ),
            "periodic_2d_budget_comparison.png",
        ),
        runner=case_periodic_2d_budget,
    ),
    Case(
        id="periodic-2d",
        title="2D periodic turbulence at three viscosities",
        owner="J. Liu",
        deliverables=("viscosity_comparison.png",),
        runner=case_periodic_2d,
    ),
    Case(
        id="cavity",
        title="Lid-driven cavity at Re=100, validated against Ghia et al.",
        owner="A. Negron",
        deliverables=("cavity_profiles.png",),
        runner=case_cavity,
    ),
    Case(
        id="wall-decay",
        title="Free-slip viscous decay against the exact solution",
        owner="A. Negron",
        deliverables=("free_slip_decay.png",),
        runner=case_wall_decay,
    ),
    Case(
        id="wall-dissipation",
        title="Vortex-dipole wall collision: near-wall dissipation and "
        "whole-box energy budget",
        owner="A. Negron (budget code by E. Maier)",
        deliverables=(
            "vortex_wall_dissipation.png",
            "vortex_wall_energy_budget.png",
        ),
        runner=case_wall_dissipation,
    ),
    Case(
        id="collision-movie",
        title="Vortex-dipole collision movie, free-slip vs no-slip wall",
        owner="A. Negron",
        deliverables=("vortex_wall_collision.mp4",),
        runner=case_collision_movie,
        needs_movies=True,
    ),
)


@dataclass
class CaseOutcome:
    """Result of attempting one case: status, timing, files, message."""

    case: Case
    status: Literal["ok", "skipped", "failed"]
    seconds: float
    files: list[Path]
    message: str = ""


def select_cases(only: str | None, movies: bool) -> list[Case]:
    """Pick the cases to run from ``--only`` and ``--movies``.

    Parameters
    ----------
    only
        Comma-separated case ids, or None for every default case.
    movies
        Include cases flagged ``needs_movies``.

    Returns
    -------
    list of Case
        Selected cases, in registry order.

    Raises
    ------
    ValueError
        If ``only`` names an id that does not exist.
    """
    if only is None:
        chosen = [case for case in CASES if movies or not case.needs_movies]
    else:
        wanted = {name.strip() for name in only.split(",") if name.strip()}
        known = {case.id for case in CASES}
        unknown = wanted - known
        if unknown:
            raise ValueError(
                f"unknown case(s): {', '.join(sorted(unknown))}; "
                f"choose from {', '.join(sorted(known))}"
            )
        chosen = [case for case in CASES if case.id in wanted]
    return chosen


def write_manifest(
    outcomes: list[CaseOutcome], options: RunOptions, argv: list[str]
) -> Path:
    """Write ``manifest.md`` describing every generated figure.

    The manifest lets anyone match a PNG to its simulation without opening
    the files, and records failures from the same run so they can be
    triaged from the report folder alone.

    Returns
    -------
    Path
        Location of the written manifest.
    """
    command = " ".join(
        ["python", "-m", "simulations.make_report_figures", *argv]
    ).strip()
    lines = [
        "# Report figures",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `{command}`.",
        "",
        "| Case | Owner | Status | Time | Figures |",
        "|---|---|---|---|---|",
    ]
    for outcome in outcomes:
        figures = "<br>".join(path.name for path in outcome.files) or "-"
        status = outcome.status.upper()
        if outcome.message:
            status += f" ({outcome.message})"
        lines.append(
            f"| `{outcome.case.id}` | {outcome.case.owner} | {status} "
            f"| {outcome.seconds:.1f} s | {figures} |"
        )
    lines.append("")
    for outcome in outcomes:
        lines += [
            f"## `{outcome.case.id}` — {outcome.case.title}",
            "",
            f"- Owner: {outcome.case.owner}",
            f"- Status: {outcome.status.upper()} in {outcome.seconds:.1f} s",
            f"- Deliverables: {', '.join(outcome.case.deliverables)}",
        ]
        if outcome.message:
            lines.append(f"- Note: {outcome.message}")
        lines.append("")
    path = options.output_dir / "manifest.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    """Entry point: parse arguments, run the selected cases, report."""
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures" / "report",
        help="directory for figures and the manifest (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        help="comma-separated case ids to run instead of all defaults",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="print the available cases and exit",
    )
    parser.add_argument(
        "--movies",
        action="store_true",
        help="also render GIFs and the collision MP4 (needs ffmpeg)",
    )
    parser.add_argument(
        "--taylor-green",
        choices=("auto", "npz", "quick", "full"),
        default="auto",
        help="3D snapshots: saved DNS file if present, else quick run "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="stream each simulation's console output",
    )
    args = parser.parse_args(argv)

    if args.list:
        for case in CASES:
            movie = " [--movies]" if case.needs_movies else ""
            print(f"{case.id:18s} {case.owner:30s} {case.title}{movie}")
        return 0

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    options = RunOptions(
        output_dir=output_dir,
        movies=args.movies,
        taylor_green=args.taylor_green,
        verbose=args.verbose,
    )

    try:
        chosen = select_cases(args.only, args.movies)
    except ValueError as error:
        parser.error(str(error))

    outcomes: list[CaseOutcome] = []
    for case in chosen:
        print(f"[{case.id}] {case.title}")
        started = time.perf_counter()
        try:
            files = case.runner(options)
            outcome = CaseOutcome(case, "ok", time.perf_counter() - started, files)
        except CaseSkipped as skip:
            outcome = CaseOutcome(
                case, "skipped", time.perf_counter() - started, [], str(skip)
            )
        except Exception as error:  # keep the other cases running
            outcome = CaseOutcome(
                case, "failed", time.perf_counter() - started, [], str(error)
            )
        outcomes.append(outcome)
        print(f"[{case.id}] {outcome.status} in {outcome.seconds:.1f} s")
        if outcome.message:
            print(f"    {outcome.message}")

    print("\nSummary")
    for outcome in outcomes:
        names = ", ".join(path.name for path in outcome.files)
        print(
            f"  {outcome.status.upper():8s} {outcome.case.id} ({outcome.seconds:.1f} s)"
        )
        if names:
            print(f"           {names}")
    manifest = write_manifest(outcomes, options, list(argv or sys.argv[1:]))
    print(f"\nManifest: {manifest}")
    failed = [o for o in outcomes if o.status == "failed"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
