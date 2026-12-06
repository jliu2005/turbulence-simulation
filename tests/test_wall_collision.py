"""Checks for the matched vortex-wall experiment."""

import numpy as np

from simulations.run_2d_wall_collision import matched_pair, snapshots


def test_initial_velocity_and_vorticity_match_through_the_walls():
    free, rigid = matched_pair(65)
    assert free.walls["top"].kind == "free_slip"
    assert rigid.walls["top"].kind == "no_slip"
    for side in ("bottom", "left", "right"):
        assert free.walls[side] == rigid.walls[side]
    assert free.nu == rigid.nu
    np.testing.assert_allclose(free.velocity(), rigid.velocity(), atol=1e-12)
    omega = free.vorticity()
    np.testing.assert_allclose(omega, rigid.vorticity(), atol=1e-12)
    np.testing.assert_allclose(omega, -omega[::-1, :], atol=1e-11)


def test_pair_reaches_top_and_separates_farther_with_free_slip():
    n = 65
    for t, free, rigid in snapshots(n):
        if t >= 0.9:
            break

    def left_core(field):
        # Locate the original positive core on the left, away from the wall nodes.
        window = field[1 : n // 2, 1:-2]
        i, j = np.unravel_index(window.argmax(), window.shape)
        return (np.array([i, j]) + 1) / (n - 1)

    x_free, y_free = left_core(free)
    x_rigid, y_rigid = left_core(rigid)
    assert min(y_free, y_rigid) > 0.8
    assert x_free + 0.05 < x_rigid
    assert y_free > y_rigid
    np.testing.assert_array_equal(free[:, -1], 0)
    assert np.max(np.abs(rigid[:, -1])) > 1


def test_strip_quadrature_matches_exact_integrals_on_both_grids():
    from simulations.run_2d_wall_dissipation import STRIP_FRACTIONS, dissipation_rates

    for n in (129, 193):
        x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
        # Linear in each variable: composite trapezoidal integration is exact.
        whole, *strips = dissipation_rates((1 + x) * y, 1 / (n - 1), STRIP_FRACTIONS)
        np.testing.assert_allclose(whole, 0.75)
        for fraction, strip in zip(STRIP_FRACTIONS, strips):
            np.testing.assert_allclose(strip, 0.75 * (1 - (1 - fraction) ** 2))


def test_cfl_tracks_both_walls_between_frames_and_limits_the_shared_step(monkeypatch):
    from simulations import run_2d_wall_collision as collision

    class Case:
        h = 0.01
        nu = 0.001

        def __init__(self, speeds):
            self.speeds = speeds
            self.steps = []

        def velocity(self):
            return self.speeds[min(len(self.steps), len(self.speeds) - 1)], 0.0

        def step(self, dt):
            self.steps.append(dt)

    free, rigid = Case([1, 1, 0.5]), Case([1, 3, 0.5])
    monkeypatch.setattr(collision, "matched_pair", lambda n: (free, rigid))
    diag = collision.StepDiagnostics()
    runs = collision.sampled_runs(65, diag)
    next(runs)
    assert next(runs)[0] == 0.01
    np.testing.assert_allclose(free.steps, rigid.steps)
    np.testing.assert_allclose(sum(free.steps), 0.01)
    np.testing.assert_allclose(diag.free_cfl, (0.01 / 3) / free.h)
    np.testing.assert_allclose(diag.rigid_cfl, 0.45)
    assert diag.extra_steps == 1
