"""
Sanity checks for Phase 4: Q/R tuning and sensitivity analysis.

Four concerns are tested:
  1. Sweep mechanics  — the grid has the right shape and all values are finite.
  2. Extreme mistuning — RMSE must worsen when sigma_q or r_scale is pushed
     far outside any reasonable range, confirming the filter is actually
     sensitive to tuning (and the test data isn't degenerate).
  3. Regime ordering — jittery and sluggish cases must each have higher RMSE
     than the balanced baseline on the same sensor realization.
  4. Completeness — run_tuning_cases must return results for every named case.
"""

import numpy as np
import pytest

from src.trajectory import generate_trajectory
from src.sensors import simulate_all_sensors
from src.kalman_filter import run_filter
from src.tuning import (
    make_filter,
    sweep_qr,
    find_best_config,
    run_tuning_cases,
    TUNING_CASES,
    BASELINE_SIGMA_Q,
    BASELINE_R_SCALE,
)


# ── Shared fixture (module scope — runs once for all tests in this file) ──────

@pytest.fixture(scope="module")
def setup():
    """
    Full 25-second flight with a small sweep grid so the test suite is fast.
    The same traj/sensors/grid are reused by all sweep-related tests.
    """
    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])

    # 8×8 grid (64 runs) — coarse but enough to validate mechanics
    sigma_q_values = np.logspace(-2, 1, 8)
    r_scale_values = np.logspace(-1, 1, 8)
    rmse_grid      = sweep_qr(traj, sensors, sigma_q_values, r_scale_values)
    best_config    = find_best_config(rmse_grid, sigma_q_values, r_scale_values)

    return {
        "traj":           traj,
        "sensors":        sensors,
        "dt":             dt,
        "sigma_q_values": sigma_q_values,
        "r_scale_values": r_scale_values,
        "rmse_grid":      rmse_grid,
        "best_config":    best_config,
    }


# ── 1. Sweep mechanics ────────────────────────────────────────────────────────

def test_sweep_grid_shape(setup):
    """rmse_grid must be exactly (n_q, n_r) — one cell per parameter pair."""
    grid = setup["rmse_grid"]
    expected = (len(setup["sigma_q_values"]), len(setup["r_scale_values"]))
    assert grid.shape == expected, (
        f"Expected shape {expected}, got {grid.shape}"
    )


def test_sweep_all_finite(setup):
    """Every cell must be a finite positive RMSE — no NaN, Inf, or negatives."""
    grid = setup["rmse_grid"]
    assert np.all(np.isfinite(grid)), "Some RMSE values are NaN or Inf"
    assert np.all(grid > 0), "Some RMSE values are zero or negative"


def test_find_best_config_is_grid_minimum(setup):
    """find_best_config must return exactly the global minimum of the grid."""
    _, _, best_rmse = setup["best_config"]
    assert np.isclose(best_rmse, setup["rmse_grid"].min(), rtol=1e-9)


def test_best_config_is_below_threshold(setup):
    """
    The best configuration found in the sweep must achieve sub-5 m RMSE.
    A 138 m apogee trajectory with 3 m GPS and 1 m barometer noise should
    always yield a well-tuned Kalman estimate well inside this bound.
    """
    _, _, best_rmse = setup["best_config"]
    assert best_rmse < 5.0, (
        f"Best RMSE in sweep = {best_rmse:.3f} m, expected < 5.0 m"
    )


# ── 2. Extreme mistuning degrades performance ─────────────────────────────────

def test_very_low_q_worsens_rmse(setup):
    """
    Very low process noise (sigma_q = 0.0001 m/s²) makes the filter nearly
    ignore measurements — K ≈ 0 always — so the estimate relies almost
    entirely on integrating the noisy accelerometer.  This is near dead-
    reckoning and must produce higher RMSE than a well-tuned filter.

    Note: extremely HIGH sigma_q does NOT necessarily worsen RMSE on this
    system.  With only position measurements (no velocity sensor), a larger
    Q improves barometer tracking and reduces post-landing drift — the Phase 4
    sweep confirms the Phase 3 baseline sigma_q=0.5 was suboptimal.
    """
    traj    = setup["traj"]
    sensors = setup["sensors"]
    dt      = setup["dt"]

    # sigma_q=0.0001: K nearly zero → filter ignores sensors → near dead-reckoning
    kf_low     = make_filter(dt, 0.0001, BASELINE_R_SCALE)
    # sigma_q=5.0: filter appropriately trusts sensors → near-optimal per sweep
    kf_moderate = make_filter(dt, 5.0,   BASELINE_R_SCALE)

    r_low      = run_filter(traj, sensors, kf=kf_low)
    r_moderate = run_filter(traj, sensors, kf=kf_moderate)

    rmse_low      = float(np.sqrt(np.mean((r_low["pos"]      - traj["pos"])**2)))
    rmse_moderate = float(np.sqrt(np.mean((r_moderate["pos"] - traj["pos"])**2)))

    assert rmse_low > rmse_moderate, (
        f"Expected sigma_q=0.0001 (near dead-reckoning) to be worse than "
        f"sigma_q=5.0, but RMSE_low={rmse_low:.3f} <= RMSE_moderate={rmse_moderate:.3f}"
    )


def test_extreme_high_r_scale_worsens_rmse(setup):
    """
    Extreme measurement noise scale (r_scale = 100) means the filter assumes
    sensors are wildly noisy, so K → 0 and the filter ignores measurements —
    it degrades toward pure accelerometer dead-reckoning.  Must be worse than
    the balanced baseline.
    """
    traj    = setup["traj"]
    sensors = setup["sensors"]
    dt      = setup["dt"]

    kf_base    = make_filter(dt, BASELINE_SIGMA_Q, BASELINE_R_SCALE)
    kf_extreme = make_filter(dt, BASELINE_SIGMA_Q, 100.0)

    r_base    = run_filter(traj, sensors, kf=kf_base)
    r_extreme = run_filter(traj, sensors, kf=kf_extreme)

    rmse_base    = float(np.sqrt(np.mean((r_base["pos"]    - traj["pos"])**2)))
    rmse_extreme = float(np.sqrt(np.mean((r_extreme["pos"] - traj["pos"])**2)))

    assert rmse_extreme > rmse_base, (
        f"Expected r_scale=100 to be worse than baseline, "
        f"but RMSE_extreme={rmse_extreme:.3f} <= RMSE_base={rmse_base:.3f}"
    )


# ── 3. Regime ordering ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def case_runs():
    """Run all three illustrative tuning cases once, shared across tests."""
    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    results = run_tuning_cases(traj, sensors)
    return {"traj": traj, "results": results}


def _rmse(result: dict, traj: dict) -> float:
    return float(np.sqrt(np.mean((result["pos"] - traj["pos"])**2)))


def test_jittery_case_has_far_worse_velocity_than_near_optimal(case_runs):
    """
    The real cost of extreme jitter (K≈1) is not position RMSE — position
    stays anchored to the barometer and is often acceptable.  The cost is
    velocity estimation.

    When K≈1 the filter differentiates raw barometer noise (≈1 m std) at
    100 Hz to get velocity: δv ≈ δz_baro / dt ≈ 1 m / 0.01 s = 100 m/s of
    noise per step.  A near-optimal filter smooths these position samples via
    the predict step before extracting velocity, reducing that noise greatly.

    Require at least 5× higher velocity RMSE for the jittery case.
    """
    traj = case_runs["traj"]
    results = case_runs["results"]

    def vel_rmse(result):
        return float(np.sqrt(np.mean((result["vel"] - traj["vel"])**2)))

    jittery_vel_rmse    = vel_rmse(results["jittery"])
    near_opt_vel_rmse   = vel_rmse(results["near-optimal"])

    assert jittery_vel_rmse > near_opt_vel_rmse * 5.0, (
        f"Expected jittery vel RMSE ({jittery_vel_rmse:.2f} m/s) to be at least "
        f"5× near-optimal ({near_opt_vel_rmse:.2f} m/s)"
    )


def test_sluggish_case_worse_than_near_optimal(case_runs):
    """
    Sluggish configuration (sigma_q=0.001, r_scale=10.0): K ≈ 0 always,
    so the filter ignores GPS and barometer and relies almost entirely on
    integrating noisy accelerometer data — near dead-reckoning.  Its RMSE
    must be substantially higher than the near-optimal filter.
    """
    traj = case_runs["traj"]
    results = case_runs["results"]
    assert _rmse(results["sluggish"], traj) > _rmse(results["near-optimal"], traj), (
        "Sluggish case should have higher RMSE than near-optimal"
    )


# ── 4. Completeness ───────────────────────────────────────────────────────────

def test_run_tuning_cases_returns_all_cases(case_runs):
    """run_tuning_cases must return exactly one result per entry in TUNING_CASES."""
    assert set(case_runs["results"].keys()) == set(TUNING_CASES.keys()), (
        f"Expected keys {set(TUNING_CASES.keys())}, "
        f"got {set(case_runs['results'].keys())}"
    )


def test_case_results_have_finite_positions(case_runs):
    """
    Every filter case must produce a fully finite position array — no NaN
    from an update edge case, no Inf from numerical blow-up.
    """
    traj    = case_runs["traj"]
    results = case_runs["results"]
    for name, result in results.items():
        assert np.all(np.isfinite(result["pos"])), (
            f"Case '{name}' produced non-finite position values"
        )
        assert len(result["pos"]) == len(traj["t"]), (
            f"Case '{name}' position array has wrong length"
        )
