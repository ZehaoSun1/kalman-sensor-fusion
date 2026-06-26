"""
Sanity checks for Phase 2: dead-reckoning (naive integration).

Tests verify two categories of invariants:
  1. Mechanical correctness — does the integrator implement Euler correctly?
  2. Physical behaviour  — does the error actually grow the way theory predicts?

The second category is the educational payload of Phase 2: proving that
integration of noise produces a growing, unbounded error.
"""

import numpy as np
import pytest
from src.trajectory import generate_trajectory
from src.sensors import simulate_all_sensors, AccelConfig
from src.dead_reckoning import dead_reckon, compute_errors


# ── Mechanical correctness ────────────────────────────────────────────────────

def test_initial_conditions_preserved():
    """
    Regardless of the accelerometer data, pos[0] and vel[0] must exactly
    equal the supplied initial conditions.
    """
    accel = np.ones(500) * 5.0
    dr    = dead_reckon(init_pos=10.0, init_vel=3.0, accel_meas=accel, dt=0.01)
    assert dr["pos"][0] == pytest.approx(10.0)
    assert dr["vel"][0] == pytest.approx(3.0)


def test_output_shapes_match_input():
    """Output arrays must have the same length as the accelerometer input."""
    n     = 300
    accel = np.zeros(n)
    dr    = dead_reckon(0.0, 0.0, accel, dt=0.01)
    assert len(dr["pos"]) == n
    assert len(dr["vel"]) == n


def test_zero_acceleration_gives_constant_velocity():
    """
    With zero acceleration and a non-zero initial velocity, position must
    grow linearly: p[k] = p[0] + v[0] * k * dt.
    """
    v0    = 5.0
    dt    = 0.01
    n     = 100
    accel = np.zeros(n)
    dr    = dead_reckon(init_pos=0.0, init_vel=v0, accel_meas=accel, dt=dt)

    expected_pos = np.arange(n) * v0 * dt
    assert np.allclose(dr["pos"], expected_pos, atol=1e-10)
    assert np.allclose(dr["vel"], v0, atol=1e-10)


def test_constant_acceleration_exact_euler():
    """
    For constant acceleration a, Euler integration gives:
        v[k] = v0 + k*a*dt
        p[k] = p0 + k*v0*dt + a*dt^2 * k*(k-1)/2

    Verify the implementation matches this formula exactly.
    """
    a0, v0, p0, dt = 10.0, 0.0, 0.0, 0.01
    n     = 200
    accel = np.full(n, a0)
    dr    = dead_reckon(p0, v0, accel, dt)

    k  = np.arange(n)
    expected_vel = v0 + k * a0 * dt
    expected_pos = p0 + k*v0*dt + a0 * dt**2 * k*(k-1)/2

    assert np.allclose(dr["vel"], expected_vel, atol=1e-10)
    assert np.allclose(dr["pos"], expected_pos, atol=1e-10)


def test_compute_errors_signs_and_shapes():
    """Error = estimate - truth; shapes must match input."""
    traj    = generate_trajectory(dt=0.01, t_max=5.0)
    sensors = simulate_all_sensors(traj, seed=0)
    dt      = float(traj["t"][1] - traj["t"][0])
    dr      = dead_reckon(traj["pos"][0], traj["vel"][0],
                          sensors["accel"]["measurement"], dt)
    errs    = compute_errors(dr, traj)

    assert errs["pos_error"].shape == traj["pos"].shape
    assert errs["vel_error"].shape == traj["vel"].shape
    assert np.allclose(errs["pos_error"], dr["pos"] - traj["pos"])


# ── Physical behaviour: error must grow over time ─────────────────────────────

def test_noise_causes_growing_position_error():
    """
    With noise-only (bias disabled), the position error standard deviation
    must grow over time.

    Theory: std(δp) grows as t^(3/2) for a double-integrated white noise.
    Check: std of error over many seeds at t=T is greater than at t=T/2.
    """
    traj      = generate_trajectory(dt=0.01, t_max=20.0)
    dt        = float(traj["t"][1] - traj["t"][0])
    n         = len(traj["t"])
    n_runs    = 100
    # Noise only: set bias_drift_std to nearly zero
    cfg       = AccelConfig(noise_std=0.05, bias_drift_std=1e-9)

    errors    = np.zeros((n_runs, n))
    for seed in range(n_runs):
        sens = simulate_all_sensors(traj, seed=seed, accel_cfg=cfg)
        dr   = dead_reckon(traj["pos"][0], traj["vel"][0],
                           sens["accel"]["measurement"], dt)
        errors[seed] = dr["pos"] - traj["pos"]

    mid_idx  = n // 2
    end_idx  = n - 1
    std_mid  = errors[:, mid_idx].std()
    std_end  = errors[:, end_idx].std()

    assert std_end > std_mid, (
        f"Error std at end ({std_end:.4f} m) should exceed mid ({std_mid:.4f} m)"
    )


def test_constant_bias_causes_quadratic_position_error():
    """
    A fixed accelerometer bias b causes a position error that grows as:
        δp(t) ≈ 0.5 * b * t²

    Check: error at t=T is roughly 4× the error at t=T/2 (quadratic scaling).
    Tolerance is generous (factor of 3–5×) because Euler integration
    introduces its own small first-order error.
    """
    traj = generate_trajectory(dt=0.01, t_max=20.0)
    dt   = float(traj["t"][1] - traj["t"][0])
    n    = len(traj["t"])
    b    = 0.5  # m/s² — large constant bias for a clear signal

    # Inject bias into the true acceleration
    biased_accel = traj["accel"] + b
    dr   = dead_reckon(traj["pos"][0], traj["vel"][0], biased_accel, dt)
    errs = (dr["pos"] - traj["pos"])

    mid_idx = n // 2
    err_mid = abs(errs[mid_idx])
    err_end = abs(errs[-1])

    # Error at end should be ~4× error at midpoint (t doubles → error quadruples)
    ratio = err_end / err_mid
    assert 2.5 < ratio < 6.0, (
        f"Expected ~4× growth for constant bias, got {ratio:.2f}×"
    )


def test_error_grows_with_real_sensors():
    """
    With realistic sensor noise (seed=42), the absolute position error at
    the end of the flight must exceed the error at the midpoint of the flight.
    This is the fundamental empirical claim of Phase 2.
    """
    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])
    n       = len(traj["t"])

    dr   = dead_reckon(traj["pos"][0], traj["vel"][0],
                       sensors["accel"]["measurement"], dt)
    errs = compute_errors(dr, traj)

    mid_pos_err = abs(errs["pos_error"][n // 2])
    end_pos_err = abs(errs["pos_error"][-1])

    assert end_pos_err > mid_pos_err, (
        "Error should be larger at the end than the middle of the flight"
    )


def test_dead_reckoning_rmse_positive():
    """RMSE must be strictly positive — noise cannot cancel perfectly."""
    traj    = generate_trajectory(dt=0.01, t_max=10.0)
    sensors = simulate_all_sensors(traj, seed=1)
    dt      = float(traj["t"][1] - traj["t"][0])
    dr      = dead_reckon(traj["pos"][0], traj["vel"][0],
                          sensors["accel"]["measurement"], dt)
    errs    = compute_errors(dr, traj)
    assert errs["pos_rmse"] > 0.0
    assert errs["vel_rmse"] > 0.0
