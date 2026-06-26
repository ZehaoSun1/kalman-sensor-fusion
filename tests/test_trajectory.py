"""
Sanity checks for Phase 0: ground truth trajectory generator.

Each test verifies a physical invariant that MUST hold if the simulation
is correct.  If any of these fail, the ground truth itself is wrong —
which would invalidate every phase built on top of it.
"""

import numpy as np
import pytest
from src.trajectory import (
    generate_trajectory,
    G,
    DEFAULT_MASS,
    DEFAULT_THRUST,
    DEFAULT_T_BURN,
    DEFAULT_C_DRAG,
)


def test_initial_conditions():
    """Rocket starts at rest, at ground level (altitude = 0, velocity = 0)."""
    traj = generate_trajectory()
    assert traj["pos"][0] == pytest.approx(0.0)
    assert traj["vel"][0] == pytest.approx(0.0)


def test_burnout_velocity():
    """
    During powered phase, acceleration is constant:
        a_powered = F_thrust / m - g

    Integrating from rest:  v_burnout = a_powered * t_burn

    RK4 with dt=0.001 s should match this analytical result within 0.5%.
    """
    dt = 0.001
    traj = generate_trajectory(dt=dt)
    burnout_idx = int(DEFAULT_T_BURN / dt)

    a_powered = DEFAULT_THRUST / DEFAULT_MASS - G      # constant accel during burn
    v_expected = a_powered * DEFAULT_T_BURN

    assert traj["vel"][burnout_idx] == pytest.approx(v_expected, rel=0.005)


def test_apogee_velocity_near_zero():
    """
    At apogee (peak altitude), vertical velocity must be zero — the rocket
    momentarily stops before falling back.  Allow 1 m/s tolerance for
    discrete timestep resolution.
    """
    traj = generate_trajectory()
    apogee_idx = int(np.argmax(traj["pos"]))
    assert abs(traj["vel"][apogee_idx]) < 1.0


def test_position_nonnegative():
    """Altitude must never be negative — the ground is at 0 m."""
    traj = generate_trajectory()
    assert np.all(traj["pos"] >= -0.05)   # 5 cm tolerance for final RK4 step


def test_powered_phase_acceleration_positive():
    """
    Net acceleration must be upward (positive) throughout the powered phase.
    Expected: a = thrust/mass - g = 20/0.5 - 9.81 = +30.19 m/s²
    """
    dt = 0.01
    traj = generate_trajectory(dt=dt)
    burn_end_idx = int(DEFAULT_T_BURN / dt)
    # Skip index 0 (launch-pad static) to avoid edge effects
    assert np.all(traj["accel"][1:burn_end_idx] > 0)


def test_coast_phase_acceleration_equals_neg_g():
    """
    Between burnout and apogee (still rising, no engine, no drag), the only
    force is gravity, so acceleration must equal -g.
    """
    dt = 0.01
    traj = generate_trajectory(dt=dt)
    burnout_idx = int(DEFAULT_T_BURN / dt)
    apogee_idx  = int(np.argmax(traj["pos"]))

    # Sample one point solidly in the coast phase
    mid_coast = (burnout_idx + apogee_idx) // 2
    assert traj["accel"][mid_coast] == pytest.approx(-G, abs=0.01)


def test_apogee_above_burnout_altitude():
    """
    The rocket keeps rising after engine cutoff (coast phase), so apogee
    must be higher than the altitude at burnout.
    """
    dt = 0.01
    traj = generate_trajectory(dt=dt)
    burnout_idx = int(DEFAULT_T_BURN / dt)
    apogee_idx  = int(np.argmax(traj["pos"]))

    assert apogee_idx > burnout_idx
    assert traj["pos"][apogee_idx] > traj["pos"][burnout_idx]


def test_array_lengths_consistent():
    """All returned arrays must have the same length as the time array."""
    traj = generate_trajectory(dt=0.01, t_max=25.0)
    n = len(traj["t"])
    assert len(traj["pos"])   == n
    assert len(traj["vel"])   == n
    assert len(traj["accel"]) == n


def test_timestep_spacing():
    """Time array must be evenly spaced at the requested dt."""
    dt = 0.05
    traj = generate_trajectory(dt=dt)
    diffs = np.diff(traj["t"])
    assert np.allclose(diffs, dt, atol=1e-10)
