"""
Sanity checks for Phase 5: Extended Kalman Filter.

Tests cover four concerns:

  1. Jacobian correctness — analytical dP/dh must match a numerical finite-
     difference estimate to within floating-point tolerance.

  2. Mechanical correctness — predict, update, covariance properties that
     must hold for any well-implemented EKF.

  3. Equivalence to linear KF — when the measurement model IS linear (GPS),
     the EKF update must produce the same result as the linear KF.

  4. Performance — EKF position RMSE must be comparable to the linear KF's
     on the same flight (within 2×), and the reported uncertainty must bracket
     the actual error most of the time.
"""

import numpy as np
import pytest

from src.trajectory import generate_trajectory
from src.sensors import simulate_all_sensors
from src.kalman_filter import KalmanFilter, run_filter
from src.ekf import (
    ExtendedKalmanFilter,
    run_ekf,
    simulate_pressure_sensor,
    altitude_to_pressure,
    pressure_to_altitude,
    barometric_jacobian,
    ISA_P0,
    PRESSURE_NOISE_STD,
)


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def full_run():
    """Full 25-second flight with both EKF and linear KF, reused across tests."""
    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])
    P_meas  = simulate_pressure_sensor(traj, seed=42)

    ekf        = ExtendedKalmanFilter(dt=dt)
    ekf_result = run_ekf(traj, sensors, P_meas, ekf=ekf)

    # Linear KF with same sigma_q for fair comparison
    kf       = KalmanFilter(dt=dt, sigma_q=6.1)
    kf_result = run_filter(traj, sensors, kf=kf)

    return {
        "traj": traj, "sensors": sensors, "dt": dt,
        "P_meas": P_meas,
        "ekf": ekf_result, "kf": kf_result,
    }


# ── 1. Jacobian correctness ───────────────────────────────────────────────────

@pytest.mark.parametrize("h", [0.0, 50.0, 138.0, 500.0, 1000.0])
def test_jacobian_matches_finite_difference(h):
    """
    Analytical dP/dh must match the central-difference numerical derivative
    to within 1e-4 relative error at representative altitudes.
    """
    x       = np.array([h, 5.0])         # velocity shouldn't matter
    eps     = 1e-3                        # metres

    analytical = barometric_jacobian(x)[0]

    # Central finite difference of the measurement function
    x_hi  = np.array([h + eps, 5.0])
    x_lo  = np.array([h - eps, 5.0])
    numerical = (altitude_to_pressure(x_hi[0]) - altitude_to_pressure(x_lo[0])) / (2 * eps)

    rel_err = abs(analytical - numerical) / abs(numerical)
    assert rel_err < 1e-4, (
        f"Jacobian mismatch at h={h} m: analytical={analytical:.6f}, "
        f"numerical={numerical:.6f}, rel_err={rel_err:.2e}"
    )


def test_jacobian_velocity_component_is_zero():
    """Pressure depends only on altitude, so the velocity Jacobian must be 0."""
    for h in [0.0, 50.0, 138.0]:
        x = np.array([h, 999.0])   # extreme velocity — should not affect Jacobian
        assert barometric_jacobian(x)[1] == 0.0, (
            f"Velocity Jacobian component must be zero at h={h} m"
        )


def test_jacobian_magnitude_decreases_with_altitude():
    """
    |dP/dh| must decrease monotonically with altitude in the troposphere:
    the atmosphere gets thinner so pressure drops more slowly per metre.
    """
    altitudes = [0.0, 100.0, 500.0, 1000.0, 3000.0]
    J_values  = [abs(barometric_jacobian(np.array([h, 0.0]))[0]) for h in altitudes]
    for i in range(len(J_values) - 1):
        assert J_values[i] > J_values[i + 1], (
            f"|dP/dh| should decrease with altitude, but "
            f"|dP/dh|({altitudes[i]} m) = {J_values[i]:.4f} <= "
            f"|dP/dh|({altitudes[i+1]} m) = {J_values[i+1]:.4f}"
        )


def test_altitude_pressure_roundtrip():
    """altitude_to_pressure and pressure_to_altitude must be inverses."""
    for h in [0.0, 50.0, 138.0, 500.0]:
        P          = altitude_to_pressure(h)
        h_roundtrip = pressure_to_altitude(P)
        assert abs(h_roundtrip - h) < 1e-6, (
            f"Roundtrip failed at h={h} m: got {h_roundtrip:.6f} m"
        )


# ── 2. Mechanical correctness ─────────────────────────────────────────────────

def test_predict_increases_position_uncertainty():
    """After predict() with no update, P[0,0] must grow (process noise adds uncertainty)."""
    ekf = ExtendedKalmanFilter(dt=0.01)
    P_before = ekf.P[0, 0]
    ekf.predict(u_accel=0.0)
    assert ekf.P[0, 0] > P_before


def test_baro_pressure_update_decreases_uncertainty():
    """A pressure measurement must decrease P[0,0]."""
    ekf = ExtendedKalmanFilter(dt=0.01)
    ekf.predict(u_accel=0.0)
    P_after_predict = ekf.P[0, 0]
    z_P = altitude_to_pressure(0.5)   # pressure at 0.5 m altitude
    ekf.update_baro_pressure(z_P)
    assert ekf.P[0, 0] < P_after_predict


def test_gps_update_decreases_uncertainty():
    """A GPS measurement must decrease P[0,0]."""
    ekf = ExtendedKalmanFilter(dt=0.01)
    ekf.predict(u_accel=0.0)
    P_after_predict = ekf.P[0, 0]
    ekf.update_gps(z_gps=0.5)
    assert ekf.P[0, 0] < P_after_predict


def test_covariance_stays_symmetric():
    """P must remain symmetric throughout the flight (numerical stability check)."""
    traj    = generate_trajectory(dt=0.01, t_max=5.0)
    sensors = simulate_all_sensors(traj, seed=7)
    P_meas  = simulate_pressure_sensor(traj, seed=7)
    ekf     = ExtendedKalmanFilter(dt=0.01)
    ekf.x   = np.array([traj["pos"][0], traj["vel"][0]])
    for i in range(1, 200):
        ekf.predict(sensors["accel"]["measurement"][i - 1])
        if not np.isnan(sensors["gps"]["measurement"][i]):
            ekf.update_gps(sensors["gps"]["measurement"][i])
        ekf.update_baro_pressure(P_meas[i])
        assert np.allclose(ekf.P, ekf.P.T, atol=1e-10), (
            f"P is not symmetric at step {i}"
        )


def test_covariance_stays_positive_definite():
    """All eigenvalues of P must stay positive throughout the flight."""
    traj    = generate_trajectory(dt=0.01, t_max=10.0)
    sensors = simulate_all_sensors(traj, seed=8)
    P_meas  = simulate_pressure_sensor(traj, seed=8)
    ekf     = ExtendedKalmanFilter(dt=0.01)
    ekf.x   = np.array([traj["pos"][0], traj["vel"][0]])
    for i in range(1, 300):
        ekf.predict(sensors["accel"]["measurement"][i - 1])
        if not np.isnan(sensors["gps"]["measurement"][i]):
            ekf.update_gps(sensors["gps"]["measurement"][i])
        ekf.update_baro_pressure(P_meas[i])
        eigvals = np.linalg.eigvalsh(ekf.P)
        assert np.all(eigvals > 0), (
            f"P lost positive-definiteness at step {i}; eigenvalues: {eigvals}"
        )


def test_state_moves_toward_gps_measurement():
    """After a GPS update, the EKF position must move toward the measurement."""
    ekf = ExtendedKalmanFilter(dt=0.01)
    ekf.predict(u_accel=0.0)
    pos_before = ekf.pos
    z_gps = 10.0
    ekf.update_gps(z_gps)
    assert pos_before < ekf.pos < z_gps


# ── 3. Equivalence to linear KF for linear measurements ──────────────────────

def test_ekf_gps_matches_linear_kf_gps():
    """
    When the measurement is linear (GPS), the EKF update must produce the
    same result as the linear KF update on the same input state.
    Both use h(x) = [1,0]·x, so H is constant and the updates are identical.
    """
    z_gps = 15.0
    P0    = np.array([[0.5, 0.01], [0.01, 0.1]])
    x0    = np.array([12.0, 2.0])

    # EKF
    ekf   = ExtendedKalmanFilter(dt=0.01)
    ekf.x = x0.copy()
    ekf.P = P0.copy()
    ekf.update_gps(z_gps)

    # Linear KF
    kf    = KalmanFilter(dt=0.01)
    kf.x  = x0.copy()
    kf.P  = P0.copy()
    kf.update_gps(z_gps)

    assert np.allclose(ekf.x, kf.x, atol=1e-10), (
        f"GPS updates diverged: EKF x={ekf.x}, KF x={kf.x}"
    )
    assert np.allclose(ekf.P, kf.P, atol=1e-10), (
        f"GPS covariance updates diverged"
    )


def test_jacobian_varies_across_flight(full_run):
    """
    The EKF's recorded Jacobian must not be constant across the flight.
    A constant Jacobian would mean the EKF is not actually re-linearising —
    it would be equivalent to a linear KF with a fixed H.
    """
    jacobian = full_run["ekf"]["jacobian"]
    # Exclude the post-landing plateau where altitude ≈ 0 and J ≈ constant
    in_flight_idx = full_run["traj"]["pos"] > 1.0
    J_flight = jacobian[in_flight_idx]
    assert J_flight.max() - J_flight.min() > 0.01, (
        "Jacobian appears constant — EKF may not be re-linearising each step"
    )


# ── 4. Performance ────────────────────────────────────────────────────────────

def test_ekf_rmse_reasonable(full_run):
    """
    EKF position RMSE must be well below 5 m on a 138 m apogee trajectory.
    """
    traj        = full_run["traj"]
    ekf_pos_err = full_run["ekf"]["pos"] - traj["pos"]
    rmse        = float(np.sqrt(np.mean(ekf_pos_err**2)))
    assert rmse < 5.0, f"EKF RMSE = {rmse:.3f} m, expected < 5.0 m"


def test_ekf_rmse_comparable_to_linear_kf(full_run):
    """
    EKF and linear KF operate on sensors with equivalent noise.  The EKF's
    RMSE must be within 2× of the linear KF's — they should be competitive.
    (The linear KF can even edge out the EKF here since the nonlinearity
    is mild at 138 m, so we only require similarity, not EKF superiority.)
    """
    traj        = full_run["traj"]
    kf_pos_err  = full_run["kf"]["pos"]  - traj["pos"]
    ekf_pos_err = full_run["ekf"]["pos"] - traj["pos"]
    kf_rmse     = float(np.sqrt(np.mean(kf_pos_err**2)))
    ekf_rmse    = float(np.sqrt(np.mean(ekf_pos_err**2)))

    ratio = ekf_rmse / kf_rmse if kf_rmse > 0 else float("inf")
    assert ratio < 2.0, (
        f"EKF RMSE ({ekf_rmse:.3f} m) is more than 2× the linear KF "
        f"({kf_rmse:.3f} m) — the two should be competitive"
    )


def test_ekf_uncertainty_covers_actual_error(full_run):
    """
    For a well-calibrated EKF the actual error should fall inside ±2σ at
    least 80 % of the time (relaxed from the Gaussian 95 % due to
    approximations in Q and the mild nonlinearity).
    """
    traj        = full_run["traj"]
    ekf_pos_err = full_run["ekf"]["pos"] - traj["pos"]
    pos_std     = full_run["ekf"]["pos_std"]
    within_2s   = float((np.abs(ekf_pos_err) <= 2 * pos_std).mean())
    assert within_2s >= 0.80, (
        f"Only {within_2s*100:.1f}% of errors within ±2σ — filter may be overconfident"
    )


def test_pressure_sensor_noise_correct_magnitude():
    """
    Simulated pressure measurements should have noise consistent with
    PRESSURE_NOISE_STD.  Check that the empirical std of (z_P - true_P)
    is within 20% of the configured value.
    """
    traj   = generate_trajectory(dt=0.01, t_max=25.0)
    P_meas = simulate_pressure_sensor(traj, seed=0)
    P_true = np.vectorize(altitude_to_pressure)(traj["pos"])
    noise  = P_meas - P_true
    assert abs(noise.std() - PRESSURE_NOISE_STD) / PRESSURE_NOISE_STD < 0.20, (
        f"Pressure noise std = {noise.std():.2f} Pa, "
        f"expected ≈ {PRESSURE_NOISE_STD} Pa"
    )
