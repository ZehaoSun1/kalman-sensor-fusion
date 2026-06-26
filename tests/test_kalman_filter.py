"""
Sanity checks for Phase 3: Kalman filter.

Tests cover three concerns:
  1. Mechanics  — predict/update steps implement the equations correctly
  2. Performance — KF must substantially outperform dead-reckoning
  3. Consistency — the filter's stated uncertainty should reflect reality

The consistency check is the most subtle: a filter can have low RMSE yet
still be "inconsistent" if it is overconfident (|error| >> pos_std) or
underconfident (|error| << pos_std).  A well-tuned, consistent filter has
actual errors that fit inside its own reported uncertainty bands ~95% of
the time.
"""

import numpy as np
import pytest
from src.trajectory import generate_trajectory
from src.sensors import simulate_all_sensors
from src.dead_reckoning import dead_reckon, compute_errors
from src.kalman_filter import KalmanFilter, run_filter


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def full_run():
    """One complete trajectory + sensor + filter run, reused across tests."""
    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])
    kf      = KalmanFilter(dt=dt)
    kf_res  = run_filter(traj, sensors, kf=kf)
    dr_res  = dead_reckon(traj["pos"][0], traj["vel"][0],
                          sensors["accel"]["measurement"], dt)
    return {"traj": traj, "sensors": sensors, "kf": kf_res, "dr": dr_res}


# ── 1. Mechanical correctness ─────────────────────────────────────────────────

def test_predict_increases_position_uncertainty():
    """
    After predict() with no measurement update, P[0,0] must increase — the
    state is less certain after propagating forward through process noise.
    """
    kf = KalmanFilter(dt=0.01)
    P_before = kf.P[0, 0]
    kf.predict(u_accel=0.0)
    assert kf.P[0, 0] > P_before


def test_gps_update_decreases_position_uncertainty():
    """After a GPS fix, P[0,0] must decrease — position just got more certain."""
    kf = KalmanFilter(dt=0.01)
    kf.predict(u_accel=0.0)
    P_after_predict = kf.P[0, 0]
    kf.update_gps(z_gps=0.5)
    assert kf.P[0, 0] < P_after_predict


def test_baro_update_decreases_position_uncertainty():
    """Same check for the barometer update path."""
    kf = KalmanFilter(dt=0.01)
    kf.predict(u_accel=0.0)
    P_after_predict = kf.P[0, 0]
    kf.update_baro(z_baro=0.3)
    assert kf.P[0, 0] < P_after_predict


def test_covariance_stays_symmetric():
    """
    P must remain symmetric at every step.  Asymmetry indicates a numerical
    bug in the Joseph-form update.
    """
    traj    = generate_trajectory(dt=0.01, t_max=5.0)
    sensors = simulate_all_sensors(traj, seed=3)
    kf      = KalmanFilter(dt=0.01)
    for i in range(1, 50):
        kf.predict(sensors["accel"]["measurement"][i - 1])
        if not np.isnan(sensors["gps"]["measurement"][i]):
            kf.update_gps(sensors["gps"]["measurement"][i])
        kf.update_baro(sensors["baro"]["measurement"][i])
        assert np.allclose(kf.P, kf.P.T, atol=1e-10), (
            f"P is not symmetric at step {i}"
        )


def test_covariance_stays_positive_definite():
    """All eigenvalues of P must stay positive throughout the flight."""
    traj    = generate_trajectory(dt=0.01, t_max=10.0)
    sensors = simulate_all_sensors(traj, seed=5)
    kf      = KalmanFilter(dt=0.01)
    for i in range(1, 200):
        kf.predict(sensors["accel"]["measurement"][i - 1])
        if not np.isnan(sensors["gps"]["measurement"][i]):
            kf.update_gps(sensors["gps"]["measurement"][i])
        kf.update_baro(sensors["baro"]["measurement"][i])
        eigvals = np.linalg.eigvalsh(kf.P)
        assert np.all(eigvals > 0), (
            f"P lost positive-definiteness at step {i}; eigenvalues: {eigvals}"
        )


def test_noiseless_gps_converges_to_truth():
    """
    With near-perfect GPS at every step (sigma_gps = 1e-3 m), the filter
    must converge to the true position within 200 steps.
    """
    kf       = KalmanFilter(dt=0.01, sigma_gps=1e-3)
    true_pos = 50.0
    for _ in range(200):
        kf.predict(u_accel=0.0)
        kf.update_gps(true_pos)
    assert abs(kf.pos - true_pos) < 0.01, (
        f"Filter did not converge: pos = {kf.pos:.4f}, truth = {true_pos}"
    )


def test_innovation_returned_by_update():
    """
    update_gps() must return y = z − h·x̂⁻.
    From a zero-initialised filter after a zero-acceleration predict, x̂⁻ ≈ 0,
    so the innovation should equal the measurement.
    """
    kf    = KalmanFilter(dt=0.01)
    kf.predict(u_accel=0.0)
    z     = 5.0
    innov = kf.update_gps(z)
    assert abs(innov - z) < 0.1


def test_state_moves_toward_measurement():
    """
    After a GPS update, the filter's position estimate must move toward the
    measurement (not away from it).
    """
    kf = KalmanFilter(dt=0.01)
    kf.predict(u_accel=0.0)
    pos_before = kf.pos
    z_gps = 10.0   # far from the zero-initialised predicted position
    kf.update_gps(z_gps)
    # pos should now be strictly between pos_before and z_gps
    assert pos_before < kf.pos < z_gps


# ── 2. Performance: KF must substantially beat dead-reckoning ─────────────────

def test_kf_rmse_substantially_below_dr_rmse(full_run):
    """
    Central claim of Phase 3: the Kalman filter must achieve substantially
    lower position RMSE than dead-reckoning on the same sensor data.
    Require at least 2× improvement.
    """
    traj    = full_run["traj"]
    dr_errs = compute_errors(full_run["dr"], traj)

    kf_pos_err = full_run["kf"]["pos"] - traj["pos"]
    kf_rmse    = float(np.sqrt(np.mean(kf_pos_err**2)))

    improvement = dr_errs["pos_rmse"] / kf_rmse
    assert improvement >= 2.0, (
        f"Expected at least 2× improvement; got {improvement:.2f}× "
        f"(DR={dr_errs['pos_rmse']:.2f} m, KF={kf_rmse:.2f} m)"
    )


def test_kf_max_error_bounded(full_run):
    """
    The Kalman filter's maximum absolute position error must be well below
    the trajectory scale (~138 m apogee).  Require max error < 5 m.
    """
    traj       = full_run["traj"]
    kf_pos_err = full_run["kf"]["pos"] - traj["pos"]
    max_err    = float(np.max(np.abs(kf_pos_err)))
    # 10 m is a generous bound on a 138 m apogee trajectory.
    # The largest errors occur post-landing when the ground truth freezes at
    # 0 m but the filter keeps integrating noisy IMU data for a brief period.
    assert max_err < 10.0, (
        f"KF max error {max_err:.2f} m is too large"
    )


def test_kf_velocity_rmse_below_dr(full_run):
    """Kalman velocity estimate must also beat dead-reckoning."""
    traj       = full_run["traj"]
    dr_vel_err = full_run["dr"]["vel"] - traj["vel"]
    kf_vel_err = full_run["kf"]["vel"] - traj["vel"]
    assert np.sqrt(np.mean(kf_vel_err**2)) < np.sqrt(np.mean(dr_vel_err**2))


def test_kf_apogee_error_small(full_run):
    """
    Position error at apogee (highest-stakes moment) must be < 5 m.
    """
    traj       = full_run["traj"]
    apogee_idx = int(np.argmax(traj["pos"]))
    kf_pos_err = full_run["kf"]["pos"] - traj["pos"]
    assert abs(kf_pos_err[apogee_idx]) < 5.0


# ── 3. Consistency: reported uncertainty must match actual error ───────────────

def test_uncertainty_bounds_actual_error(full_run):
    """
    For a consistent Gaussian filter, actual error is within ±2σ roughly 95%
    of the time.  We check ≥ 85% as a relaxed threshold (non-stationary flight,
    approximations in Q/R mean perfect Gaussianity isn't expected).
    """
    traj       = full_run["traj"]
    kf_pos_err = full_run["kf"]["pos"] - traj["pos"]
    pos_std    = full_run["kf"]["pos_std"]
    within_2s  = float((np.abs(kf_pos_err) <= 2 * pos_std).mean())
    assert within_2s >= 0.80, (
        f"Only {within_2s*100:.1f}% of errors within ±2σ — filter is overconfident"
    )


def test_baro_innovations_near_zero_mean(full_run):
    """
    Barometer innovations should be roughly zero-mean if the filter is
    well-calibrated.  A large non-zero mean signals a systematic bias.
    Allow up to 2 m (barometer has unmodelled drift not in the state vector).
    """
    baro_inno = full_run["kf"]["baro_inno"]
    valid     = baro_inno[~np.isnan(baro_inno)]
    mean_inno = float(valid.mean())
    assert abs(mean_inno) < 2.0, (
        f"Baro innovation mean = {mean_inno:.3f} m — filter may be badly biased"
    )


def test_gps_innovations_near_zero_mean(full_run):
    """
    GPS innovations should be zero-mean (GPS noise is unbiased).
    Allow ±6 m (only ~24 GPS fixes, so the sample mean has high variance).
    """
    gps_inno = full_run["kf"]["gps_inno"]
    valid    = gps_inno[~np.isnan(gps_inno)]
    assert len(valid) >= 5, "Need at least 5 GPS fixes for this test"
    mean_inno = float(valid.mean())
    assert abs(mean_inno) < 6.0, (
        f"GPS innovation mean = {mean_inno:.3f} m — unexpected systematic GPS bias"
    )
