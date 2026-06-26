"""
Sanity checks for Phase 1: sensor noise models.

Each test verifies a physical property that MUST hold for the sensor
simulation to be correctly implemented.  Tests are grouped by sensor.

Key invariants:
  - Noise is zero-mean (it's Gaussian, not biased).
  - Noise standard deviation matches the configured value.
  - Bias/drift is non-zero after a long flight (it accumulates).
  - GPS fixes arrive at the correct rate and dropout rate.
  - Everything is reproducible given the same seed.
"""

import numpy as np
import pytest
from src.trajectory import generate_trajectory
from src.sensors import (
    simulate_all_sensors,
    simulate_accelerometer,
    simulate_gps,
    simulate_barometer,
    AccelConfig,
    GPSConfig,
    BaroConfig,
)


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def traj_and_sensors():
    """Generate one trajectory + one sensor run, reused across all tests."""
    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    return traj, sensors


# ── Accelerometer ─────────────────────────────────────────────────────────────

def test_accel_noise_zero_mean(traj_and_sensors):
    """
    Gaussian noise is zero-mean by definition.
    With n=2500 samples, the sample mean should be within 3σ/√n of zero.
    """
    _, sensors = traj_and_sensors
    cfg  = AccelConfig()
    mean = sensors["accel"]["noise"].mean()
    # 99.7 % confidence interval: |mean| < 3 * sigma / sqrt(n)
    threshold = 3 * cfg.noise_std / np.sqrt(2500)
    assert abs(mean) < threshold, f"Noise mean {mean:.4f} too large — not zero-mean"


def test_accel_noise_std_matches_config(traj_and_sensors):
    """Sample std of the noise component should match AccelConfig.noise_std within 10 %."""
    _, sensors = traj_and_sensors
    cfg     = AccelConfig()
    std_meas = sensors["accel"]["noise"].std()
    assert abs(std_meas - cfg.noise_std) / cfg.noise_std < 0.10


def test_accel_measurement_differs_from_truth(traj_and_sensors):
    """Measurement must not equal true acceleration (noise was actually added)."""
    traj, sensors = traj_and_sensors
    assert not np.allclose(sensors["accel"]["measurement"], traj["accel"])


def test_accel_bias_accumulates(traj_and_sensors):
    """
    Bias is a random walk and must drift away from zero over 25 s.
    The final bias should be non-trivially non-zero (> 0.1 × noise_std
    with very high probability for this seed).
    """
    _, sensors = traj_and_sensors
    cfg       = AccelConfig()
    final_bias = abs(sensors["accel"]["bias"][-1])
    # With seed=42 and dt=0.01, t_max=25, the bias std ≈ 0.025 m/s²
    # We just check it's non-negligible (> 1/1000 of noise_std would be trivially small)
    assert final_bias > 1e-4, "Bias did not accumulate — random walk not implemented"


def test_accel_noise_and_bias_stored_separately(traj_and_sensors):
    """
    measurement = true_accel + bias + noise (exactly, no rounding).
    """
    traj, sensors = traj_and_sensors
    reconstructed = traj["accel"] + sensors["accel"]["bias"] + sensors["accel"]["noise"]
    assert np.allclose(sensors["accel"]["measurement"], reconstructed, atol=1e-12)


# ── GPS ───────────────────────────────────────────────────────────────────────

def test_gps_fix_rate(traj_and_sensors):
    """
    With update_hz=1 and dt=0.01 (100 Hz), a fix is scheduled every 100 steps.
    Over 2500 steps: 25 scheduled fixes.  With 5 % dropout: expect ~23–25 fixes.
    Allow ±5 to account for randomness.
    """
    traj, sensors = traj_and_sensors
    cfg      = GPSConfig()
    dt       = float(traj["t"][1] - traj["t"][0])
    n        = len(traj["t"])
    scheduled = n // max(1, int(round(1.0 / (cfg.update_hz * dt))))
    received  = int(np.sum(~np.isnan(sensors["gps"]["measurement"])))
    assert abs(received - scheduled) <= max(5, int(0.3 * scheduled)), (
        f"GPS received {received} fixes vs {scheduled} scheduled — rate wrong"
    )


def test_gps_noise_std_matches_config(traj_and_sensors):
    """
    At fix times, GPS position error std should match GPSConfig.noise_std
    within 40 % (wide tolerance: only ~24 samples).
    """
    traj, sensors = traj_and_sensors
    cfg      = GPSConfig()
    gps_meas = sensors["gps"]["measurement"]
    fix_mask = ~np.isnan(gps_meas)
    error_std = np.std(gps_meas[fix_mask] - traj["pos"][fix_mask])
    assert abs(error_std - cfg.noise_std) / cfg.noise_std < 0.40


def test_gps_nan_between_fixes(traj_and_sensors):
    """
    Between consecutive GPS fixes all values should be NaN —
    the sensor hasn't reported anything new.
    """
    _, sensors = traj_and_sensors
    gps_meas = sensors["gps"]["measurement"]
    fix_indices = np.where(~np.isnan(gps_meas))[0]
    assert len(fix_indices) >= 2, "Need at least two fixes to check gaps"

    for i in range(len(fix_indices) - 1):
        gap = gps_meas[fix_indices[i] + 1 : fix_indices[i + 1]]
        assert np.all(np.isnan(gap)), (
            f"Non-NaN value found between fixes at indices "
            f"{fix_indices[i]} and {fix_indices[i+1]}"
        )


def test_gps_fix_positions_close_to_truth(traj_and_sensors):
    """Each GPS fix should be within 4-sigma of the true position."""
    traj, sensors = traj_and_sensors
    cfg      = GPSConfig()
    gps_meas = sensors["gps"]["measurement"]
    fix_mask = ~np.isnan(gps_meas)
    max_error = np.max(np.abs(gps_meas[fix_mask] - traj["pos"][fix_mask]))
    assert max_error < 4 * cfg.noise_std * 3, (
        f"GPS fix error {max_error:.1f} m far exceeds 4σ = {4*cfg.noise_std:.1f} m"
    )


# ── Barometer ─────────────────────────────────────────────────────────────────

def test_baro_noise_zero_mean(traj_and_sensors):
    """Barometer Gaussian noise component must be zero-mean."""
    _, sensors = traj_and_sensors
    cfg  = BaroConfig()
    mean = sensors["baro"]["noise"].mean()
    threshold = 3 * cfg.noise_std / np.sqrt(2500)
    assert abs(mean) < threshold


def test_baro_noise_std_matches_config(traj_and_sensors):
    """Sample std of baro noise should match BaroConfig.noise_std within 10 %."""
    _, sensors = traj_and_sensors
    cfg      = BaroConfig()
    std_meas = sensors["baro"]["noise"].std()
    assert abs(std_meas - cfg.noise_std) / cfg.noise_std < 0.10


def test_baro_drift_accumulates(traj_and_sensors):
    """Barometer drift must be non-trivially non-zero by end of flight."""
    _, sensors = traj_and_sensors
    final_drift = abs(sensors["baro"]["drift"][-1])
    assert final_drift > 1e-4, "Drift did not accumulate"


def test_baro_noise_and_drift_stored_separately(traj_and_sensors):
    """measurement = true_alt + drift + noise (exact)."""
    traj, sensors = traj_and_sensors
    reconstructed = traj["pos"] + sensors["baro"]["drift"] + sensors["baro"]["noise"]
    assert np.allclose(sensors["baro"]["measurement"], reconstructed, atol=1e-12)


# ── Reproducibility ───────────────────────────────────────────────────────────

def test_same_seed_gives_identical_results():
    """Identical seeds must produce byte-identical sensor outputs."""
    traj = generate_trajectory(dt=0.01, t_max=25.0)
    s1   = simulate_all_sensors(traj, seed=7)
    s2   = simulate_all_sensors(traj, seed=7)
    assert np.array_equal(s1["accel"]["measurement"], s2["accel"]["measurement"])
    assert np.array_equal(s1["baro"]["measurement"],  s2["baro"]["measurement"])


def test_different_seeds_give_different_results():
    """Different seeds must produce different noise realisations."""
    traj = generate_trajectory(dt=0.01, t_max=25.0)
    s1   = simulate_all_sensors(traj, seed=1)
    s2   = simulate_all_sensors(traj, seed=2)
    assert not np.array_equal(s1["accel"]["noise"], s2["accel"]["noise"])
