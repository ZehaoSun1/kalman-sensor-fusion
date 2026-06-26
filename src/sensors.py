"""
Phase 1: Sensor noise models.

Takes the ground-truth trajectory arrays and returns corrupted versions that
mimic what each real sensor would actually report.

Two fundamentally different error sources are modelled:
  - Noise  : zero-mean, random, independent sample-to-sample.
             Shows up as high-frequency jitter.  Averages toward zero
             if you collect enough samples.
  - Bias   : a slowly-drifting systematic offset that is the SAME sign
             for many seconds.  Does NOT average out — it accumulates
             into a growing, one-sided error over time.

Noise specifications (loosely based on consumer-grade datasheets):
  Accelerometer : InvenSense MPU-6050
                  noise density ≈ 400 μg/√Hz
                  → at 100 Hz sampling: σ ≈ 400e-6 × 9.81 × √50 ≈ 0.028 m/s²
                  → we use 0.05 m/s² (adds margin for vibration/mounting)
                  Source: MPU-6050 Product Specification Rev 3.4, Table 1

  GPS           : u-blox NEO-6M
                  CEP ≈ 2.5 m (50th-percentile circular error)
                  → 1-sigma position noise σ ≈ CEP / 1.177 ≈ 2.1 m
                  → we use 3 m (adds margin for multipath/satellite geometry)
                  update rate: up to 5 Hz; we use 1 Hz (typical outdoor default)
                  Source: u-blox NEO-6 Data Sheet, UBX-09005699-R09, Table 3

  Barometer     : Bosch BMP280
                  RMS noise ≈ 0.12 hPa → ≈ 1 m altitude at sea level
                  Source: BMP280 Data Sheet BST-BMP280-DS001-19, Table 4
"""

import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Optional
from pathlib import Path


# ── Sensor configuration dataclasses ─────────────────────────────────────────

@dataclass
class AccelConfig:
    """
    Accelerometer (IMU) noise parameters.

    noise_std      : 1-sigma Gaussian white noise per sample (m/s²)
    bias_drift_std : bias random-walk rate (m/s² per √s)
                     Each timestep the bias shifts by N(0, bias_drift_std·√dt).
                     Over a 25 s flight this accumulates to ~0.025 m/s² of
                     systematic offset — small on the accel plot, but when
                     double-integrated into position it causes metres of error.
    """
    noise_std:      float = 0.05    # m/s²
    bias_drift_std: float = 0.005   # m/s² per √s


@dataclass
class GPSConfig:
    """
    GPS position sensor noise parameters.

    noise_std    : 1-sigma Gaussian position noise (m)
    update_hz    : position-fix rate (Hz) — much slower than the IMU
    dropout_prob : fraction of scheduled fixes that are randomly lost
                   (simulates brief signal occlusion)
    """
    noise_std:    float = 3.0    # m
    update_hz:    float = 1.0    # Hz
    dropout_prob: float = 0.05   # 5 % of fixes dropped


@dataclass
class BaroConfig:
    """
    Barometric altimeter noise parameters.

    noise_std : 1-sigma Gaussian altitude noise (m)
    drift_std : slow ambient-pressure drift rate (m per √s)
                Models gradual temperature/weather-induced baseline shifts.
    """
    noise_std:  float = 1.0     # m
    drift_std:  float = 0.02    # m per √s


# ── Individual sensor models ──────────────────────────────────────────────────

def simulate_accelerometer(
    true_accel: np.ndarray,
    dt: float,
    cfg: AccelConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Corrupted accelerometer measurements at every timestep (same rate as simulation).

    Measurement model:
        z[i] = a_true[i]  +  b[i]  +  η[i]

        η[i] ~ N(0, noise_std)                            ← i.i.d. white noise
        b[i] = b[i-1] + N(0, bias_drift_std · √dt)       ← random-walk bias

    Bias random walk: at each step, the bias shifts by a tiny independent
    Gaussian increment.  The cumulative sum gives a smooth, slowly drifting
    curve — this is what a thermally-induced zero-g offset looks like.
    Scaling each increment by √dt keeps the drift rate (in m/s²/√s) constant
    regardless of the chosen timestep.

    Returns: dict with 'measurement', 'bias', 'noise' arrays (all shape (n,))
    """
    n = len(true_accel)

    # White noise: independent each step, zero mean
    noise = rng.normal(0.0, cfg.noise_std, size=n)

    # Bias random walk
    increments = rng.normal(0.0, cfg.bias_drift_std * np.sqrt(dt), size=n)
    bias = np.cumsum(increments)

    return {
        "measurement": true_accel + bias + noise,
        "bias":        bias,
        "noise":       noise,
    }


def simulate_gps(
    true_pos: np.ndarray,
    dt: float,
    cfg: GPSConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Sparse, noisy GPS position fixes.

    GPS updates at ~1 Hz while the IMU runs at 100 Hz.  Between fixes the
    array holds NaN (no new information available).  Some fixes are randomly
    dropped to simulate brief signal loss.

    Measurement model (at fix times only):
        z_gps[k] = pos_true[k]  +  η[k],   η[k] ~ N(0, noise_std)

    Returns: dict with 'measurement' array (shape (n,); NaN where no fix)
    """
    n = len(true_pos)
    measurements = np.full(n, np.nan)

    # Number of simulation steps between each GPS update
    steps_per_fix = max(1, int(round(1.0 / (cfg.update_hz * dt))))

    for i in range(0, n, steps_per_fix):
        if rng.random() < cfg.dropout_prob:
            continue  # fix lost — leave as NaN
        measurements[i] = true_pos[i] + rng.normal(0.0, cfg.noise_std)

    return {"measurement": measurements}


def simulate_barometer(
    true_alt: np.ndarray,
    dt: float,
    cfg: BaroConfig,
    rng: np.random.Generator,
) -> dict:
    """
    Barometric altitude measurement at every timestep.

    Measurement model:
        z[i] = alt_true[i]  +  d[i]  +  η[i]

        η[i] ~ N(0, noise_std)                       ← white noise
        d[i] = d[i-1] + N(0, drift_std · √dt)        ← slow pressure drift

    The drift is a random walk representing the barometer's ambient-pressure
    baseline slowly shifting as temperature changes — the sensor can't
    distinguish "I moved up 1 m" from "atmospheric pressure dropped slightly."

    Returns: dict with 'measurement', 'drift', 'noise' arrays (all shape (n,))
    """
    n = len(true_alt)

    noise = rng.normal(0.0, cfg.noise_std, size=n)

    increments = rng.normal(0.0, cfg.drift_std * np.sqrt(dt), size=n)
    drift = np.cumsum(increments)

    return {
        "measurement": true_alt + drift + noise,
        "drift":       drift,
        "noise":       noise,
    }


# ── Combined simulation ───────────────────────────────────────────────────────

def simulate_all_sensors(
    traj: dict,
    seed: int = 42,
    accel_cfg: Optional[AccelConfig] = None,
    gps_cfg:   Optional[GPSConfig]   = None,
    baro_cfg:  Optional[BaroConfig]  = None,
) -> dict:
    """
    Apply all three sensor models to a ground-truth trajectory.

    Uses a single seeded RNG for full reproducibility; each sensor
    draws from it in sequence.

    Returns dict with keys 'accel', 'gps', 'baro'.
    """
    accel_cfg = accel_cfg or AccelConfig()
    gps_cfg   = gps_cfg   or GPSConfig()
    baro_cfg  = baro_cfg  or BaroConfig()

    rng = np.random.default_rng(seed)
    dt  = float(traj["t"][1] - traj["t"][0])

    return {
        "accel": simulate_accelerometer(traj["accel"], dt, accel_cfg, rng),
        "gps":   simulate_gps(traj["pos"],             dt, gps_cfg,   rng),
        "baro":  simulate_barometer(traj["pos"],        dt, baro_cfg,  rng),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_sensor_comparison(
    traj: dict,
    sensors: dict,
    save_path: Optional[str] = None,
) -> None:
    """
    Four-panel figure comparing true signals against noisy sensor readings.

    Panels:
      1. Accelerometer — true vs. measured (noise visible as jitter)
      2. GPS position  — true vs. sparse scatter (large gaps between fixes)
      3. Barometer     — true vs. measured (continuous but noisy)
      4. Systematic errors — accel bias drift + baro drift on same axes
    """
    t   = traj["t"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 13), sharex=True)
    fig.suptitle("Phase 1 — Sensor Noise Models: True Signal vs. Measurements",
                 fontsize=13, y=0.98)

    # ── Panel 1: Accelerometer ────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(t, traj["accel"], color="steelblue", linewidth=1.5,
            label="true acceleration", zorder=3)
    ax.plot(t, sensors["accel"]["measurement"], color="tomato", linewidth=0.6,
            alpha=0.55, label="accelerometer reading")
    ax.set_ylabel("Acceleration (m/s²)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Accelerometer  (100 Hz, σ = 0.05 m/s², bias drift = 0.005 m/s²/√s)",
                 fontsize=9, loc="left")

    # ── Panel 2: GPS position ─────────────────────────────────────────────────
    ax = axes[1]
    gps_meas = sensors["gps"]["measurement"]
    fix_mask = ~np.isnan(gps_meas)
    ax.plot(t, traj["pos"], color="steelblue", linewidth=1.5,
            label="true altitude", zorder=3)
    ax.scatter(t[fix_mask], gps_meas[fix_mask], color="tomato", s=25,
               zorder=4, label=f"GPS fix  ({fix_mask.sum()} received)")
    ax.set_ylabel("Altitude (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("GPS  (1 Hz, σ = 3.0 m, 5 % dropout)", fontsize=9, loc="left")

    # ── Panel 3: Barometer ────────────────────────────────────────────────────
    ax = axes[2]
    ax.plot(t, traj["pos"], color="steelblue", linewidth=1.5,
            label="true altitude", zorder=3)
    ax.plot(t, sensors["baro"]["measurement"], color="mediumseagreen",
            linewidth=0.7, alpha=0.65, label="barometer reading")
    ax.set_ylabel("Altitude (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Barometer  (100 Hz, σ = 1.0 m, drift = 0.02 m/√s)",
                 fontsize=9, loc="left")

    # ── Panel 4: Systematic error traces (bias + drift) ───────────────────────
    ax = axes[3]
    ax.plot(t, sensors["accel"]["bias"], color="tomato", linewidth=1.5,
            label="accel bias (m/s²)")
    ax.plot(t, sensors["baro"]["drift"], color="mediumseagreen", linewidth=1.5,
            label="baro drift (m)")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_ylabel("Systematic error")
    ax.set_xlabel("Time (s)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Systematic errors (bias/drift) — these do NOT average out over time",
        fontsize=9, loc="left")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")

    from src.trajectory import generate_trajectory

    traj    = generate_trajectory()
    sensors = simulate_all_sensors(traj)

    t = traj["t"]
    gps_mask = ~np.isnan(sensors["gps"]["measurement"])

    print("=== Phase 1: Sensor Noise Summary ===")
    print(f"  Accel noise std (measured) : "
          f"{sensors['accel']['noise'].std():.4f} m/s²  (config: {AccelConfig().noise_std})")
    print(f"  Accel bias at end          : "
          f"{sensors['accel']['bias'][-1]:.4f} m/s²")
    print(f"  GPS fixes received         : "
          f"{gps_mask.sum()}  (of {(~np.isnan(np.full(len(t), np.nan)) | True).sum() // 100} scheduled)")
    print(f"  GPS noise std (measured)   : "
          f"{np.nanstd(sensors['gps']['measurement'] - traj['pos']):.2f} m  "
          f"(config: {GPSConfig().noise_std})")
    print(f"  Baro noise std (measured)  : "
          f"{sensors['baro']['noise'].std():.4f} m  (config: {BaroConfig().noise_std})")
    print(f"  Baro drift at end          : "
          f"{sensors['baro']['drift'][-1]:.4f} m")

    plot_sensor_comparison(traj, sensors, save_path="results/phase1_sensor_noise.png")
