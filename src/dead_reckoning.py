"""
Phase 2: Naive state reconstruction by dead-reckoning.

"Dead-reckoning" means: start from a known position and velocity, then
integrate the accelerometer readings forward in time to estimate where you
are now.  No GPS, no barometer — just the IMU.

Why this fails
--------------
Every accelerometer reading carries two error sources:
  1. Noise  η[i] ~ N(0, σ)   — random each step, zero-mean
  2. Bias   b[i]              — slowly drifting systematic offset

When we integrate acceleration to get velocity, we sum all those errors:
    δv[k] = dt · Σ_{i=0}^{k-1} (η[i] + b[i])

  • Noise term: a random walk.  Its standard deviation grows as √t,
    so velocity uncertainty never stops growing.
  • Bias term: a "random walk of a random walk."  Even a tiny persistent
    offset, when summed over seconds, accumulates into a large velocity error.

When we integrate velocity to get position, we sum the velocity errors:
    δp[k] = dt · Σ_{j=0}^{k-1} δv[j]

  • Noise-driven position error std grows as t^(3/2).
  • Bias-driven position error grows roughly as t².

Result: no matter how good the sensor, dead-reckoning position error grows
without bound.  This is the core motivation for needing a smarter estimator.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from src.trajectory import generate_trajectory
from src.sensors import simulate_all_sensors, AccelConfig


# ── Core dead-reckoning integrator ────────────────────────────────────────────

def dead_reckon(
    init_pos: float,
    init_vel: float,
    accel_meas: np.ndarray,
    dt: float,
) -> dict:
    """
    Forward Euler integration of noisy accelerometer measurements.

    Update equations (applied at every timestep):
        v[k] = v[k-1] + a_meas[k-1] · dt       ← velocity from noisy accel
        p[k] = p[k-1] + v[k-1]      · dt        ← position from noisy velocity

    Written in vectorized form using cumulative sums:
        v[k] = v[0] + dt · Σ_{i=0}^{k-1} a_meas[i]
        p[k] = p[0] + dt · Σ_{j=0}^{k-1} v[j]

    Each summation accumulates all past errors — this is exactly why the
    estimate drifts further from truth as time increases.

    Parameters
    ----------
    init_pos   : known starting position (m)  — assumed error-free
    init_vel   : known starting velocity (m/s) — assumed error-free
    accel_meas : noisy accelerometer readings (m/s²), shape (n,)
    dt         : timestep (s)

    Returns
    -------
    dict with 'pos' (m) and 'vel' (m/s) arrays, shape (n,)
    """
    n = len(accel_meas)

    # Velocity: v[0] is known; v[k] = v[0] + dt * sum(a[0..k-1])
    vel = np.empty(n)
    vel[0] = init_vel
    vel[1:] = init_vel + np.cumsum(accel_meas[:-1]) * dt

    # Position: p[0] is known; p[k] = p[0] + dt * sum(v[0..k-1])
    pos = np.empty(n)
    pos[0] = init_pos
    pos[1:] = init_pos + np.cumsum(vel[:-1]) * dt

    return {"pos": pos, "vel": vel}


def compute_errors(estimate: dict, truth: dict) -> dict:
    """
    Signed and absolute errors between the dead-reckoning estimate and truth.

    Returns dict with:
        'pos_error'  : signed position error (m),   shape (n,)
        'vel_error'  : signed velocity error (m/s),  shape (n,)
        'pos_rmse'   : root-mean-square position error (m), scalar
        'vel_rmse'   : root-mean-square velocity error (m/s), scalar
    """
    pos_err = estimate["pos"] - truth["pos"]
    vel_err = estimate["vel"] - truth["vel"]
    return {
        "pos_error": pos_err,
        "vel_error": vel_err,
        "pos_rmse":  float(np.sqrt(np.mean(pos_err ** 2))),
        "vel_rmse":  float(np.sqrt(np.mean(vel_err ** 2))),
    }


# ── Monte Carlo: show error distribution across many noise seeds ──────────────

def run_monte_carlo(
    traj: dict,
    n_runs: int = 200,
    accel_cfg: Optional[AccelConfig] = None,
) -> np.ndarray:
    """
    Run dead-reckoning n_runs times with different noise realisations.

    Returns position error array of shape (n_runs, n_timesteps).
    This lets us show the *typical* error envelope, not just one lucky (or
    unlucky) seed — making the "error grows over time" trend unambiguous.
    """
    accel_cfg = accel_cfg or AccelConfig()
    dt = float(traj["t"][1] - traj["t"][0])
    n = len(traj["t"])
    errors = np.zeros((n_runs, n))

    for seed in range(n_runs):
        sens = simulate_all_sensors(traj, seed=seed, accel_cfg=accel_cfg)
        dr   = dead_reckon(traj["pos"][0], traj["vel"][0],
                           sens["accel"]["measurement"], dt)
        errors[seed] = dr["pos"] - traj["pos"]

    return errors


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_dead_reckoning(
    traj: dict,
    sensors: dict,
    dr_result: dict,
    mc_errors: Optional[np.ndarray] = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Three-panel comparison: position, velocity, and growing position error.

    Panel 3 optionally overlays the Monte Carlo error envelope (±2σ across
    many noise seeds) to show that the growing error is not a fluke of one
    random seed but a systematic consequence of integration.
    """
    t    = traj["t"]
    errs = compute_errors(dr_result, traj)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    fig.suptitle("Phase 2 — Dead-Reckoning: Naive Integration of Noisy Accelerometer",
                 fontsize=13, y=0.99)

    # ── Panel 1: Position ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(t, traj["pos"], color="steelblue", linewidth=2.0,
            label="ground truth", zorder=4)
    ax.plot(t, dr_result["pos"], color="tomato", linewidth=1.4,
            linestyle="--", label="dead-reckoning estimate", zorder=3)

    gps_meas = sensors["gps"]["measurement"]
    fix_mask = ~np.isnan(gps_meas)
    ax.scatter(t[fix_mask], gps_meas[fix_mask], color="gray", s=18, zorder=2,
               alpha=0.6, label="GPS fixes (unused by DR)")

    ax.set_ylabel("Altitude (m)")
    ax.set_ylim(bottom=-5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_title("Position — naive estimate diverges from truth", fontsize=9, loc="left")

    # ── Panel 2: Velocity ─────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(t, traj["vel"], color="steelblue", linewidth=2.0, label="ground truth")
    ax.plot(t, dr_result["vel"], color="tomato", linewidth=1.4,
            linestyle="--", label="dead-reckoning estimate")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_ylabel("Velocity (m/s)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_title("Velocity — integration of noise becomes a random walk", fontsize=9, loc="left")

    # ── Panel 3: Growing error ────────────────────────────────────────────────
    ax = axes[2]

    if mc_errors is not None:
        # 2-sigma envelope across all Monte Carlo runs
        mc_std  = mc_errors.std(axis=0)
        mc_mean = mc_errors.mean(axis=0)
        ax.fill_between(t, mc_mean - 2*mc_std, mc_mean + 2*mc_std,
                        color="tomato", alpha=0.20,
                        label=r"MC ±2σ envelope (200 seeds)")
        ax.plot(t, mc_mean, color="tomato", linewidth=0.8,
                linestyle=":", label="MC mean error")

    # Single-seed error (seed=42)
    ax.plot(t, errs["pos_error"], color="firebrick", linewidth=1.4,
            label=f"seed=42  (RMSE = {errs['pos_rmse']:.2f} m)")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)

    # Annotate error at apogee and end
    apogee_idx = int(np.argmax(traj["pos"]))
    ax.annotate(f"{errs['pos_error'][apogee_idx]:.2f} m\nat apogee",
                xy=(t[apogee_idx], errs["pos_error"][apogee_idx]),
                xytext=(t[apogee_idx] + 1.0, errs["pos_error"][apogee_idx] + 0.3),
                fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))

    ax.set_ylabel("Position error (m)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Position error grows over time — unavoidable consequence of integrating noise",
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

    traj    = generate_trajectory()
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])

    dr_result = dead_reckon(
        init_pos   = traj["pos"][0],
        init_vel   = traj["vel"][0],
        accel_meas = sensors["accel"]["measurement"],
        dt         = dt,
    )
    errs = compute_errors(dr_result, traj)

    print("Running Monte Carlo (200 seeds)...")
    mc_errors = run_monte_carlo(traj, n_runs=200)
    mc_std_final = mc_errors[:, -1].std()

    apogee_idx = int(np.argmax(traj["pos"]))

    print("=== Phase 2: Dead-Reckoning Error Summary ===")
    print(f"  Position RMSE (full flight) : {errs['pos_rmse']:.3f} m")
    print(f"  Position error at apogee    : {errs['pos_error'][apogee_idx]:.3f} m")
    print(f"  Position error at end       : {errs['pos_error'][-1]:.3f} m")
    print(f"  Velocity  RMSE (full flight) : {errs['vel_rmse']:.4f} m/s")
    print(f"  MC position error std at end : {mc_std_final:.3f} m  (200 seeds)")

    plot_dead_reckoning(traj, sensors, dr_result, mc_errors=mc_errors,
                        save_path="results/phase2_dead_reckoning.png")
