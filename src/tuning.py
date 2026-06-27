"""
Phase 4: Filter tuning and sensitivity analysis.

The Kalman filter has two key knobs that must be deliberately chosen:

  Q (process noise covariance) — parameterised here by sigma_q:
      "How much do I trust my physics model between measurements?"

      HIGH sigma_q → big Q → filter doubts its own kinematic prediction
                           → Kalman gain K grows large
                           → filter leans heavily on every incoming measurement
                           → responsive, but jittery when sensors are noisy

      LOW sigma_q → small Q → filter is confident in its kinematic prediction
                           → K stays small
                           → filter mostly ignores measurements
                           → smooth, but sluggish and slow to react to real changes

  R (measurement noise covariance) — parameterised here by r_scale:
      "How noisy are my sensors?"

      HIGH r_scale → sensors assumed very noisy → R large → K small
                  → filter relies on the physics model → sluggish

      LOW r_scale → sensors assumed very precise → R small → K large
                  → filter chases every sensor reading → jittery

  The INTERACTION between Q and R is what the Kalman gain K = P⁻·hᵀ/S
  captures.  Approximately K ≈ P⁻/(P⁻ + R): when Q is large P⁻ grows fast,
  driving K toward 1 ("trust the sensor"); when Q is small P⁻ stays tiny,
  driving K toward 0 ("trust the model").

  THERE IS NO FREE LUNCH.  Tuning is a deliberate engineering trade-off:
    - Responsiveness: how fast the filter reacts to a real change in state
    - Noise rejection: how much it smooths out sensor jitter

  This module sweeps sigma_q and r_scale over a log-spaced grid and
  measures position RMSE against ground truth for each combination.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from src.sensors import GPSConfig, BaroConfig
from src.kalman_filter import KalmanFilter, run_filter


# ── Baseline parameters (matching Phase 3 defaults) ──────────────────────────

BASELINE_SIGMA_Q = 0.5   # m/s² — process noise std
BASELINE_R_SCALE = 1.0   # multiplier on both sensor noise stds


# ── Filter factory ────────────────────────────────────────────────────────────

def make_filter(dt: float, sigma_q: float, r_scale: float) -> KalmanFilter:
    """
    Build a KalmanFilter with a specific Q/R tuning.

    r_scale uniformly scales both GPS and barometer noise stds so that
    a single axis captures overall sensor trust across both measurement
    sources.  r_scale=1.0 reproduces the Phase 3 defaults exactly.
    """
    base_gps  = GPSConfig().noise_std
    base_baro = BaroConfig().noise_std * 1.5   # same 1.5× inflation as KF default
    return KalmanFilter(
        dt=dt,
        sigma_q=sigma_q,
        sigma_gps=base_gps  * r_scale,
        sigma_baro=base_baro * r_scale,
    )


# ── Three illustrative cases ──────────────────────────────────────────────────

# The Phase 4 sweep reveals that the Phase 3 baseline (sigma_q=0.5) is
# suboptimal — with only position measurements, the filter needs a larger Q
# to aggressively track GPS/barometer readings and prevent post-landing drift.
# The three cases here bracket the actual optimum from the sweep.
#
#   "near-optimal"  — parameters near the sweep minimum (~0.3-0.5 m RMSE)
#   "jittery"       — extreme Q and low R: K ≈ 1 always; filter ≈ raw barometer
#                     (~1 m RMSE, high position variance, smooth curve impossible)
#   "sluggish"      — extreme low Q and high R: K ≈ 0; filter ≈ dead-reckoning
#                     (>>2 m RMSE, lags behind truth, accumulating drift)
TUNING_CASES = {
    "near-optimal": {"sigma_q": 2.0,   "r_scale": 0.5},
    "jittery":      {"sigma_q": 100.0, "r_scale": 0.05},
    "sluggish":     {"sigma_q": 0.001, "r_scale": 10.0},
}

TUNING_COLORS = {
    "near-optimal": "mediumseagreen",
    "jittery":      "tomato",
    "sluggish":     "mediumpurple",
}

# Human-readable labels for plot legends
TUNING_LABELS = {
    "near-optimal": "near-optimal  (sigma_q=2.0,   r×0.5)",
    "jittery":      "jittery       (sigma_q=100,    r×0.05)",
    "sluggish":     "sluggish      (sigma_q=0.001,  r×10.0)",
}


# ── Q / R grid sweep ──────────────────────────────────────────────────────────

def sweep_qr(
    traj:           dict,
    sensors:        dict,
    sigma_q_values: np.ndarray,
    r_scale_values: np.ndarray,
) -> np.ndarray:
    """
    Run the Kalman filter for every (sigma_q, r_scale) pair on the grid and
    return the 2-D array of position RMSE values.

    rmse_grid[i, j]  →  RMSE when sigma_q = sigma_q_values[i]
                                      r_scale = r_scale_values[j]

    Shape: (len(sigma_q_values), len(r_scale_values))
    """
    dt    = float(traj["t"][1] - traj["t"][0])
    n_q   = len(sigma_q_values)
    n_r   = len(r_scale_values)
    grid  = np.zeros((n_q, n_r))

    for i, sigma_q in enumerate(sigma_q_values):
        for j, r_scale in enumerate(r_scale_values):
            kf      = make_filter(dt, sigma_q, r_scale)
            result  = run_filter(traj, sensors, kf=kf)
            pos_err = result["pos"] - traj["pos"]
            grid[i, j] = float(np.sqrt(np.mean(pos_err**2)))

    return grid


def find_best_config(
    rmse_grid:      np.ndarray,
    sigma_q_values: np.ndarray,
    r_scale_values: np.ndarray,
) -> tuple:
    """
    Locate the grid point with the lowest RMSE.

    Returns (best_sigma_q, best_r_scale, best_rmse).
    """
    idx = np.unravel_index(np.argmin(rmse_grid), rmse_grid.shape)
    return (
        float(sigma_q_values[idx[0]]),
        float(r_scale_values[idx[1]]),
        float(rmse_grid[idx]),
    )


# ── Run illustrative cases ────────────────────────────────────────────────────

def run_tuning_cases(traj: dict, sensors: dict) -> dict:
    """
    Run each case in TUNING_CASES through the full flight.

    Returns {case_name: run_filter_result_dict}.
    """
    dt      = float(traj["t"][1] - traj["t"][0])
    results = {}
    for name, params in TUNING_CASES.items():
        kf             = make_filter(dt, params["sigma_q"], params["r_scale"])
        results[name]  = run_filter(traj, sensors, kf=kf)
    return results


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_heatmap(
    rmse_grid:      np.ndarray,
    sigma_q_values: np.ndarray,
    r_scale_values: np.ndarray,
    best_config:    tuple,
    baseline_rmse:  float,
    save_path:      Optional[str] = None,
) -> None:
    """
    2-D heatmap of position RMSE across the (sigma_q, r_scale) parameter grid.

    x-axis: measurement noise scale (r_scale) — low = sensors trusted,
                                                 high = sensors distrusted
    y-axis: process noise (sigma_q)           — low = model trusted,
                                                 high = model distrusted
    Color: position RMSE in metres (green = low error, red = high error)

    Two markers show the sweep's best configuration and the Phase 3 baseline.
    Diagonal dashed lines separate the three qualitative regimes.
    """
    fig, ax = plt.subplots(figsize=(9, 7))

    log_r = np.log10(r_scale_values)
    log_q = np.log10(sigma_q_values)

    # Cap the colour scale at 30 m so mid-range details aren't washed out by
    # extreme outliers at the grid corners.
    rmse_display = np.clip(rmse_grid, None, 30.0)
    im = ax.pcolormesh(log_r, log_q, rmse_display,
                       cmap="RdYlGn_r", shading="auto",
                       vmin=0, vmax=30.0)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Position RMSE (m)  [capped at 30 m for contrast]", fontsize=9)

    # ── Axis tick labels show actual values, not log10 ───────────────────────
    r_tick_vals = [0.1, 0.3, 1.0, 3.0, 10.0]
    q_tick_vals = [0.01, 0.05, 0.5, 2.0, 10.0]
    ax.set_xticks([np.log10(v) for v in r_tick_vals])
    ax.set_xticklabels([f"{v:g}×" for v in r_tick_vals])
    ax.set_yticks([np.log10(v) for v in q_tick_vals])
    ax.set_yticklabels([f"{v:g}" for v in q_tick_vals])

    # ── Mark the sweep's best and the Phase 3 baseline ───────────────────────
    best_q, best_r, best_rmse = best_config
    ax.scatter(np.log10(best_r), np.log10(best_q),
               marker="*", s=280, color="white", edgecolors="black",
               linewidths=1.2, zorder=5,
               label=f"best in sweep  (RMSE = {best_rmse:.2f} m)")
    ax.scatter(np.log10(BASELINE_R_SCALE), np.log10(BASELINE_SIGMA_Q),
               marker="D", s=110, color="steelblue", edgecolors="white",
               linewidths=1.2, zorder=5,
               label=f"Phase 3 baseline  (RMSE = {baseline_rmse:.2f} m)")

    # ── Reference cross-hairs through the baseline point ─────────────────────
    ax.axhline(np.log10(BASELINE_SIGMA_Q), color="white",
               linewidth=0.8, linestyle="--", alpha=0.35)
    ax.axvline(np.log10(BASELINE_R_SCALE), color="white",
               linewidth=0.8, linestyle="--", alpha=0.35)

    # ── Regime annotation labels ──────────────────────────────────────────────
    # Top-left  (high Q, low R): filter chases every noisy measurement → jittery
    ax.text(0.18, 0.88, "HIGH Q / LOW R\njittery",
            transform=ax.transAxes, fontsize=8.5, color="white",
            ha="center", va="center", alpha=0.90,
            bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.35))
    # Bottom-right (low Q, high R): filter ignores measurements → sluggish
    ax.text(0.82, 0.14, "LOW Q / HIGH R\nsluggish",
            transform=ax.transAxes, fontsize=8.5, color="white",
            ha="center", va="center", alpha=0.90,
            bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.35))

    ax.set_xlabel("Measurement noise scale  r_scale\n"
                  "(low = sensors trusted;  high = sensors distrusted)",
                  fontsize=9)
    ax.set_ylabel("Process noise  sigma_q  (m/s²)\n"
                  "(low = physics model trusted;  high = physics model distrusted)",
                  fontsize=9)
    ax.set_title(
        "Phase 4 — Kalman Filter Sensitivity: Position RMSE vs. Q / R Tuning\n"
        "(green = low error;  red = high error;  ★ = sweep optimum;  ◆ = Phase 3 baseline)",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="upper right",
              facecolor="white", framealpha=0.85)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    plt.show()


def plot_behavior_examples(
    traj:         dict,
    case_results: dict,
    save_path:    Optional[str] = None,
) -> None:
    """
    Two-panel figure illustrating the qualitative effect of Q/R mistuning.

    Panel 1 — Position: all three tunings overlaid against ground truth.
    Panel 2 — Error:    how far each estimate drifts from truth over time.
    """
    t = traj["t"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(
        "Phase 4 — Effect of Q/R Mistuning on Kalman Filter Behaviour\n"
        "(same trajectory, same sensor data — only the filter's Q/R changes)",
        fontsize=11,
    )

    # ── Panel 1: Position ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(t, traj["pos"], color="steelblue", linewidth=2.5,
            label="ground truth", zorder=5)

    for name, result in case_results.items():
        pos_err = result["pos"] - traj["pos"]
        rmse    = float(np.sqrt(np.mean(pos_err**2)))
        label   = f"{TUNING_LABELS[name]}  RMSE={rmse:.2f} m"
        ax.plot(t, result["pos"],
                color=TUNING_COLORS[name], linewidth=1.1, alpha=0.85,
                label=label)

    ax.set_ylabel("Altitude (m)")
    ax.set_ylim(bottom=-10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Position — balanced filter tracks truth; jittery and sluggish diverge",
        fontsize=9, loc="left",
    )

    # ── Panel 2: Position error ───────────────────────────────────────────────
    ax = axes[1]
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)

    for name, result in case_results.items():
        pos_err = result["pos"] - traj["pos"]
        rmse    = float(np.sqrt(np.mean(pos_err**2)))
        label   = f"{TUNING_LABELS[name]}  RMSE={rmse:.2f} m"
        ax.plot(t, pos_err,
                color=TUNING_COLORS[name], linewidth=0.9, alpha=0.85,
                label=label)

    ax.set_ylabel("Position error (m)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Error — jittery filter fluctuates; sluggish filter accumulates systematic lag",
        fontsize=9, loc="left",
    )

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
    from src.sensors import simulate_all_sensors

    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])

    # ── Define the sweep grid (log-spaced to cover several decades) ──────────
    # 15 × 15 = 225 filter runs; takes a few seconds on a modern CPU.
    sigma_q_values = np.logspace(-2, 1, 15)   # 0.01 to 10 m/s²
    r_scale_values = np.logspace(-1, 1, 15)   # 0.1× to 10× sensor noise

    print(f"Running Q/R sweep ({len(sigma_q_values)}×{len(r_scale_values)} = "
          f"{len(sigma_q_values)*len(r_scale_values)} filter runs)...")
    rmse_grid   = sweep_qr(traj, sensors, sigma_q_values, r_scale_values)
    best_config = find_best_config(rmse_grid, sigma_q_values, r_scale_values)

    # Baseline RMSE from Phase 3 defaults
    kf_base      = make_filter(dt, BASELINE_SIGMA_Q, BASELINE_R_SCALE)
    base_result  = run_filter(traj, sensors, kf=kf_base)
    base_rmse    = float(np.sqrt(np.mean((base_result["pos"] - traj["pos"])**2)))

    print("\n=== Phase 4: Q/R Tuning Results ===")
    print(f"  Phase 3 baseline  sigma_q={BASELINE_SIGMA_Q}, r_scale={BASELINE_R_SCALE}:")
    print(f"    RMSE = {base_rmse:.3f} m")
    print(f"  Best config in sweep:")
    print(f"    sigma_q = {best_config[0]:.4f}  r_scale = {best_config[1]:.4f}")
    print(f"    RMSE    = {best_config[2]:.3f} m")

    # ── Behaviour cases ───────────────────────────────────────────────────────
    case_results = run_tuning_cases(traj, sensors)

    print("\n  Illustrative tuning cases:")
    for name, result in case_results.items():
        pos_err = result["pos"] - traj["pos"]
        rmse    = float(np.sqrt(np.mean(pos_err**2)))
        params  = TUNING_CASES[name]
        print(f"    {TUNING_LABELS[name]:45s}  RMSE = {rmse:.3f} m")

    plot_heatmap(rmse_grid, sigma_q_values, r_scale_values,
                 best_config, base_rmse,
                 save_path="results/phase4_tuning_heatmap.png")

    plot_behavior_examples(traj, case_results,
                           save_path="results/phase4_behavior_examples.png")
