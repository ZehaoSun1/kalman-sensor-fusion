"""
Phase 3: Linear Kalman filter for 1-D rocket state estimation.

STATE VECTOR  x = [position (m),  velocity (m/s)]

Why only two states?  A third "accelerometer bias" state is attractive in
theory, but at dt = 0.01 s the bias couples into position through a term of
order ½·dt² ≈ 5×10⁻⁵ — so small that the observability matrix is nearly
rank-deficient.  With only position measurements the filter cannot reliably
distinguish a true position shift from a tiny bias change at this timestep.
The bias effect is instead folded into a deliberately enlarged process noise
Q, which covers both accelerometer white noise AND the unmodelled drift.
(Phase 5 notes how a longer-dt or auxiliary-sensor setup makes the 3-state
model tractable.)

SENSOR INPUTS
  - Accelerometer (100 Hz) : control input u[k] in the predict step
  - GPS (1 Hz, sparse)     : position measurement, large noise, anchors drift
  - Barometer (100 Hz)     : position measurement, smaller noise, fills GPS gaps

KALMAN FILTER CYCLE  (repeated at every simulation timestep k)

  ┌──────────── PREDICT ──────────────────────────────────────────────────┐
  │  x̂⁻ = F · x̂  +  B · u          "where do physics say we'll be?"    │
  │  P⁻  = F · P · Fᵀ  +  Q         uncertainty grows (process noise)   │
  └───────────────────────────────────────────────────────────────────────┘

  ┌──────────── UPDATE (for each measurement z available at step k) ──────┐
  │  y  = z  −  h · x̂⁻             innovation: how surprised are we?    │
  │  S  = h · P⁻ · hᵀ  +  R         total variance of the surprise       │
  │  K  = P⁻ · hᵀ / S               Kalman gain (blend ratio)            │
  │  x̂  = x̂⁻  +  K · y             correct the prediction               │
  │  P  = (I−Kh)·P⁻·(I−Kh)ᵀ + KRKᵀ  Joseph form — numerically stable    │
  └───────────────────────────────────────────────────────────────────────┘

The Kalman gain K is the key: when K → 1 the measurement is trusted over
the prediction; when K → 0 the prediction is trusted over the measurement.
K is large when P⁻ is large (we are uncertain about where we are) and small
when R is large (the sensor is noisy).  The filter continuously re-computes
the optimal blend.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from src.sensors import AccelConfig, GPSConfig, BaroConfig


# ── Kalman Filter class ───────────────────────────────────────────────────────

class KalmanFilter:
    """
    Linear Kalman filter — state [position (m), velocity (m/s)].

    Parameters
    ----------
    dt          : simulation timestep (s)
    sigma_accel : accelerometer white-noise std (m/s²)
    sigma_q     : additional process-noise std (m/s²) that covers unmodelled
                  acceleration such as bias drift, aerodynamic variation, etc.
                  Tuning this is the subject of Phase 4.
    sigma_gps   : GPS position noise std (m)   → R_gps
    sigma_baro  : effective barometer noise std (m) → R_baro
                  (set slightly above datasheet to account for unmodelled drift)
    P0_diag     : initial covariance diagonal [m², m²/s²]
    """

    def __init__(
        self,
        dt:           float,
        sigma_accel:  float = AccelConfig().noise_std,
        sigma_q:      float = 0.5,
        sigma_gps:    float = GPSConfig().noise_std,
        sigma_baro:   float = BaroConfig().noise_std * 1.5,
        P0_diag:      tuple = (0.01, 0.01),
    ):
        self.dt = dt

        # ── State-transition matrix F ─────────────────────────────────────────
        # Kinematic model (constant-velocity between control inputs):
        #   pos[k+1] = pos[k] + vel[k]·dt  +  a_meas[k]·½dt²
        #   vel[k+1] = vel[k]              +  a_meas[k]·dt
        self.F = np.array([
            [1.0,  dt ],   # pos row
            [0.0,  1.0],   # vel row
        ])

        # ── Control-input vector B ────────────────────────────────────────────
        # Maps measured acceleration to state increments
        self.B = np.array([0.5 * dt**2, dt])

        # ── Process-noise covariance Q ────────────────────────────────────────
        # "White noise jerk" model: the effective unmodelled acceleration has
        # std = sqrt(sigma_accel² + sigma_q²).  This single parameter captures
        # IMU white noise AND unmodelled bias drift AND any residual dynamics.
        #
        # Derivation: if effective noise w ~ N(0, σ_eff²) enters through B,
        #   Q = E[(B·w)·(B·w)ᵀ] = σ_eff²·[[¼dt⁴, ½dt³], [½dt³, dt²]]
        sigma_eff = np.sqrt(sigma_accel**2 + sigma_q**2)
        se2 = sigma_eff**2
        self.Q = se2 * np.array([
            [0.25 * dt**4,  0.5 * dt**3],   # var(pos), cov(pos,vel)
            [0.5  * dt**3,  dt**2       ],   # cov(vel,pos), var(vel)
        ])

        # ── Measurement row vectors h ─────────────────────────────────────────
        # Both GPS and barometer observe position (index 0)
        self.h_gps  = np.array([1.0, 0.0])
        self.h_baro = np.array([1.0, 0.0])

        # ── Measurement noise variances (scalars) ─────────────────────────────
        self.R_gps  = sigma_gps**2
        self.R_baro = sigma_baro**2

        # ── Initial state and covariance ──────────────────────────────────────
        self.x = np.zeros(2)                       # [pos=0, vel=0]
        self.P = np.diag(P0_diag).astype(float)    # small initial uncertainty

    # ── Predict step ──────────────────────────────────────────────────────────

    def predict(self, u_accel: float) -> None:
        """
        Propagate state and covariance forward by one timestep using the
        measured acceleration as a control input.

        x̂⁻ = F · x̂ + B · u    physics predicts we are probably here
        P⁻  = F · P · Fᵀ + Q   but we're a little less certain than before
        """
        self.x = self.F @ self.x + self.B * u_accel
        self.P = self.F @ self.P @ self.F.T + self.Q

    # ── Measurement update ────────────────────────────────────────────────────

    def _update(self, z: float, h: np.ndarray, R: float) -> float:
        """
        Incorporate a scalar position measurement z.

        y = z − h·x̂⁻           innovation: observed minus predicted
        S = h·P⁻·hᵀ + R         innovation covariance
        K = P⁻·hᵀ / S           Kalman gain

        When uncertainty P⁻ is large → K is large → trust measurement more.
        When sensor noise R is large → S is large → K is small → trust prediction more.

        Joseph form for P update is used for numerical stability — it remains
        symmetric and positive-definite even with floating-point rounding.

        Returns the scalar innovation y (useful for consistency diagnostics).
        """
        y = z - float(h @ self.x)             # scalar innovation
        S = float(h @ self.P @ h) + R          # scalar innovation covariance
        K = (self.P @ h) / S                   # shape (2,) Kalman gain

        self.x = self.x + K * y               # state correction

        # Joseph form:  P = (I−KH)·P⁻·(I−KH)ᵀ + K·R·Kᵀ
        I_KH = np.eye(2) - np.outer(K, h)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * R

        return float(y)

    def update_gps(self, z_gps: float) -> float:
        """Update with a GPS position fix (m)."""
        return self._update(z_gps, self.h_gps, self.R_gps)

    def update_baro(self, z_baro: float) -> float:
        """Update with a barometer altitude reading (m)."""
        return self._update(z_baro, self.h_baro, self.R_baro)

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def pos(self)     -> float: return float(self.x[0])
    @property
    def vel(self)     -> float: return float(self.x[1])
    @property
    def pos_std(self) -> float: return float(np.sqrt(self.P[0, 0]))
    @property
    def vel_std(self) -> float: return float(np.sqrt(self.P[1, 1]))


# ── Run filter over a full trajectory ────────────────────────────────────────

def run_filter(
    traj:    dict,
    sensors: dict,
    kf:      Optional[KalmanFilter] = None,
) -> dict:
    """
    Step the Kalman filter through the full flight.

    Predict-update cycle at each timestep k:
      1. PREDICT  — use accel_meas[k-1] as control input
      2. UPDATE (GPS)  — if a GPS fix is available at step k
      3. UPDATE (BARO) — barometer is always available (100 Hz)

    Returns per-timestep history arrays for plotting and analysis.
    """
    dt = float(traj["t"][1] - traj["t"][0])
    n  = len(traj["t"])

    if kf is None:
        kf = KalmanFilter(dt=dt)

    # Initialise from known launch conditions (rocket at rest on the pad)
    kf.x = np.array([traj["pos"][0], traj["vel"][0]])

    accel_meas = sensors["accel"]["measurement"]
    gps_meas   = sensors["gps"]["measurement"]
    baro_meas  = sensors["baro"]["measurement"]

    pos_est  = np.zeros(n)
    vel_est  = np.zeros(n)
    pos_std  = np.zeros(n)
    vel_std  = np.zeros(n)
    gps_inno = np.full(n, np.nan)
    baro_inno= np.full(n, np.nan)

    pos_est[0] = kf.pos
    vel_est[0] = kf.vel
    pos_std[0] = kf.pos_std
    vel_std[0] = kf.vel_std

    for i in range(1, n):
        # ── 1. Predict ────────────────────────────────────────────────────────
        kf.predict(accel_meas[i - 1])

        # ── 2. GPS update (when a fix is available) ───────────────────────────
        if not np.isnan(gps_meas[i]):
            gps_inno[i] = kf.update_gps(gps_meas[i])

        # ── 3. Barometer update (every step) ──────────────────────────────────
        baro_inno[i] = kf.update_baro(baro_meas[i])

        pos_est[i] = kf.pos
        vel_est[i] = kf.vel
        pos_std[i] = kf.pos_std
        vel_std[i] = kf.vel_std

    return {
        "pos":       pos_est,
        "vel":       vel_est,
        "pos_std":   pos_std,
        "vel_std":   vel_std,
        "gps_inno":  gps_inno,
        "baro_inno": baro_inno,
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_kalman_results(
    traj:      dict,
    sensors:   dict,
    dr_result: dict,
    kf_result: dict,
    save_path: Optional[str] = None,
) -> None:
    """
    Three-panel figure:
      1. Position — truth vs. dead-reckoning vs. Kalman (with ±2σ band)
      2. Position error — DR vs. Kalman (with ±2σ uncertainty band)
      3. Filter innovations — GPS and barometer residuals over time
    """
    t = traj["t"]

    dr_pos_err = dr_result["pos"] - traj["pos"]
    kf_pos_err = kf_result["pos"] - traj["pos"]
    dr_rmse    = float(np.sqrt(np.mean(dr_pos_err**2)))
    kf_rmse    = float(np.sqrt(np.mean(kf_pos_err**2)))

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    fig.suptitle("Phase 3 — Kalman Filter vs. Dead-Reckoning vs. Ground Truth",
                 fontsize=13, y=0.99)

    # ── Panel 1: Position ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.fill_between(t,
                    kf_result["pos"] - 2*kf_result["pos_std"],
                    kf_result["pos"] + 2*kf_result["pos_std"],
                    color="mediumseagreen", alpha=0.25, label="Kalman ±2σ")
    ax.plot(t, traj["pos"],      color="steelblue",       linewidth=2.0,
            label="ground truth", zorder=4)
    ax.plot(t, dr_result["pos"], color="tomato",          linewidth=1.2,
            linestyle="--", alpha=0.8, label="dead-reckoning", zorder=3)
    ax.plot(t, kf_result["pos"], color="mediumseagreen",  linewidth=1.6,
            label="Kalman filter", zorder=4)

    gps_meas = sensors["gps"]["measurement"]
    fix_mask = ~np.isnan(gps_meas)
    ax.scatter(t[fix_mask], gps_meas[fix_mask], color="gray", s=15,
               zorder=5, alpha=0.5, label="GPS fixes")

    ax.set_ylabel("Altitude (m)")
    ax.set_ylim(bottom=-5)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_title("Position — Kalman tracks truth; dead-reckoning drifts",
                 fontsize=9, loc="left")

    # ── Panel 2: Position error ───────────────────────────────────────────────
    ax = axes[1]
    ax.fill_between(t,
                    -2*kf_result["pos_std"],
                     2*kf_result["pos_std"],
                    color="mediumseagreen", alpha=0.25,
                    label="Kalman ±2σ uncertainty")
    ax.plot(t, dr_pos_err, color="tomato", linewidth=1.2,
            linestyle="--", alpha=0.8,
            label=f"DR error  (RMSE = {dr_rmse:.2f} m)")
    ax.plot(t, kf_pos_err, color="mediumseagreen", linewidth=1.6,
            label=f"KF error  (RMSE = {kf_rmse:.2f} m)")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_ylabel("Position error (m)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Error comparison — KF error stays small and bounded by its own uncertainty",
        fontsize=9, loc="left")

    # ── Panel 3: Innovations ──────────────────────────────────────────────────
    ax = axes[2]
    gps_mask  = ~np.isnan(kf_result["gps_inno"])
    baro_inno = kf_result["baro_inno"]

    ax.plot(t, baro_inno, color="mediumseagreen", linewidth=0.6,
            alpha=0.6, label="barometer innovation (z − h·x̂⁻)")
    ax.scatter(t[gps_mask], kf_result["gps_inno"][gps_mask],
               color="steelblue", s=30, zorder=4,
               label="GPS innovation (z − h·x̂⁻)")
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.4)

    # ±2-sigma innovation bounds (from S = h·P·hᵀ + R — approximate as sqrt(R))
    ax.axhline( 2*np.sqrt(GPSConfig().noise_std**2),  color="steelblue",
               linewidth=0.8, linestyle=":", alpha=0.6, label="GPS ±2σ_R")
    ax.axhline(-2*np.sqrt(GPSConfig().noise_std**2),  color="steelblue",
               linewidth=0.8, linestyle=":", alpha=0.6)

    ax.set_ylabel("Innovation (m)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "Filter innovations — small and centred on zero means the filter is well-calibrated",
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
    from src.sensors import simulate_all_sensors
    from src.dead_reckoning import dead_reckon, compute_errors

    traj    = generate_trajectory()
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])

    dr_result = dead_reckon(traj["pos"][0], traj["vel"][0],
                            sensors["accel"]["measurement"], dt)
    dr_errs   = compute_errors(dr_result, traj)

    kf        = KalmanFilter(dt=dt)
    kf_result = run_filter(traj, sensors, kf=kf)

    kf_pos_err = kf_result["pos"] - traj["pos"]
    kf_rmse    = float(np.sqrt(np.mean(kf_pos_err**2)))
    kf_max_err = float(np.max(np.abs(kf_pos_err)))
    apogee_idx = int(np.argmax(traj["pos"]))
    within_2s  = float((np.abs(kf_pos_err) <= 2*kf_result["pos_std"]).mean())

    print("=== Phase 3: Kalman Filter Results ===")
    print(f"  DR  position RMSE       : {dr_errs['pos_rmse']:.3f} m")
    print(f"  KF  position RMSE       : {kf_rmse:.3f} m")
    print(f"  Improvement factor      : {dr_errs['pos_rmse']/kf_rmse:.2f}x")
    print(f"  KF  max position error  : {kf_max_err:.3f} m")
    print(f"  KF  error at apogee     : {kf_pos_err[apogee_idx]:.3f} m")
    print(f"  KF  mean pos_std        : {kf_result['pos_std'].mean():.3f} m")
    print(f"  Fraction within 2-sigma : {within_2s*100:.1f}%  (expect >= 95%)")

    plot_kalman_results(traj, sensors, dr_result, kf_result,
                        save_path="results/phase3_kalman_filter.png")
