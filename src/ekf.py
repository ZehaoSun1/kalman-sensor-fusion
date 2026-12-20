"""
Phase 5: Extended Kalman Filter (EKF) with nonlinear barometric pressure model.

────────────────────────────────────────────────────────────────────────────
WHY THE STANDARD KALMAN FILTER REQUIRES LINEARITY
────────────────────────────────────────────────────────────────────────────
The linear KF's predict-update cycle assumes two things are LINEAR:

  (1) State transition:   x[k+1] = F·x[k] + B·u[k]     (linear in x)
  (2) Measurement model:  z[k]   = H·x[k] + noise        (linear in x)

In Phases 3 and 4, both held: the kinematic model is linear, and the
barometer reported altitude directly (z = position + noise → H = [1, 0]).

A real barometer does NOT measure altitude.  It measures AIR PRESSURE.
Altitude is then derived from pressure using the barometric formula
(International Standard Atmosphere, ISA model):

    P(h) = P₀ · ( 1 − L·h / T₀ )^(g·M / R·L)

This is NONLINEAR in h.  If we treat it as linear (use a constant H),
we are baking in a fixed slope dP/dh evaluated at some reference altitude
and assuming it does not change.  It does.

────────────────────────────────────────────────────────────────────────────
WHAT THE EKF DOES
────────────────────────────────────────────────────────────────────────────
The EKF solves this by LINEARISING LOCALLY at every step:

  Step 1 — Predict (identical to linear KF, dynamics are linear):
      x̂⁻ = F·x̂ + B·u
      P⁻  = F·P·Fᵀ + Q

  Step 2 — Evaluate the nonlinear measurement function at x̂⁻:
      ŷ_predicted = h( x̂⁻ )      ← full nonlinear ISA formula, NOT H·x̂⁻

  Step 3 — Compute the JACOBIAN at x̂⁻  (the key new step):
      H = ∂h/∂x |_{x̂⁻}           ← local slope, re-computed every step

  Step 4 — Standard Kalman gain using local H:
      y = z − h( x̂⁻ )            ← innovation using nonlinear model
      S = H·P⁻·Hᵀ + R
      K = P⁻·Hᵀ / S

  Step 5 — State and covariance correction (Joseph form):
      x̂ = x̂⁻ + K·y
      P  = (I−KH)·P⁻·(I−KH)ᵀ + K·R·Kᵀ

The ONLY differences from the linear KF are in steps 2 and 3.  The rest
of the math is exactly the same.

────────────────────────────────────────────────────────────────────────────
WHAT A JACOBIAN IS DOING HERE (IN PLAIN TERMS)
────────────────────────────────────────────────────────────────────────────
The Jacobian H = ∂h/∂x is the LOCAL SLOPE of the nonlinear function at the
current best estimate of the state.  Think of it as the tangent line to a
curve at one specific point.

For the barometric formula:

    h(x) = P₀ · (1 − L·x[0] / T₀)^(g·M/R·L)

    H[0] = dP/dh = −P₀ · (L/T₀) · (g·M/R·L) · (1 − L·h/T₀)^(g·M/R·L − 1)

At sea level (h=0):   |dP/dh| ≈ 12.0 Pa/m
At apogee  (h=138m):  |dP/dh| ≈ 11.9 Pa/m   ← changes by 0.8 %
At 1 000 m:           |dP/dh| ≈ 11.2 Pa/m   ← changes by 6.5 %
At 3 000 m:           |dP/dh| ≈  9.5 Pa/m   ← changes by 21 %

By re-evaluating H at the current altitude estimate each step, the EKF uses
the correct local slope for that point in the trajectory, rather than fixing
the slope at one altitude forever.  On our 138 m rocket the error is small
(~0.8 %), but for a high-altitude vehicle (sounding rocket, weather balloon)
it becomes significant.

────────────────────────────────────────────────────────────────────────────
ISA CONSTANTS — Source: ICAO Doc 9837 / ISO 2533:1975
────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Callable, Optional

from src.sensors import AccelConfig, GPSConfig, BaroConfig
from src.kalman_filter import KalmanFilter, run_filter


# ── ISA (International Standard Atmosphere) constants ────────────────────────

ISA_P0  = 101_325.0   # Pa       — sea-level standard pressure
ISA_T0  = 288.15      # K        — sea-level standard temperature
ISA_L   = 0.0065      # K/m      — tropospheric temperature lapse rate
ISA_g   = 9.81        # m/s²     — standard gravity
ISA_M   = 0.028_97    # kg/mol   — molar mass of dry air
ISA_R   = 8.314       # J/(mol·K)— universal gas constant

# Dimensionless exponent  g·M / (R·L)  ≈ 5.2558
ISA_EXP = ISA_g * ISA_M / (ISA_R * ISA_L)


# ── Barometric formula ────────────────────────────────────────────────────────

def altitude_to_pressure(h: float) -> float:
    """
    ISA tropospheric formula: altitude (m) → pressure (Pa).

    P(h) = P₀ · ( 1 − L·h / T₀ )^(g·M / R·L)

    Valid for 0 ≤ h ≤ 11 000 m.  Above that the lapse rate changes.
    """
    return ISA_P0 * (1.0 - ISA_L * h / ISA_T0) ** ISA_EXP


def pressure_to_altitude(P: float) -> float:
    """Inverse of altitude_to_pressure — used only for display/reference."""
    return (ISA_T0 / ISA_L) * (1.0 - (P / ISA_P0) ** (1.0 / ISA_EXP))


def barometric_jacobian(x: np.ndarray) -> np.ndarray:
    """
    Row Jacobian of altitude_to_pressure evaluated at state vector x.

    x = [altitude (m),  velocity (m/s)]

    dP/dx[0] = dP/dh = −P₀·(L/T₀)·(g·M/R·L)·(1 − L·h/T₀)^(g·M/R·L − 1)
    dP/dx[1] = 0           (velocity does not affect pressure)

    Equivalently:  dP/dh = P(h) · (−g·M/R·L) · (L/T₀) / (1 − L·h/T₀)
    """
    h     = float(x[0])
    base  = 1.0 - ISA_L * h / ISA_T0              # dimensionless bracket term
    dP_dh = -ISA_P0 * (ISA_L / ISA_T0) * ISA_EXP * base ** (ISA_EXP - 1.0)
    return np.array([dP_dh, 0.0])


# ── Pressure sensor noise ─────────────────────────────────────────────────────

# BMP280 noise: ~1.2 Pa RMS (high-res mode).  We use 18 Pa to match the
# Phase 1 barometer model in altitude units: σ_alt = 1.5 m, |dP/dh|≈12 Pa/m
# → σ_P = 1.5 × 12 = 18 Pa.  Source: Bosch BMP280 DS001-19, Table 4.
PRESSURE_NOISE_STD = 18.0   # Pa


def simulate_pressure_sensor(traj: dict, seed: Optional[int] = None) -> np.ndarray:
    """
    Generate a raw pressure time-series in Pa from the ground-truth altitude.

    Models what a BMP280 actually outputs before any altitude conversion:
        z_P[i] = P( h_true[i] ) + η[i],    η ~ N(0, σ_P²)

    Returns shape-(n,) array in Pa.
    """
    rng           = np.random.default_rng(seed)
    true_pressure = np.vectorize(altitude_to_pressure)(traj["pos"])
    noise         = rng.normal(0.0, PRESSURE_NOISE_STD, size=len(traj["t"]))
    return true_pressure + noise


# ── Extended Kalman Filter ────────────────────────────────────────────────────

class ExtendedKalmanFilter:
    """
    EKF for 1-D vertical state  x = [altitude (m),  velocity (m/s)].

    State transition — LINEAR (same kinematic model as Phase 3):
        x[k+1] = F·x[k] + B·u[k]

    Measurement models:
        GPS    — LINEAR    z = x[0] + noise          → standard KF update
        Baro   — NONLINEAR z = P(x[0]) + noise       → EKF update with Jacobian

    The only difference from the Phase 3 KalmanFilter is in the barometer
    update: instead of a fixed H = [1, 0] we use the local Jacobian dP/dx
    re-evaluated at the current state estimate before every update.
    """

    def __init__(
        self,
        dt:          float,
        sigma_accel: float = AccelConfig().noise_std,
        sigma_q:     float = 6.1,           # near-optimal from Phase 4 sweep
        sigma_gps:   float = GPSConfig().noise_std,
        sigma_P:     float = PRESSURE_NOISE_STD,
        P0_diag:     tuple = (0.01, 0.01),
    ):
        self.dt = dt

        # ── State transition (linear kinematics) ──────────────────────────────
        # Identical to Phase 3 KalmanFilter.
        self.F = np.array([[1.0, dt],
                           [0.0, 1.0]])
        self.B = np.array([0.5 * dt**2, dt])

        # ── Process-noise covariance Q ─────────────────────────────────────────
        # "White noise jerk" model — sigma_q covers unmodelled dynamics and
        # accelerometer bias drift folded into an effective noise level.
        #
        # Q = σ_eff² · [[¼dt⁴, ½dt³], [½dt³, dt²]]
        sigma_eff = np.sqrt(sigma_accel**2 + sigma_q**2)
        se2 = sigma_eff**2
        self.Q = se2 * np.array([
            [0.25 * dt**4,  0.5 * dt**3],
            [0.5  * dt**3,  dt**2      ],
        ])

        # ── Linear GPS measurement ─────────────────────────────────────────────
        self.h_gps = np.array([1.0, 0.0])   # H = [1, 0]; measures altitude
        self.R_gps = sigma_gps**2

        # ── Nonlinear barometer: noise in Pa² ─────────────────────────────────
        # R_P is the variance of the pressure measurement error.
        # The Kalman gain converts Pa innovations to metre state corrections
        # via the Jacobian: K has units m/Pa, so K·(Pa) = m.
        self.R_P = sigma_P**2

        # ── Initial state and covariance ───────────────────────────────────────
        self.x = np.zeros(2)
        self.P = np.diag(P0_diag).astype(float)

    # ── Predict step (same as linear KF) ──────────────────────────────────────

    def predict(self, u_accel: float) -> None:
        """
        x̂⁻ = F·x̂ + B·u     kinematic propagation
        P⁻  = F·P·Fᵀ + Q    uncertainty grows with process noise
        """
        self.x = self.F @ self.x + self.B * u_accel
        self.P = self.F @ self.P @ self.F.T + self.Q

    # ── Generic EKF scalar measurement update ─────────────────────────────────

    def _update_ekf(
        self,
        z:      float,
        h_func: Callable[[np.ndarray], float],
        H_func: Callable[[np.ndarray], np.ndarray],
        R:      float,
    ) -> float:
        """
        EKF scalar measurement update.

        Compared to the linear KF (Phase 3), TWO things change:

        Linear KF               EKF
        ─────────────────────   ──────────────────────────────────────────
        y = z − H·x̂⁻          y = z − h(x̂⁻)   ← nonlinear prediction
        S = H·P⁻·Hᵀ + R       S = H(x̂⁻)·P⁻·H(x̂⁻)ᵀ + R   ← local H
        K = P⁻·Hᵀ/S           K = P⁻·H(x̂⁻)ᵀ/S
        (everything else: identical)

        h_func : nonlinear measurement function x → scalar
        H_func : Jacobian function x → row-vector
        R      : scalar measurement noise variance (in measurement units²)
        """
        H = H_func(self.x)                   # local Jacobian at x̂⁻  (shape 2,)
        y = z - float(h_func(self.x))         # innovation using full nonlinear h

        S = float(H @ self.P @ H) + R         # innovation covariance
        K = (self.P @ H) / S                  # Kalman gain (shape 2,)

        self.x = self.x + K * y              # state correction

        # Joseph form — numerically stable, keeps P symmetric and positive-def
        I_KH = np.eye(2) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * R

        return float(y)   # return innovation for diagnostics

    # ── Barometer update (EKF — nonlinear pressure model) ─────────────────────

    def update_baro_pressure(self, z_P: float) -> float:
        """
        Update with a raw pressure measurement z_P (Pa).

        Nonlinear measurement function:
            h(x) = P₀·(1 − L·x[0]/T₀)^(g·M/R·L)   [Pa]

        Jacobian (re-computed at current x̂ each call):
            H(x) = barometric_jacobian(x)            [Pa/m, 0]

        The returned innovation is in Pa.
        """
        return self._update_ekf(
            z      = z_P,
            h_func = lambda x: altitude_to_pressure(float(x[0])),
            H_func = barometric_jacobian,
            R      = self.R_P,
        )

    # ── GPS update (linear — EKF reduces to standard KF when H is constant) ───

    def update_gps(self, z_gps: float) -> float:
        """
        Update with a GPS altitude fix (m).

        Linear measurement: h(x) = [1,0]·x → EKF = standard KF.
        The Jacobian is the constant row vector [1, 0], evaluated below directly.
        Innovation is returned in metres.
        """
        H = self.h_gps
        y = z_gps - float(H @ self.x)
        S = float(H @ self.P @ H) + self.R_gps
        K = (self.P @ H) / S
        self.x = self.x + K * y
        I_KH   = np.eye(2) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * self.R_gps
        return float(y)

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def pos(self)     -> float: return float(self.x[0])
    @property
    def vel(self)     -> float: return float(self.x[1])
    @property
    def pos_std(self) -> float: return float(np.sqrt(self.P[0, 0]))
    @property
    def vel_std(self) -> float: return float(np.sqrt(self.P[1, 1]))


# ── Run EKF over a full trajectory ────────────────────────────────────────────

def run_ekf(
    traj:   dict,
    sensors: dict,
    P_meas: np.ndarray,
    ekf:    Optional[ExtendedKalmanFilter] = None,
) -> dict:
    """
    Step the EKF through the full flight.

    Predict-update cycle at each step k:
      1. PREDICT       — accelerometer as control input
      2. GPS UPDATE    — if a fix is available (1 Hz, linear measurement)
      3. BARO UPDATE   — every step (100 Hz, nonlinear pressure measurement)

    P_meas : array of raw pressure measurements (Pa), shape (n,)

    Returns per-step history arrays and the recorded Jacobian magnitude
    (|dP/dh| at each step), which shows the EKF's local linearisation point
    varying as altitude changes throughout the flight.
    """
    dt = float(traj["t"][1] - traj["t"][0])
    n  = len(traj["t"])

    if ekf is None:
        ekf = ExtendedKalmanFilter(dt=dt)

    # Initialise from known launch conditions
    ekf.x = np.array([traj["pos"][0], traj["vel"][0]])

    accel_meas = sensors["accel"]["measurement"]
    gps_meas   = sensors["gps"]["measurement"]

    pos_est  = np.zeros(n)
    vel_est  = np.zeros(n)
    pos_std  = np.zeros(n)
    vel_std  = np.zeros(n)
    jacobian = np.zeros(n)   # |dP/dh| at each step (Pa/m)
    gps_inno = np.full(n, np.nan)
    P_inno   = np.full(n, np.nan)   # barometer innovation in Pa

    pos_est[0]  = ekf.pos
    vel_est[0]  = ekf.vel
    pos_std[0]  = ekf.pos_std
    vel_std[0]  = ekf.vel_std
    jacobian[0] = abs(barometric_jacobian(ekf.x)[0])

    for i in range(1, n):
        ekf.predict(accel_meas[i - 1])

        if not np.isnan(gps_meas[i]):
            gps_inno[i] = ekf.update_gps(gps_meas[i])

        P_inno[i]   = ekf.update_baro_pressure(P_meas[i])
        jacobian[i] = abs(barometric_jacobian(ekf.x)[0])   # local slope Pa/m

        pos_est[i] = ekf.pos
        vel_est[i] = ekf.vel
        pos_std[i] = ekf.pos_std
        vel_std[i] = ekf.vel_std

    return {
        "pos":      pos_est,
        "vel":      vel_est,
        "pos_std":  pos_std,
        "vel_std":  vel_std,
        "jacobian": jacobian,   # Pa/m — the EKF's local linearisation slope
        "gps_inno": gps_inno,   # m
        "P_inno":   P_inno,     # Pa
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_ekf_comparison(
    traj:       dict,
    sensors:    dict,
    kf_result:  dict,
    ekf_result: dict,
    save_path:  Optional[str] = None,
) -> None:
    """
    Three-panel comparison of EKF vs linear KF vs ground truth.

    Panel 1 — Position: both filters against truth (±2σ bands).
    Panel 2 — Position error: EKF and linear KF error side by side.
    Panel 3 — Jacobian magnitude: |dP/dh| over time, showing the local
               linearisation slope the EKF uses at each step.  This tracks
               the altitude profile: |dP/dh| is largest near the ground
               (where the atmosphere is densest) and smallest at apogee.
    """
    t = traj["t"]

    kf_pos_err  = kf_result["pos"]  - traj["pos"]
    ekf_pos_err = ekf_result["pos"] - traj["pos"]
    kf_rmse     = float(np.sqrt(np.mean(kf_pos_err**2)))
    ekf_rmse    = float(np.sqrt(np.mean(ekf_pos_err**2)))

    # Jacobian at sea level for reference line
    J_sea_level = abs(barometric_jacobian(np.array([0.0, 0.0]))[0])

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    fig.suptitle(
        "Phase 5 — Extended Kalman Filter: Nonlinear Barometric Pressure Model\n"
        "EKF (pressure) vs Linear KF (altitude) vs Ground Truth",
        fontsize=11, y=0.99,
    )

    # ── Panel 1: Position ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.fill_between(t,
                    ekf_result["pos"] - 2 * ekf_result["pos_std"],
                    ekf_result["pos"] + 2 * ekf_result["pos_std"],
                    color="darkorange", alpha=0.20, label="EKF ±2σ")
    ax.fill_between(t,
                    kf_result["pos"] - 2 * kf_result["pos_std"],
                    kf_result["pos"] + 2 * kf_result["pos_std"],
                    color="mediumseagreen", alpha=0.20, label="Linear KF ±2σ")
    ax.plot(t, traj["pos"],      color="steelblue",      linewidth=2.2,
            label="ground truth", zorder=5)
    ax.plot(t, kf_result["pos"],  color="mediumseagreen", linewidth=1.4,
            label=f"linear KF  RMSE={kf_rmse:.2f} m")
    ax.plot(t, ekf_result["pos"], color="darkorange",     linewidth=1.4,
            linestyle="--", label=f"EKF        RMSE={ekf_rmse:.2f} m")
    ax.set_ylabel("Altitude (m)")
    ax.set_ylim(bottom=-5)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_title("Position — both filters track truth; EKF uses pressure, linear KF uses altitude",
                 fontsize=9, loc="left")

    # ── Panel 2: Position error ───────────────────────────────────────────────
    ax = axes[1]
    ax.fill_between(t,
                    -2 * ekf_result["pos_std"],
                     2 * ekf_result["pos_std"],
                    color="darkorange", alpha=0.20, label="EKF ±2σ uncertainty")
    ax.plot(t, kf_pos_err,  color="mediumseagreen", linewidth=1.2,
            label=f"linear KF error  (RMSE={kf_rmse:.2f} m)")
    ax.plot(t, ekf_pos_err, color="darkorange",     linewidth=1.2,
            linestyle="--", label=f"EKF error        (RMSE={ekf_rmse:.2f} m)")
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.4)
    ax.set_ylabel("Position error (m)")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_title("Error — similar performance; EKF uses the correct nonlinear model",
                 fontsize=9, loc="left")

    # ── Panel 3: Jacobian — local linearisation slope ─────────────────────────
    ax = axes[2]
    ax.plot(t, ekf_result["jacobian"], color="darkorange", linewidth=1.4,
            label="|dP/dh| at current EKF state estimate (Pa/m)")
    ax.axhline(J_sea_level, color="steelblue", linewidth=1.0,
               linestyle=":", alpha=0.7,
               label=f"sea-level constant H = {J_sea_level:.2f} Pa/m\n"
                     f"(what a linear filter assumes throughout)")

    # Shade the gap to show error introduced by using a constant slope
    ax.fill_between(t,
                    ekf_result["jacobian"],
                    J_sea_level,
                    color="tomato", alpha=0.15,
                    label="error from using constant H")

    ax.set_ylabel("|dP/dh|  (Pa/m)")
    ax.set_xlabel("Time (s)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_title(
        "EKF Jacobian — local slope dP/dh re-computed each step; "
        "tracks altitude (lowest at apogee, recovers on descent)",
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
    from src.tuning import make_filter

    traj    = generate_trajectory(dt=0.01, t_max=25.0)
    sensors = simulate_all_sensors(traj, seed=42)
    dt      = float(traj["t"][1] - traj["t"][0])

    # ── Pressure sensor (EKF input) ───────────────────────────────────────────
    P_meas = simulate_pressure_sensor(traj, seed=42)

    # ── Run EKF ───────────────────────────────────────────────────────────────
    ekf        = ExtendedKalmanFilter(dt=dt)
    ekf_result = run_ekf(traj, sensors, P_meas, ekf=ekf)

    # ── Run Linear KF with same sigma_q for fair comparison ──────────────────
    # Use near-optimal tuning from Phase 4: sigma_q=6.1.  The barometer here
    # is the Phase 1 altitude-domain reading (not pressure), so this is the
    # direct comparison: nonlinear EKF vs linear KF on equivalent sensor noise.
    kf_compare = KalmanFilter(dt=dt, sigma_q=6.1,
                              sigma_baro=BaroConfig().noise_std * 1.5)
    kf_result  = run_filter(traj, sensors, kf=kf_compare)

    kf_pos_err  = kf_result["pos"]  - traj["pos"]
    ekf_pos_err = ekf_result["pos"] - traj["pos"]
    kf_rmse     = float(np.sqrt(np.mean(kf_pos_err**2)))
    ekf_rmse    = float(np.sqrt(np.mean(ekf_pos_err**2)))

    # Jacobian range over the flight
    J_min  = float(ekf_result["jacobian"].min())
    J_max  = float(ekf_result["jacobian"].max())
    J_sea  = abs(barometric_jacobian(np.array([0.0, 0.0]))[0])
    J_apog = abs(barometric_jacobian(
        np.array([float(traj["pos"].max()), 0.0])
    )[0])

    print("=== Phase 5: EKF Results ===")
    print(f"  Trajectory apogee altitude  : {traj['pos'].max():.1f} m")
    print()
    print(f"  Linear KF (altitude baro)   RMSE = {kf_rmse:.3f} m")
    print(f"  EKF       (pressure baro)   RMSE = {ekf_rmse:.3f} m")
    print()
    print("  Jacobian |dP/dh| (local linearisation slope):")
    print(f"    At sea level  (h=0):      {J_sea:.3f} Pa/m")
    print(f"    At apogee     (h={traj['pos'].max():.0f} m): {J_apog:.3f} Pa/m")
    print(f"    Change:                   {abs(J_apog-J_sea)/J_sea*100:.2f}%")
    print(f"    Range seen in flight:     [{J_min:.3f}, {J_max:.3f}] Pa/m")
    print()
    print("  Interpretation:")
    print(f"    The Jacobian changes by only {(J_max - J_min) / J_max * 100:.1f}% across this 138 m flight,")
    print("    so the linear KF and EKF achieve similar RMSE here.  On a")
    print("    high-altitude vehicle (1000 m+) the Jacobian changes by 6%+,")
    print("    making the EKF's local re-linearisation meaningfully more accurate.")

    plot_ekf_comparison(traj, sensors, kf_result, ekf_result,
                        save_path="results/phase5_ekf_comparison.png")
