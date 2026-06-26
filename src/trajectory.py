"""
Phase 0: Ground truth trajectory generator.

Models a 1-D model rocket ascent with three phases:
  1. Powered ascent  (0 <= t < t_burn)  — constant engine thrust
  2. Coast           (t_burn <= t)      — engine out, still rising under gravity
  3. Descent         (after apogee)     — gravity + parachute drag

This is the "answer key": exact position, velocity, and acceleration at every
timestep.  The Kalman filter in Phase 3 is graded against these arrays.

Integration: 4th-order Runge-Kutta (RK4), which is far more accurate than
simple Euler integration for smooth ODEs with small step sizes.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

# ── Physical constant ─────────────────────────────────────────────────────────
G = 9.81  # m/s²  — standard gravitational acceleration

# ── Default vehicle parameters (loosely: Estes D-class model rocket) ─────────
DEFAULT_MASS   = 0.5   # kg    — airframe + expended motor casing
DEFAULT_THRUST = 20.0  # N     — average thrust during burn
DEFAULT_T_BURN = 1.5   # s     — motor burn duration
DEFAULT_C_DRAG = 0.5   # N·s/m — linear parachute drag coefficient
                       #   terminal velocity = m·g / c = 0.5×9.81/0.5 ≈ 9.8 m/s


# ── Physics helpers ───────────────────────────────────────────────────────────

def _net_accel(t: float, v: float,
               t_burn: float, mass: float,
               thrust: float, c_drag: float) -> float:
    """
    Net vertical acceleration at time t with instantaneous velocity v.

    Newton's 2nd law:  a = ΣF / m

      ΣF = F_thrust(t)  +  F_gravity  +  F_drag(v)

      F_thrust  =  thrust   if t < t_burn   (engine firing)
                =  0        otherwise

      F_gravity =  -m·g     (always downward)

      F_drag    =  +c_drag·|v|   if v < 0   (parachute; opposes descent)
                =  0             if v >= 0   (ascent: drag ignored for simplicity)
    """
    f_thrust  = thrust if t < t_burn else 0.0
    f_gravity = -mass * G
    f_drag    = c_drag * abs(v) if v < 0.0 else 0.0

    return (f_thrust + f_gravity + f_drag) / mass


# ── Main trajectory generator ─────────────────────────────────────────────────

def generate_trajectory(
    dt: float = 0.01,
    t_max: float = 25.0,
    mass: float = DEFAULT_MASS,
    thrust: float = DEFAULT_THRUST,
    t_burn: float = DEFAULT_T_BURN,
    c_drag: float = DEFAULT_C_DRAG,
) -> dict:
    """
    Integrate the rocket's equations of motion using 4th-order Runge-Kutta.

    State vector:  y = [position (m),  velocity (m/s)]
    ODE:           dy/dt = [velocity,  _net_accel(t, velocity)]

    Parameters
    ----------
    dt    : timestep in seconds
    t_max : simulation end time in seconds
    mass, thrust, t_burn, c_drag : vehicle parameters (see module constants)

    Returns
    -------
    dict with numpy arrays (all shape (n,)):
        't'     — time stamps (s)
        'pos'   — altitude (m), clamped to >= 0 after landing
        'vel'   — vertical velocity (m/s), positive = upward
        'accel' — vertical acceleration (m/s²), positive = upward
    """
    times = np.arange(0.0, t_max, dt)
    n = len(times)

    pos   = np.zeros(n)
    vel   = np.zeros(n)
    accel = np.zeros(n)

    # t = 0: rocket at rest on the launch pad
    accel[0] = _net_accel(0.0, 0.0, t_burn, mass, thrust, c_drag)

    for i in range(1, n):
        t0 = times[i - 1]
        p0 = pos[i - 1]
        v0 = vel[i - 1]

        # Once the rocket touches back down, hold state at zero
        if p0 <= 0.0 and i > 1:
            pos[i:]   = 0.0
            vel[i:]   = 0.0
            accel[i:] = 0.0
            break

        # ── RK4: four slope estimates per step ────────────────────────────────
        # Each k_v is a slope for velocity (= acceleration).
        # Each k_p is a slope for position (= velocity).

        k1_v = _net_accel(t0,          v0,               t_burn, mass, thrust, c_drag)
        k1_p = v0

        k2_v = _net_accel(t0 + dt/2,   v0 + k1_v*dt/2,  t_burn, mass, thrust, c_drag)
        k2_p = v0 + k1_v * dt / 2

        k3_v = _net_accel(t0 + dt/2,   v0 + k2_v*dt/2,  t_burn, mass, thrust, c_drag)
        k3_p = v0 + k2_v * dt / 2

        k4_v = _net_accel(t0 + dt,     v0 + k3_v*dt,    t_burn, mass, thrust, c_drag)
        k4_p = v0 + k3_v * dt

        # Weighted average:  y(t+dt) = y(t) + (dt/6)·(k1 + 2k2 + 2k3 + k4)
        vel[i] = v0 + (dt / 6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v)
        pos[i] = p0 + (dt / 6.0) * (k1_p + 2*k2_p + 2*k3_p + k4_p)
        accel[i] = _net_accel(times[i], vel[i], t_burn, mass, thrust, c_drag)

    return {"t": times, "pos": pos, "vel": vel, "accel": accel}


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_trajectory(traj: dict, save_path: Optional[str] = None) -> None:
    """Plot altitude, velocity, and acceleration vs. time on shared x-axis."""
    t = traj["t"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Phase 0 — Ground Truth Trajectory (1-D Rocket Ascent)", fontsize=13)

    axes[0].plot(t, traj["pos"], color="steelblue", linewidth=1.8, label="altitude")
    axes[0].set_ylabel("Altitude (m)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, traj["vel"], color="darkorange", linewidth=1.8, label="velocity")
    axes[1].axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, traj["accel"], color="forestgreen", linewidth=1.8, label="acceleration")
    axes[2].axhline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)
    axes[2].set_ylabel("Acceleration (m/s²)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")

    plt.show()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    traj = generate_trajectory()
    t, pos, vel = traj["t"], traj["pos"], traj["vel"]

    apogee_idx = int(np.argmax(pos))
    burnout_idx = int(DEFAULT_T_BURN / 0.01)
    land_candidates = np.where((pos <= 0.05) & (t > 1.0))[0]
    land_time = t[land_candidates[0]] if len(land_candidates) else t[-1]

    print("=== Phase 0: Ground Truth Summary ===")
    print(f"  Burnout velocity  : {vel[burnout_idx]:7.2f} m/s  at t = {DEFAULT_T_BURN:.2f} s")
    print(f"  Apogee altitude   : {pos[apogee_idx]:7.2f} m    at t = {t[apogee_idx]:.2f} s")
    print(f"  Apogee velocity   : {vel[apogee_idx]:7.2f} m/s  (should be ~0)")
    print(f"  Approx. landing   :                  t = {land_time:.2f} s")

    plot_trajectory(traj, save_path="results/phase0_ground_truth.png")
