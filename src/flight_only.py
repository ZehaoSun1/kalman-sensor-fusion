"""
Flight-only scoring (Dec 2026).

Phases 3 to 5 score every filter over the full 25 s run, but the rocket lands
at about 21.2 s. At touchdown the simulated velocity jumps to zero in one step
while the simulated acceleration stays at zero, so the accelerometer never
feels the impact. The estimates keep falling, and that glitch dominates the
full-run score. This script scores the same filters both ways:

  full run : t = 0 to 25 s, the way Phases 3 to 5 did it
  in flight: launch to touchdown only

It also adds the missing impact to the accelerometer, to show that the glitch
is the cause.

Run with:  python -m src.flight_only          (seed 42 and 200 seeds, ~2 min)
"""
import numpy as np

from src.trajectory import generate_trajectory
from src.sensors import simulate_all_sensors, BaroConfig
from src.dead_reckoning import dead_reckon
from src.kalman_filter import run_filter
from src.tuning import make_filter, sweep_qr, find_best_config
from src.ekf import ExtendedKalmanFilter, run_ekf, simulate_pressure_sensor

N_SEEDS = 200
Q_FIRST, Q_TUNED = 0.5, 6.1
Q_GRID, R_GRID = np.logspace(-2, 1, 15), np.logspace(-1, 1, 15)


def rmse(err):
    return float(np.sqrt(np.mean(err ** 2)))


def landing_index(traj):
    """First step at which the rocket is back on the ground."""
    up = int(np.argmax(traj["pos"]))
    return up + int(np.argmax(traj["pos"][up:] <= 0.0))


def add_impact(sensors, traj, k):
    """Copy the sensors with the touchdown impulse put into the accelerometer."""
    dt = traj["t"][1] - traj["t"][0]
    acc = dict(sensors["accel"]); acc["measurement"] = acc["measurement"].copy()
    acc["measurement"][k] += (0.0 - traj["vel"][k]) / dt
    out = dict(sensors); out["accel"] = acc
    return out


def main():
    traj = generate_trajectory(dt=0.01, t_max=25.0)
    dt, pos = 0.01, traj["pos"]
    k = landing_index(traj)
    print(f"Touchdown at t = {traj['t'][k]:.2f} s of {traj['t'][-1]:.2f} s")

    def errors(sensors, seed=None):
        out = {
            "dead reckoning": dead_reckon(pos[0], traj["vel"][0], sensors["accel"]["measurement"], dt)["pos"] - pos,
            "first tuning (q = 0.5)": run_filter(traj, sensors, kf=make_filter(dt, Q_FIRST, 1.0))["pos"] - pos,
            "tuned (q = 6.1)": run_filter(traj, sensors, kf=make_filter(dt, Q_TUNED, 1.0))["pos"] - pos,
        }
        return out

    s42 = simulate_all_sensors(traj, seed=42)
    e = errors(s42)
    grid = sweep_qr(traj, s42, Q_GRID, R_GRID)
    q, r, _ = find_best_config(grid, Q_GRID, R_GRID)
    e["sweep winner, full-run score"] = run_filter(traj, s42, kf=make_filter(dt, q, r))["pos"] - pos
    cut = lambda d: {n: (v[:k + 1] if isinstance(v, np.ndarray) and len(v) == len(pos) else v) for n, v in d.items()}
    t_fly = cut(traj)
    s_fly = {n: (cut(v) if isinstance(v, dict) else v) for n, v in s42.items()}
    grid_fly = sweep_qr(t_fly, s_fly, Q_GRID, R_GRID)
    qf, rf, _ = find_best_config(grid_fly, Q_GRID, R_GRID)
    e["sweep winner, in-flight score"] = run_filter(traj, s42, kf=make_filter(dt, qf, rf))["pos"] - pos
    ekf = run_ekf(traj, s42, simulate_pressure_sensor(traj, seed=42), ekf=ExtendedKalmanFilter(dt=dt))
    e["extended filter (q = 6.1)"] = ekf["pos"] - pos

    print("\nSeed 42, position RMSE (m)          full run   in flight")
    for n, v in e.items():
        print(f"  {n:32s} {rmse(v):8.3f} {rmse(v[:k + 1]):10.3f}")
    print(f"  full-run winner : q = {q:.2f}, r_scale = {r:.2f}, q/r = {q / r:.2f}")
    print(f"  in-flight winner: q = {qf:.2f}, r_scale = {rf:.2f}, q/r = {qf / rf:.2f}   (first tuning q/r = 0.50)")
    dr = e["dead reckoning"]
    print(f"  dead reckoning at the end of the run: {dr[-1]:+.1f} m")
    f = e["first tuning (q = 0.5)"]
    print(f"  share of the first tuning's squared error after touchdown: {100 * (f[k + 1:] ** 2).sum() / (f ** 2).sum():.1f}%")

    e2 = errors(add_impact(s42, traj, k))
    print("\nSeed 42 with the impact added to the accelerometer, full run (m)")
    for n, v in e2.items():
        print(f"  {n:32s} {rmse(v):8.3f}")

    full, fly = [], []
    for seed in range(N_SEEDS):
        ev = list(errors(simulate_all_sensors(traj, seed=seed)).values())
        full.append([rmse(v) for v in ev]); fly.append([rmse(v[:k + 1]) for v in ev])
    full, fly = np.array(full), np.array(fly)
    print(f"\nMean over seeds 0 to {N_SEEDS - 1} (m)            full run   in flight")
    for i, n in enumerate(list(e)[:3]):
        print(f"  {n:32s} {full[:, i].mean():8.3f} {fly[:, i].mean():10.3f}")
    print(f"  first tuning beats tuned in flight in {100 * (fly[:, 1] < fly[:, 2]).mean():.1f}% of seeds")
    return fly, full


if __name__ == "__main__":
    main()
