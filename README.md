# Kalman Filter State Estimator for Rocket Flight Telemetry

A Python implementation of sensor fusion and state estimation for a simulated
model-rocket flight. The project reconstructs a vehicle's true position and
velocity from realistic, noisy sensor data — the same problem every real
flight computer solves. Built incrementally across six phases to show *why*
each step is needed, not just *that* it works.

---

## The Problem

A flight simulation gives us the vehicle's **true** state at every instant.
A real flight computer never sees this — it only sees noisy, biased sensor
readings and must *estimate* the truth from them. This project builds that
estimation layer.

| Source of error | Effect |
|---|---|
| Accelerometer white noise | Position error grows as a random walk when integrated |
| Accelerometer bias drift | Systematic offset accumulates without bound |
| GPS noise + dropouts | Sparse, inaccurate absolute position fixes |
| Barometer noise + drift | Continuous but biased altitude readings |

Naively integrating the accelerometer ("dead-reckoning") produces a position
error that grows unboundedly over time. The Kalman filter fuses all sensors
together, weighting each source by how much it should be trusted, and
achieves dramatically lower error.

---

## Project Structure

```
src/
  trajectory.py     Phase 0 — ground truth trajectory generator (RK4)
  sensors.py        Phase 1 — sensor noise models (accel, GPS, barometer)
  dead_reckoning.py Phase 2 — naive integration showing error accumulation
  kalman_filter.py  Phase 3 — linear Kalman filter
  tuning.py         Phase 4 — Q/R sensitivity sweep and heatmap
  ekf.py            Phase 5 — Extended Kalman Filter (nonlinear baro model)
  flight_only.py    Rescores every filter from launch to touchdown only

tests/              One test file per phase (78 tests total)
results/            Output plots saved here
```

---

## Methods

### Phase 0 — Ground Truth Trajectory

A 1-D model rocket ascent is simulated using 4th-order Runge–Kutta integration
with three flight phases: powered ascent (constant thrust), coast to apogee,
and parachute descent. The resulting arrays of exact position, velocity, and
acceleration serve as the answer key for grading every filter later.

Vehicle parameters (loosely: Estes D-class motor):

| Parameter | Value |
|---|---|
| Mass | 0.5 kg |
| Thrust | 20 N for 1.5 s |
| Apogee | ~138 m |
| Descent | linear drag, terminal velocity ≈ 9.8 m/s |

### Phase 1 — Sensor Noise Models

Each sensor corrupts the ground truth in a physically realistic way.
Two fundamentally different error types are modelled:

- **Noise** — zero-mean, random, sample-to-sample independent. Averages toward
  zero given enough samples.
- **Bias drift** — a slow, systematic offset that accumulates over time. Does
  *not* average out.

| Sensor | Rate | Noise std | Bias / drift | Source |
|---|---|---|---|---|
| Accelerometer | 100 Hz | 0.05 m/s² | 0.005 m/s²/√s drift | MPU-6050 datasheet |
| GPS | 1 Hz | 3.0 m | none (occasional dropout) | u-blox NEO-6 datasheet |
| Barometer | 100 Hz | 1.0 m | 0.02 m/√s drift | BMP280 datasheet |

### Phase 2 — Why Naive Integration Fails

Integrating the noisy accelerometer to get velocity, then integrating again
for position ("dead-reckoning"), produces a position estimate whose error
grows without bound:

- Each integration step accumulates the sample noise into a random walk.
- The bias drift term adds a slowly-growing systematic offset on top.
- In flight, position error is **1.95 m RMSE** on the seed used here, and still
  growing at touchdown. (Over the full 25 s run it reads 6.89 m, but most of that
  is a landing glitch in the simulation. See "Flight-only scoring" below.)

This is the core motivation for needing a smarter filter.

### Phase 3 — Linear Kalman Filter

The Kalman filter maintains a probability distribution over the vehicle's
state, represented as a Gaussian with mean $\hat{x}$ and covariance $P$.
At each timestep it alternates between two steps:

**Predict** — propagate forward using the physics model:

$$\hat{x}^- = F\hat{x} + Bu \qquad P^- = FPF^\top + Q$$

**Update** — incorporate the new sensor reading:

$$y = z - H\hat{x}^- \qquad S = HP^-H^\top + R \qquad K = P^-H^\top S^{-1}$$

$$\hat{x} = \hat{x}^- + Ky \qquad P = (I - KH)P^-(I - KH)^\top + KRK^\top$$

The **Kalman gain** $K$ is the key: when $P^-$ is large (uncertain prediction)
$K$ is large and the filter trusts the sensor more. When $R$ is large (noisy
sensor) $K$ is small and the filter trusts the prediction more. The optimal
blend is computed automatically.

State vector: $x = [\text{position (m)},\ \text{velocity (m/s)}]$

Sensors fused: accelerometer as control input $u$; GPS and barometer as
position measurements $z$.

Phase 3 result with default tuning, in flight: **0.09 m RMSE** vs. **1.95 m** for
dead-reckoning. Scored over the full 25 s run the same two read 2.48 m and
6.89 m; see "Flight-only scoring" below for why those are misleading.

### Phase 4 — Filter Tuning and Sensitivity Analysis

Two parameters control the filter's behaviour:

- **$\sigma_q$ (process noise)** — how much the filter trusts its own physics
  prediction between measurements. High $\sigma_q$ → large $Q$ → high Kalman
  gain → filter chases sensors aggressively (responsive but jittery). Low
  $\sigma_q$ → small $Q$ → low Kalman gain → filter ignores sensors
  (smooth but sluggish).

- **$r\_\text{scale}$ (measurement noise scale)** — how noisy the sensors are
  assumed to be. High $r\_\text{scale}$ → large $R$ → filter distrusts sensors
  → sluggish. Low $r\_\text{scale}$ → small $R$ → filter over-trusts sensors
  → jittery.

A 15×15 log-spaced grid sweep over both parameters produces a **RMSE heatmap**
showing a clear optimal valley. **These scores cover the full 25 s run, which
includes 3.8 s after touchdown**, and that turns out to decide the winner:

| Configuration | $\sigma_q$ | $r\_\text{scale}$ | Full-run RMSE |
|---|---|---|---|
| Phase 3 default | 0.5 | 1.0 | 2.48 m |
| Sweep optimum | 6.1 | 0.19 | **0.26 m** |
| Sluggish | 0.001 | 10.0 | 6.57 m |

### Flight-only scoring (December 2026 correction)

The rocket lands at 21.2 s. At touchdown the simulated velocity jumps from about
−9.8 m/s to zero in one step, but the simulated acceleration stays at zero, so the
accelerometer never feels the impact. Every estimate keeps falling. By the end of
the run dead-reckoning is 31 m underground, and 99.9% of the Phase 3 filter's
squared error comes from after the landing. `python -m src.flight_only` scores the
same filters from launch to touchdown only:

| Position RMSE | Full run (seed 42) | In flight (seed 42) | In flight (mean of 200 seeds) |
|---|---|---|---|
| Dead-reckoning | 6.89 m | 1.95 m | 0.86 m |
| Phase 3 default, $\sigma_q = 0.5$ | 2.48 m | **0.09 m** | **0.11 m** |
| $\sigma_q = 6.1$ | 0.45 m | 0.15 m | 0.16 m |
| Full-run sweep optimum | 0.26 m | 0.22 m | |
| EKF, $\sigma_q = 6.1$ | 0.48 m | 0.22 m | |

So the earlier conclusion here, that $\sigma_q = 0.5$ was too small, was wrong. The
larger process noise only won because it recovers faster from an impact the
simulated accelerometer missed. In flight the Phase 3 default beats
$\sigma_q = 6.1$ in 95.5% of 200 seeds, and a sweep scored on flight only picks
nearly the same $\sigma_q / r\_\text{scale}$ ratio (0.52) as the default (0.50).
Adding the missing impact to the accelerometer removes the effect.

The full-run optimum also told the filter its sensors were ~5× better than their
datasheets, so it was never a physically grounded choice.

### Phase 5 — Extended Kalman Filter (EKF)

The linear KF requires all relationships to be linear. A real barometer
physically measures **air pressure**, not altitude. Pressure follows the ISA
barometric formula, which is nonlinear in altitude:

$$P(h) = P_0 \left(1 - \frac{Lh}{T_0}\right)^{gM/RL}$$

The EKF handles this by **linearising locally** at each step. Instead of a
fixed measurement matrix $H$, the EKF computes the **Jacobian** — the local
slope of $P(h)$ at the current altitude estimate:

$$H = \frac{\partial P}{\partial x}\bigg|_{\hat{x}^-} = \left[-P_0 \frac{L}{T_0} \frac{gM}{RL} \left(1 - \frac{Lh}{T_0}\right)^{gM/RL - 1},\ 0\right]$$

The predict step is identical to the linear KF (kinematics are linear). In
the update step, the innovation uses the full nonlinear function:

$$y = z_P - P(\hat{h}^-)$$

and the Kalman gain is computed with the local $H$ instead of a fixed matrix.

Both Phase 5 filters use $\sigma_q = 6.1$ (the full-run sweep's process noise) with **datasheet-spec measurement noise** ($\sigma_\text{GPS} = 3.0$ m,
$\sigma_P = 18$ Pa $\approx 1.5$ m altitude equivalent) — *not* Phase 4's
aggressive $r\_\text{scale} = 0.19$ tuning. This is intentional: the goal is
to isolate the effect of the nonlinear measurement model, not to chase the
lowest possible RMSE. The comparison is not exactly even: the simulated pressure
sensor is a little noisier (about 1.5 m of altitude) than the altitude reading the
linear filter gets (1.0 m).

| Method | $\sigma_q$ | $r\_\text{scale}$ | RMSE | Notes |
|---|---|---|---|---|
| Linear KF (altitude baro) | 6.1 | 1.0 (default) | 0.45 m | pre-inverts pressure to altitude |
| EKF (pressure baro) | 6.1 | 1.0 (default) | 0.48 m | handles nonlinearity internally |

(Full-run scores. In flight only, the two are 0.15 m and 0.22 m.)

The noisier pressure sensor accounts for the gap: given the same barometer noise,
the two filters score the same in flight (0.149 m). This comparison does not show
an EKF advantage.

The two are nearly identical on this 138 m trajectory because $|dP/dh|$
changes by only ~1.3% between ground and apogee. The EKF's advantage grows
with altitude: at 1000 m the Jacobian changes by 6.5%; at 3000 m by 21%.

---

## Results

### Naive Integration vs. Kalman Filter

![Phase 3 result](results/phase3_kalman_filter.png)

The Kalman filter tracks the flight closely, including at apogee. Over the full run
84.9% of its errors fall inside its own ±2σ band, less than the expected 95%,
because of the landing glitch described above. Dead-reckoning drifts away.

### Q/R Tuning Sensitivity

![Phase 4 heatmap](results/phase4_tuning_heatmap.png)

The heatmap shows a clear optimal valley running diagonally from moderate-Q /
low-R (trust sensors) toward lower-Q / higher-R (trust model). Moving off
this ridge in either direction increases RMSE rapidly.

![Phase 4 behaviour](results/phase4_behavior_examples.png)

The three qualitative regimes on the same sensor data: near-optimal tracks
truth closely; jittery amplifies sensor noise into velocity; sluggish
accumulates systematic lag and cannot recover post-landing.

### EKF vs. Linear KF

![Phase 5 EKF](results/phase5_ekf_comparison.png)

The third panel shows the EKF's Jacobian $|dP/dh|$ varying as altitude
changes — this is the local linearisation slope being recomputed each step.
A linear filter uses the sea-level constant (12.0 Pa/m) for the entire
flight; the EKF adapts it continuously.

Both filters here use identical tuning ($\sigma_q = 6.1$, datasheet-spec $R$),
but the pressure sensor is noisier, so the gap is not the measurement model alone.

---

## Limitations

1. **1-D model.** The filter estimates only vertical position and velocity.
   A real flight computer needs 3-D position, velocity, and orientation — a
   9+ state vector with a gyroscope fused in.

2. **Linear dynamics.** The state-transition model assumes constant-velocity
   kinematics between control inputs. Aerodynamic forces (drag, wind gusts)
   are absorbed into the process noise $Q$ rather than modelled explicitly.

3. **Gaussian noise only.** The sensor models use Gaussian distributions.
   Real GPS errors include non-Gaussian multipath effects; barometer errors
   include weather-driven jumps that are not random walks.

4. **No data-association problem.** With a single vehicle and known sensors,
   there is no ambiguity about which measurement comes from which object.
   Multi-target tracking requires additional machinery (e.g. JPDA, MHT).

5. **Fixed $Q$ and $R$.** An adaptive filter (e.g. Sage–Husa) would estimate
   $Q$ and $R$ online from the innovation sequence rather than requiring manual
   tuning.

---

## How to Run

```bash
# 1. Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run any phase (saves plot to results/)
python -m src.trajectory        # Phase 0: ground truth
python -m src.sensors           # Phase 1: sensor noise
python -m src.dead_reckoning    # Phase 2: naive integration
python -m src.kalman_filter     # Phase 3: linear Kalman filter
python -m src.tuning            # Phase 4: Q/R sweep (takes ~10 s)
python -m src.ekf               # Phase 5: EKF comparison
python -m src.flight_only       # flight-only scoring, seed 42 and 200 seeds

# 4. Run the full test suite (78 tests)
python -m pytest tests/ -v
```

Dependencies: `numpy`, `matplotlib`, `scipy`, `pytest` (see `requirements.txt`).

---

## References

- Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction
  Problems.* Journal of Basic Engineering, 82(1), 35–45.
- Welch, G. & Bishop, G. (2006). *An Introduction to the Kalman Filter.*
  UNC Chapel Hill TR 95-041. (Accessible tutorial, freely available online.)
- ICAO (2002). *Manual of the ICAO Standard Atmosphere*, Doc 9837.
  (ISA barometric formula constants used in Phase 5.)
- InvenSense MPU-6050 Product Specification Rev 3.4 (accelerometer noise model)
- u-blox NEO-6 Data Sheet UBX-09005699-R09 (GPS noise model)
- Bosch BMP280 Data Sheet BST-BMP280-DS001-19 (barometer noise model)
