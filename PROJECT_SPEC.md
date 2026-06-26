# Sensor Fusion & State Estimation: A Kalman Filter for Rocket/Drone Flight Telemetry

## Project Goal
Build a Python-based state estimation system that reconstructs a flying
vehicle's true position, velocity, and orientation from realistic, noisy,
imperfect sensor data — the same problem every real flight computer solves.
This is a college application portfolio project, so code quality,
documentation, and a clear technical write-up matter as much as the working
system.

## Context and motivation (for the README and personal narrative)
A simulation shows a vehicle's TRUE state at every instant. A real flight
computer never sees the true state — it only sees noisy, delayed, biased
sensor readings (accelerometer, gyroscope, GPS, barometer) and must estimate
the true state from them. This project builds that estimation layer: a
sensor noise model that corrupts a clean "ground truth" trajectory the way
real sensors would, and a Kalman filter that reconstructs the best possible
estimate of the truth from the corrupted data. The throughline: even a
perfect physics model is useless if you can't trust what your sensors are
telling you.

## Important working style requirements
- Build this INCREMENTALLY, in the phases listed below. Do not jump ahead to
  later phases until earlier ones are working and validated.
- After implementing each phase, STOP and explain in plain language: what
  concept was just implemented, why it matters, and what to check in the
  output to confirm it's correct.
- Write tests or sanity checks for each phase before moving on.
- Use clear variable names and comment the MATH, not just the code logic
  (e.g., note which equation/matrix a block of code implements).
- Set up a clean project structure (src/, tests/, results/, README.md) early,
  with a virtual environment and a requirements.txt.
- Do NOT add "Co-authored-by" trailers to any git commit messages.
- At the end of each validated phase, commit with a clear, descriptive
  message.
- If something is ambiguous, ask me rather than assuming and proceeding.

## Phase 0: Ground truth trajectory generator
- Implement a simple but realistic "true" trajectory generator: a 1D or 2D
  vehicle (e.g., a rocket ascending, or a drone moving along a flight path)
  with known, exact position/velocity/acceleration at every timestep —
  either a closed-form kinematic profile or reuse/adapt simplified physics
  similar to a 3DOF rocket ascent (constant thrust phase, coast, descent).
- This ground truth is the "answer key" used to grade the filter later.
- Output: plot of true position and velocity vs. time.
- Explain: why we need a known ground truth before building any filter
  (you can't validate an estimator without knowing the right answer).

## Phase 1: Sensor noise models
- Implement realistic noisy sensor models that corrupt the ground truth:
  - Accelerometer: true acceleration + Gaussian noise + slowly-drifting bias
  - Gyroscope (if doing orientation): true angular rate + Gaussian noise +
    bias drift
  - GPS/position sensor: true position + larger Gaussian noise + occasional
    realistic dropout/lag (GPS updates slower than IMU, e.g. 1-10 Hz vs
    100-1000 Hz)
  - Barometer (optional, for altitude): true altitude + noise + slow drift
- Each sensor should have a documented, realistic noise specification
  (standard deviation, bias drift rate) loosely based on real consumer-grade
  IMU/GPS datasheet values — cite where these numbers come from.
- Output: plot comparing true signal vs. noisy sensor reading for each
  sensor, side by side.
- Explain: the difference between noise (random, zero-mean) and bias (slowly
  varying, systematic) and why both matter.

## Phase 2: Naive state reconstruction (the "wrong way," for contrast)
- Implement the naive approach: just use raw/lightly-filtered sensor data
  directly, or integrate noisy accelerometer data directly to get velocity
  and position (dead-reckoning).
- Show how error accumulates over time with this naive approach — this is
  the "simulation looked perfect but reality drifts away" demonstration.
- Output: plot showing the naive estimate diverging from ground truth over
  time, with the growing error quantified.
- Explain: why naive integration of noisy data fails (integration of noise
  is itself a random walk that grows over time — this is the core
  motivation for needing a smarter filter).

## Phase 3: Kalman filter implementation
- Implement a linear Kalman filter (not Extended/Unscented yet) for a
  simplified state (e.g., position + velocity in 1D or 2D, or position +
  velocity + acceleration bias).
- Implement and clearly comment each step:
  - State vector and state transition model (prediction step)
  - Process noise covariance Q
  - Measurement model and measurement noise covariance R
  - Predict step (state and covariance propagation)
  - Update step (Kalman gain, innovation, state/covariance correction)
- Validate: with the right Q/R tuning, filter estimate should track ground
  truth much more closely than the naive approach from Phase 2, and the
  filter's reported uncertainty (covariance) should roughly match its
  actual error.
- Output: plot showing ground truth vs. naive estimate vs. Kalman estimate,
  all on the same axes, to visually demonstrate the improvement.
- Explain: the predict/update cycle in plain language (predict: "where do I
  think I am based on physics," update: "here's new noisy evidence, blend
  it in proportional to how much I trust each source").

## Phase 4: Filter tuning and sensitivity analysis
- Systematically vary Q (process noise) and R (measurement noise) and show
  how mistuning affects filter performance:
  - Q too high / R too low: filter overreacts to noisy measurements (jittery)
  - Q too low / R too high: filter underreacts, lags behind real changes
    (sluggish, doesn't trust new data)
- Quantify filter accuracy (e.g., RMS error vs. ground truth) across a grid
  or sweep of Q/R values, and identify/justify the best-performing
  configuration.
- Output: plot or heatmap showing RMS error as a function of Q/R tuning.
- Explain: why there's no free lunch — tuning is a real trade-off between
  responsiveness and noise rejection, and why real engineers have to make
  this judgment call deliberately.

## Phase 5: Extended Kalman Filter (EKF) for nonlinear case (stretch goal)
- If time allows: extend to a case with nonlinear dynamics or measurement
  model (e.g., estimating orientation from accelerometer+gyroscope, which
  involves nonlinear trigonometry/quaternion math), requiring linearization
  via Jacobians at each step (the core idea of an EKF).
- This is optional — only pursue if Phases 0-4 are solid and validated.
- Explain: why nonlinear systems need linearization, and what a Jacobian is
  doing here in plain terms.

## Phase 6: Polish and documentation
- Clean up all plots (clear labels, units, legends).
- Write a README.md structured like a short technical report: problem
  statement, methods, key equations (state-space form, Kalman gain
  equations), results (naive vs. Kalman comparison, tuning sensitivity),
  limitations, and how to run the code.
- Ensure the repo is in a clean, presentable state for a GitHub portfolio
  link.

## Deliverables I want at the end
1. A working, tested Kalman filter state estimator (src/ directory, clean
   modules)
2. A clear naive-vs-Kalman comparison demonstrating WHY the filter matters
3. A tuning/sensitivity analysis showing real engineering trade-offs
4. A polished README that reads like a technical report
5. Clear explanations of each concept along the way so I can understand and
   explain my own project in interviews and essays

Start with Phase 0. Set up the project structure first, then implement and
explain the ground truth trajectory generator.
