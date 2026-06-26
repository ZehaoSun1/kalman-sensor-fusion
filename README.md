# Kalman Filter for Rocket/Drone Flight Telemetry

A Python-based sensor fusion and state estimation system that reconstructs
a flying vehicle's true position, velocity, and acceleration from realistic,
noisy sensor data — the same problem every real flight computer solves.

See [PROJECT_SPEC.md](PROJECT_SPEC.md) for the full project specification.

## Setup

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

## Running

```bash
# Phase 0: Ground truth trajectory
python -m src.trajectory

# Tests
pytest tests/ -v
```

*(Full technical write-up added in Phase 6.)*
