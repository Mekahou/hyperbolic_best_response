# Setup instructions

Public PyTorch repo, float64 throughout. Follow these steps to create the
environment and install dependencies.

## 1. Create the virtual environment

From the repo root:

```bash
python -m venv .venv
```

## 2. Activate it

```bash
source .venv/bin/activate
```

To leave the environment later:

```bash
deactivate
```

## 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

## 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 5. Record dependencies after adding a package

```bash
pip freeze > requirements.txt
```

## Repo structure

```
hyperbolic_BR/
  src/
    hyperbolic_br/        <- the importable package (float64 core code)
      __init__.py
  experiments/            <- scripts that run/produce paper figures & tables
  tests/
  notebooks/
  requirements.txt
  pyproject.toml          <- so `pip install -e .` finds src/
  SETUP.md
  README.md
```

## src layout (finalized for now)

```
src/hyperbolic_br/
  config.py               <- parameters plus float64 / device / seed setup
  network.py              <- policy/value network(s), dtype-locked to float64
  training.py             <- shared best-response / solve loop
  classical.py            <- classical closed-form families / benchmarks
  hyperbolic_deterministic.py   <- experiment 1
  hyperbolic_stochastic.py      <- experiment 2
  fish_war.py                   <- experiment 3
```

## config.py contents (finalized for now)

1. Global numerical setup
   - Set torch default dtype to float64.
   - Device selection (cpu / cuda).
   - set_seed(seed) helper for reproducibility.

2. Model parameters (the economics)
   - Hyperbolic discounting parameters (beta, delta).
   - Utility / production parameters.
   - State space bounds.

3. Training hyperparameters
   - Learning rate, number of iterations, batch size.
   - Network width and depth.

Form decisions:
- Use one small dataclass per concern (ModelParams, TrainParams).
- Start with only experiment 1 (deterministic) params. Add stochastic and
  fish-war params when we reach those experiments.


