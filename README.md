# FlowSINDy

**Neural ODE for Sparse Equation Discovery**

---

## Reproducing the Benchmark Experiments

Run all commands from the root of the `FlowSINDy/` directory.

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

*(`PhIMaL/DeePyMoD` may have version compatibility issues, so an updated version is vendored under `baselines/_vendor/deepymod`.)*

### 2. Replicate the Full 63-ODE MDBench

```bash
python experiments/benchmark.py --recompute --regenerate-trajectories --workers 16
```

*(Adjust `--workers` to match your CPU core count; CUDA is used automatically when available for `FlowSINDy` and `Neural SINDy (Nov 2026)`, otherwise defaults to CPUs.)*

#### Expected Runtime Breakdown for the Full 63-ODE MDBench

| Stage / Model | 16-Worker CPU + CUDA GPU | 16-Worker CPU Only |
| :--- | :--- | :--- |
| **FlowSINDy** | **~30–45 sec** | **~2–4 min** |
| **SINDy (Finite Differences)** | **~10–20 sec** | **~10–20 sec** |
| **Neural SINDy (Nov 2026)** | **~30–60 sec** | **~4–8 min** |
| **RK4-SINDy** | **~4–7 min** | **~4–7 min** |
| **DeepMoD** | **~12–18 min** | **~12–18 min** |
| **Full Benchmark Total** | **~18–25 min** | **~25–35 min** |

To recompute only `FlowSINDy` and fast baselines without waiting for `DeepMoD` (**~5–8 minutes** total with `RK4-SINDy`, or **~1 minute** for `FlowSINDy` + `SINDy (Finite Differences)`):

```bash
python experiments/benchmark.py --recompute --models "FlowSINDy" "RK4-SINDy" "SINDy (Finite Differences)" --workers 16
```

### 3. Replicate the $N = 120$ `FlowSINDy` Ablation Study

Runs the FlowSINDy ablation across 5 noise levels (`Clean, 40 dB, 30 dB, 20 dB, 5 dB`):

```bash
python experiments/ablations.py --recompute --workers 16
```

- **Expected Runtime:** **~3–5 minutes** on a 16-worker CPU + CUDA GPU (**~10–15 minutes** on CPU-only).

---

## Running FlowSINDy on Your Own Data

You can fit `FlowSINDy` directly on any custom NumPy array or CSV of irregular noisy timestamps `t` (shape `(N,)`) and state measurements `x` (shape `(N, d)`) using the `FlowSINDy` estimator class. A single trajectory fit typically takes **< 0.5 seconds**.

### 1. Minimal Python Example

```python
import numpy as np
from scipy.integrate import solve_ivp
from flowsindy import FlowSINDy

# 1. Example: noisy, irregularly sampled damped oscillator (dx/dt = v, dv/dt = -x - 0.25*v)
rng = np.random.default_rng(42)
t_obs = np.r_[0.0, np.sort(rng.uniform(0.0, 8.0, size=98)), 8.0]
sol = solve_ivp(
    lambda _t, y: [y[1], -y[0] - 0.25 * y[1]],
    (0.0, 8.0),
    y0=[1.2, 0.0],
    t_eval=t_obs,
    method="LSODA",
)
x_clean = sol.y.T
x_obs = x_clean * (1.0 + 0.01 * rng.standard_normal(x_clean.shape))  # 1% sensor noise (40 dB)

# 2. Fit FlowSINDy (automatically holds out 20% interior points for rollout model selection)
model = FlowSINDy(variable_names=("x", "v"))
model.fit(t_obs, x_obs)

# 3. Inspect discovered symbolic ODEs
model.print_equations(precision=4)
# Output:
#   d(x)/dt = 1.0029*v
#   d(v)/dt = -0.9975*x - 0.2516*v

# 4. Predict derivatives or simulate forward from a new initial condition
t_future = np.linspace(0.0, 12.0, 200)
x_pred = model.simulate(x0=[1.2, 0.0], t_eval=t_future)
```

### 2. Custom Candidate Terms & Explicit Validation Splits

By default, `FlowSINDy` searches over degree-2 polynomials (`1`, linear, quadratic cross-terms) plus `sin(...)` and `cos(...)` of each coordinate. You can append arbitrary SymPy expressions via `extra_terms` or supply your own held-out validation points `(t_val, x_val)`:

```python
import numpy as np
from flowsindy import FlowSINDy

# Load irregular timestamps and state columns from a CSV file
data = np.genfromtxt("my_trajectory.csv", delimiter=",", names=True)
t = data["time"]
x = np.column_stack([data["substrate"], data["enzyme"]])

model = FlowSINDy(
    variable_names=("S", "E"),
    extra_terms=("S / (1 + S)", "exp(-S)"),  # Optional rational / exponential basis terms
    hidden_width=32,                         # Width of the library-free sine velocity field
    thresholds=(0.01, 0.035, 0.08, 0.16, 0.30),
)
model.fit(t, x)  # Or pass explicit validation data: model.fit(t_fit, x_fit, t_val=t_val, x_val=x_val)
model.print_equations()
```
