# streamlit_pso2.py
# PSO explorer: convergence over several seeds, adaptive-parameter variant,
# 3D benchmark surface, optional 2-objective Pareto view, CSV export.
#
# Run:  uv run streamlit run streamlit_pso2.py
#
# Defaults follow the PSO literature (see README.md):
#   w = 0.7298, c1 = c2 = 1.49618  (Clerc-Kennedy constriction written as inertia form)
#   swarm 30, ring (lbest) or global (gbest) topology, velocity clamp 0.2 x range.

import time
from typing import Callable, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objs as go
import streamlit as st

# ------------------------------------------------------------------
# Benchmark functions (minimisation), vectorised over the last axis:
# x has shape (..., dim) and the result has shape (...).
# ------------------------------------------------------------------


def sphere(x: np.ndarray) -> np.ndarray:
    return np.sum(x * x, axis=-1)


def rastrigin(x: np.ndarray) -> np.ndarray:
    a = 10.0
    return a * x.shape[-1] + np.sum(x * x - a * np.cos(2 * np.pi * x), axis=-1)


def sinusoidal(x: np.ndarray) -> np.ndarray:
    # Not a standard benchmark: global minimum 0 at every x_i = k*pi (many minima).
    return np.sum(np.sin(x) ** 2, axis=-1)


def rosenbrock(x: np.ndarray) -> np.ndarray:
    return np.sum(
        100.0 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1.0 - x[..., :-1]) ** 2, axis=-1
    )


def griewank(x: np.ndarray) -> np.ndarray:
    i = np.arange(1, x.shape[-1] + 1)
    return 1.0 + np.sum(x * x, axis=-1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=-1)


# ------------------------------------------------------------------
# Applied example: charging an electric vehicle at least cost.
# Each coordinate x_i in [0, 1] is the charging power in time slot i, as a
# fraction of the charger's maximum. The number of dimensions sets the number
# of slots in 24 h (24 dimensions = hourly slots).
# ------------------------------------------------------------------

PRICE_24 = np.array([0.10] * 6 + [0.18] * 3 + [0.22] * 8 + [0.35] * 4 + [0.18] * 3)  # per kWh, illustrative
P_MAX = 11.0      # kW, charger power
E_REQ = 40.0      # kWh needed by the end of the day
PENALTY = 1.0     # per missing kWh; above the highest price, so under-charging never pays


def _slot_prices(n: int) -> Tuple[np.ndarray, float]:
    slot_h = 24.0 / n
    t = (np.arange(n) + 0.5) * slot_h
    return np.interp(t, np.arange(24) + 0.5, PRICE_24), slot_h


def ev_charging(x: np.ndarray) -> np.ndarray:
    price, slot_h = _slot_prices(x.shape[-1])
    energy = P_MAX * slot_h * x                          # kWh per slot
    cost = np.sum(energy * price, axis=-1)
    shortfall = np.maximum(0.0, E_REQ - np.sum(energy, axis=-1))
    return cost + PENALTY * shortfall


def ev_charging_optimum(n: int) -> float:
    """Exact minimum: fill the cheapest slots first."""
    price, slot_h = _slot_prices(n)
    need, cost = E_REQ, 0.0
    for p in np.sort(price):
        e = min(need, P_MAX * slot_h)
        cost, need = cost + e * p, need - e
        if need <= 0:
            break
    return cost + PENALTY * max(need, 0.0)


BENCHMARKS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "Sphere": sphere,
    "Rastrigin": rastrigin,
    "Rosenbrock": rosenbrock,
    "Griewank": griewank,
    "Sinusoidal": sinusoidal,
    "EV charging cost": ev_charging,
}

# Standard search domains used in the benchmark literature.
STANDARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Sphere": (-5.12, 5.12),
    "Rastrigin": (-5.12, 5.12),
    "Rosenbrock": (-5.0, 10.0),
    "Griewank": (-600.0, 600.0),
    "Sinusoidal": (-10.0, 10.0),
    "EV charging cost": (0.0, 1.0),
}

# Where the minimum lies (for the info line).
OPTIMUM_TEXT: Dict[str, str] = {
    "Sphere": "f* = 0 at x = (0, …, 0)",
    "Rastrigin": "f* = 0 at x = (0, …, 0); many regular local minima",
    "Rosenbrock": "f* = 0 at x = (1, …, 1); narrow curved valley",
    "Griewank": "f* = 0 at x = (0, …, 0); ripples visible only at small scale",
    "Sinusoidal": "f* = 0 wherever every x_i = kπ; many global minima",
    "EV charging cost": "f* = cost of filling the cheapest slots first (use 24 dimensions for hourly slots)",
}

# Known minimum value, as a function of the number of dimensions.
F_STAR: Dict[str, Callable[[int], float]] = {name: (lambda n: 0.0) for name in BENCHMARKS}
F_STAR["EV charging cost"] = ev_charging_optimum

# ------------------------------------------------------------------
# Pareto utilities (2 objectives, both minimised)
# ------------------------------------------------------------------


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Indices of non-dominated points, sorted by the first objective."""
    n = points.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        others = points[np.arange(n) != i]
        dominated = np.any(
            np.all(others <= points[i], axis=1) & np.any(others < points[i], axis=1)
        )
        keep[i] = not dominated
    idx = np.nonzero(keep)[0]
    return idx[np.argsort(points[idx, 0])]


# ------------------------------------------------------------------
# PSO core
# ------------------------------------------------------------------


def pso_optimize(
    f: Callable[[np.ndarray], np.ndarray],
    dim: int,
    low: float,
    high: float,
    ns: int,
    iters: int,
    w: float,
    c1: float,
    c2: float,
    vmax_frac: float,
    topology: str,
    neigh_size: int,
    r_mode: str = "random_each_step",
    r_fixed: Tuple[float, float] = (0.5, 0.5),
    adaptive: bool = False,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    span = high - low
    X = rng.uniform(low, high, size=(ns, dim))
    V = rng.uniform(-vmax_frac * span, vmax_frac * span, size=(ns, dim)) * 0.1
    fit = f(X)
    P, Pfit = X.copy(), fit.copy()
    g = int(np.argmin(Pfit))
    G, Gfit = P[g].copy(), float(Pfit[g])
    history = [Gfit]
    w_tr, c1_tr, c2_tr = [], [], []

    if topology == "lbest":
        k = max(1, neigh_size // 2)  # ring radius; neighbourhood includes the particle
        neighbours = np.array([[(i + d) % ns for d in range(-k, k + 1)] for i in range(ns)])

    vmax = vmax_frac * span
    for t in range(1, iters + 1):
        if r_mode == "random_each_step":
            R1, R2 = rng.random((ns, dim)), rng.random((ns, dim))
        else:
            R1 = np.full((ns, dim), r_fixed[0])
            R2 = np.full((ns, dim), r_fixed[1])

        w_t, c1_t, c2_t = w, c1, c2
        if adaptive:
            # Linearly decreasing inertia 0.9 -> 0.4 (Shi & Eberhart 1998)
            w_t = 0.9 - 0.5 * (t - 1) / max(1, iters - 1)
            # Diversity switch: spread-out swarm -> favour personal best,
            # collapsed swarm -> favour social best.
            diversity = float(np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)))
            if diversity < 0.1 * span:
                c1_t, c2_t = 1.2, 2.0
            else:
                c1_t, c2_t = 2.0, 1.2

        if topology == "gbest":
            social = G
        else:
            local_best = neighbours[np.arange(ns), np.argmin(Pfit[neighbours], axis=1)]
            social = P[local_best]

        V = w_t * V + c1_t * R1 * (P - X) + c2_t * R2 * (social - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, low, high)

        fit = f(X)
        better = fit < Pfit
        P[better], Pfit[better] = X[better], fit[better]
        g = int(np.argmin(Pfit))
        if Pfit[g] < Gfit:
            Gfit, G = float(Pfit[g]), P[g].copy()

        history.append(Gfit)
        w_tr.append(w_t)
        c1_tr.append(c1_t)
        c2_tr.append(c2_t)

    return dict(best_x=G, best_f=Gfit, history=np.array(history), swarm=X,
                w=np.array(w_tr), c1=np.array(c1_tr), c2=np.array(c2_tr))


# ------------------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------------------

st.set_page_config(page_title="PSO explorer", layout="wide")
st.title("Particle Swarm Optimisation explorer")
st.caption(
    "Minimises a benchmark function with PSO, repeated over several random seeds, "
    "and shows how the best value found evolves. Defaults follow the PSO literature."
)

with st.sidebar.form("pso_form"):
    st.header("Problem")
    benchmark = st.selectbox("Benchmark function", list(BENCHMARKS), index=1)
    dim = int(st.number_input("Dimensions", min_value=2, max_value=30, value=2,
                              help="2 lets you compare with the 3D surface; 10–30 is a real test."))
    std_bounds = st.checkbox("Use the function's standard search domain", value=True)
    c_lo, c_hi = st.columns(2)
    custom_lo = c_lo.number_input("Lower bound", value=-5.0, format="%.3f")
    custom_hi = c_hi.number_input("Upper bound", value=5.0, format="%.3f")

    st.header("Swarm")
    ns = int(st.number_input("Swarm size", min_value=5, max_value=200, value=30,
                             help="20–50 is the usual range."))
    iters = int(st.number_input("Iterations", min_value=10, max_value=5000, value=200, step=50))
    topology = st.selectbox("Topology", ["gbest", "lbest"],
                            help="gbest: every particle follows the swarm best (fast). "
                                 "lbest: ring of neighbours (slower, more robust on multimodal functions).")
    neigh_size = int(st.number_input("Ring neighbourhood size (lbest)", min_value=3,
                                     max_value=21, value=3, step=2,
                                     help="Odd number, includes the particle itself."))

    st.header("Coefficients")
    w = float(st.number_input("Inertia w", min_value=0.0, max_value=1.2, value=0.7298,
                              step=0.01, format="%.4f"))
    c1 = float(st.number_input("Cognitive c1", min_value=0.0, max_value=4.0, value=1.49618,
                               step=0.05, format="%.5f"))
    c2 = float(st.number_input("Social c2", min_value=0.0, max_value=4.0, value=1.49618,
                               step=0.05, format="%.5f"))
    vmax_frac = float(st.slider("Velocity clamp (fraction of the range)", 0.05, 1.0, 0.2, 0.05))
    adaptive = st.checkbox("Adaptive parameters (overrides w, c1, c2)", value=False,
                           help="w falls linearly 0.9 → 0.4; c1/c2 switch between "
                                "2.0/1.2 and 1.2/2.0 depending on swarm diversity.")
    r_mode = st.selectbox("Random factors r1, r2", ["random_each_step", "fixed_scalars"],
                          help="fixed_scalars removes the randomness: for teaching only.")
    c_r1, c_r2 = st.columns(2)
    r1_fixed = float(c_r1.slider("r1 (fixed)", 0.0, 1.0, 0.5))
    r2_fixed = float(c_r2.slider("r2 (fixed)", 0.0, 1.0, 0.5))

    st.header("Runs")
    n_runs = int(st.number_input("Independent runs (seeds)", min_value=1, max_value=50, value=10))
    seed = int(st.number_input("First seed", min_value=0, value=42))
    tol = float(st.number_input("Success threshold on f − f*", min_value=0.0, value=1e-4,
                                format="%.1e", help="A run succeeds if its best f is within this of the known minimum f*."))

    st.header("Display")
    log_y = st.checkbox("Log scale for f", value=True)
    show_surface = st.checkbox("3D surface with final swarm", value=True)
    show_pareto = st.checkbox("Pareto view (two benchmarks as objectives)", value=False)
    names = list(BENCHMARKS)
    obj1 = st.selectbox("Pareto objective 1", names, index=0)
    obj2 = st.selectbox("Pareto objective 2", names, index=1)

    run = st.form_submit_button("Run PSO", type="primary", use_container_width=True)

lo, hi = STANDARD_BOUNDS[benchmark] if std_bounds else (custom_lo, custom_hi)
if hi <= lo:
    st.error("Upper bound must be larger than lower bound.")
    st.stop()

HOW_TO = """
- **Convergence**: best value found so far against iteration. The line is the median over
  all runs, the band spans the 25th–75th percentiles. A flat band far above zero means the
  swarm is stuck in a local minimum.
- **Run statistics**: final best f per run (median, best, worst) and the share of runs
  below the success threshold. One run proves little; compare settings on these numbers.
- **3D surface**: the function over the first two coordinates (others fixed at 0), with
  the final swarm of the best run and the best point found.
- **Adaptive traces** (only when enabled): w, c1, c2 over the iterations.
"""

# Results live in session_state so that downloads and widget changes
# do not wipe the page.
if run:
    f = BENCHMARKS[benchmark]
    t0 = time.perf_counter()
    runs = [
        pso_optimize(f, dim, lo, hi, ns, iters, w, c1, c2, vmax_frac, topology, neigh_size,
                     r_mode, (r1_fixed, r2_fixed), adaptive, seed + k)
        for k in range(n_runs)
    ]
    st.session_state["res"] = dict(
        runs=runs, elapsed=time.perf_counter() - t0, benchmark=benchmark, dim=dim,
        lo=lo, hi=hi, tol=tol, seed=seed, topology=topology, adaptive=adaptive,
    )

res = st.session_state.get("res")
if res is None:
    st.info("Set the parameters in the sidebar and press **Run PSO**.")
    with st.expander("How to read the results", expanded=True):
        st.markdown(HOW_TO)
    st.stop()

if (res["benchmark"], res["dim"], res["lo"], res["hi"]) != (benchmark, dim, lo, hi):
    st.warning("Sidebar settings changed since the last run: press **Run PSO** to update.")

runs = res["runs"]
f = BENCHMARKS[res["benchmark"]]
H = np.vstack([r["history"] for r in runs])               # (runs, iters+1)
finals = H[:, -1]
f_star = F_STAR[res["benchmark"]](res["dim"])
gaps = finals - f_star
best_k = int(np.argmin(finals))
best = runs[best_k]
floor = 1e-16

st.markdown(
    f"**{res['benchmark']}**, {res['dim']} dimensions, domain [{res['lo']:g}, {res['hi']:g}] — "
    f"{OPTIMUM_TEXT[res['benchmark']]}.  \n"
    f"{len(runs)} runs, {res['topology']}, "
    f"{'adaptive' if res['adaptive'] else 'fixed'} coefficients, {res['elapsed']:.2f} s."
)

# --- Statistics -----------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Median final f", f"{np.median(finals):.3g}")
m2.metric("Best final f", f"{finals.min():.3g}")
m3.metric("Worst final f", f"{finals.max():.3g}")
m4.metric(f"Success rate (f − f* < {res['tol']:.0e})", f"{np.mean(gaps < res['tol']):.0%}")

# --- Convergence ----------------------------------------------------
st.subheader("Convergence over runs")
it = np.arange(H.shape[1])
q25, q50, q75 = np.percentile(H, [25, 50, 75], axis=0)
fig = go.Figure()
fig.add_trace(go.Scatter(x=np.r_[it, it[::-1]],
                         y=np.r_[np.maximum(q75, floor), np.maximum(q25, floor)[::-1]],
                         fill="toself", fillcolor="rgba(37,125,224,0.2)",
                         line=dict(width=0), hoverinfo="skip", name="25–75th percentile"))
fig.add_trace(go.Scatter(x=it, y=np.maximum(q50, floor), mode="lines",
                         line=dict(color="#257de0", width=2), name="median"))
fig.update_layout(xaxis_title="Iteration", yaxis_title="Best f so far",
                  yaxis_type="log" if log_y else "linear", height=420,
                  legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)
if log_y:
    st.caption(f"Values below {floor:g} are drawn at {floor:g}.")

# --- Per-run table --------------------------------------------------
with st.expander("Per-run results"):
    df_runs = pd.DataFrame({
        "seed": [res["seed"] + k for k in range(len(runs))],
        "final_best_f": finals,
        "gap_to_optimum": gaps,
        "success": gaps < res["tol"],
        "x_best": [np.round(r["best_x"], 6).tolist() for r in runs],
    })
    st.dataframe(df_runs, use_container_width=True, hide_index=True)

# --- Adaptive traces ------------------------------------------------
if res["adaptive"]:
    st.subheader("Adaptive parameters (best run)")
    fig_tr, ax = plt.subplots(figsize=(7, 2.8))
    for key in ("w", "c1", "c2"):
        ax.plot(np.arange(1, len(best[key]) + 1), best[key], label=key, lw=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Value")
    ax.legend(frameon=False, ncol=3)
    st.pyplot(fig_tr)

# --- Surface --------------------------------------------------------
if show_surface:
    st.subheader("Function surface (x1, x2; other coordinates at 0) and final swarm")
    n_grid = 80
    g = np.linspace(res["lo"], res["hi"], n_grid)
    Xg, Yg = np.meshgrid(g, g)
    pts = np.zeros((n_grid, n_grid, res["dim"]))
    pts[..., 0], pts[..., 1] = Xg, Yg
    Z = f(pts)
    sw = best["swarm"].copy()
    sw_slice = np.zeros_like(sw)
    sw_slice[:, :2] = sw[:, :2]
    surf = go.Figure([
        go.Surface(z=Z, x=Xg, y=Yg, colorscale="Viridis", opacity=0.85, showscale=False),
        go.Scatter3d(x=sw[:, 0], y=sw[:, 1], z=f(sw_slice), mode="markers",
                     marker=dict(size=3, color="white", line=dict(width=1, color="black")),
                     name="final swarm"),
        go.Scatter3d(x=[best["best_x"][0]], y=[best["best_x"][1]],
                     z=[float(f(np.r_[best["best_x"][:2], np.zeros(res["dim"] - 2)]))],
                     mode="markers", marker=dict(size=6, color="#f47230"), name="best x"),
    ])
    surf.update_layout(scene=dict(xaxis_title="x1", yaxis_title="x2", zaxis_title="f"),
                       height=550, legend=dict(orientation="h"))
    st.plotly_chart(surf, use_container_width=True)
    if res["dim"] > 2:
        st.caption("With more than 2 dimensions the points are shown on the 2D slice, "
                   "so their height is not their true f.")

# --- Cross-benchmark table -----------------------------------------
df_fit = pd.DataFrame(
    {"Function": list(BENCHMARKS),
     "f at best x": [float(fn(best["best_x"])) for fn in BENCHMARKS.values()]}
)
with st.expander("Best x evaluated on every benchmark"):
    st.dataframe(df_fit, use_container_width=True, hide_index=True)

# --- Pareto ---------------------------------------------------------
df_swarm = df_pf = None
if show_pareto:
    st.subheader(f"Final swarm in objective space: {obj1} vs {obj2}")
    if obj1 == obj2:
        st.info("Pick two different objectives.")
    else:
        F = np.column_stack([BENCHMARKS[obj1](best["swarm"]), BENCHMARKS[obj2](best["swarm"])])
        idx = pareto_front(F)
        df_swarm = pd.DataFrame({obj1: F[:, 0], obj2: F[:, 1]})
        df_pf = df_swarm.iloc[idx]
        fig_p = go.Figure([
            go.Scatter(x=F[:, 0], y=F[:, 1], mode="markers", name="swarm",
                       marker=dict(color="#257de0", opacity=0.6)),
            go.Scatter(x=df_pf[obj1], y=df_pf[obj2], mode="lines+markers",
                       name="non-dominated", line=dict(color="#f47230", width=2)),
        ])
        fig_p.update_layout(xaxis_title=obj1, yaxis_title=obj2, height=420)
        st.plotly_chart(fig_p, use_container_width=True)
        st.caption("The swarm optimised one function only; this view shows the trade-off "
                   "between two functions among its final positions, not a multi-objective PSO.")

# --- Downloads ------------------------------------------------------
st.subheader("Download results (CSV)")
hist_df = pd.DataFrame(H.T, columns=[f"seed_{res['seed'] + k}" for k in range(len(runs))])
hist_df.insert(0, "iteration", it)
cols = st.columns(4)
cols[0].download_button("Convergence, all runs", hist_df.to_csv(index=False), "history.csv", "text/csv")
cols[1].download_button("Per-run results", df_runs.to_csv(index=False), "runs.csv", "text/csv")
cols[2].download_button("Best x on all benchmarks", df_fit.to_csv(index=False), "fitness.csv", "text/csv")
if df_pf is not None:
    cols[3].download_button("Pareto front", df_pf.to_csv(index=False), "pareto_front.csv", "text/csv")

with st.expander("How to read the results"):
    st.markdown(HOW_TO)
