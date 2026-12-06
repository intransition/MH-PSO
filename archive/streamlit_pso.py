# streamlit_pso.py
# Streamlit GUI for a Particle Swarm Optimizer (PSO) with optional Pareto plot toggle
# Now includes two extra benchmarks: Rosenbrock and Griewank
# Adds Plotly visualizations alongside Matplotlib (toggle in sidebar)

import math
from typing import Callable, Dict, Tuple, List

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import plotly.express as px
import plotly.graph_objs as go

# ------------------------------
# Benchmark functions (minimization)
# ------------------------------

def sphere(x: np.ndarray) -> float:
    return float(np.sum(x * x))


def rastrigin(x: np.ndarray) -> float:
    A = 10.0
    n = x.size
    return float(A * n + np.sum(x * x - A * np.cos(2 * np.pi * x)))


def sinusoidal(x: np.ndarray) -> float:
    return float(np.sum(np.sin(x) ** 2))


def rosenbrock(x: np.ndarray) -> float:
    # f(x) = sum_{i=1}^{n-1} [100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2]
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def griewank(x: np.ndarray) -> float:
    # f(x) = 1 + (1/4000) * sum(x_i^2) - prod(cos(x_i / sqrt(i)))
    i = np.arange(1, x.size + 1)
    return float(1.0 + (np.sum(x * x) / 4000.0) - np.prod(np.cos(x / np.sqrt(i))))

BENCHMARKS: Dict[str, Callable[[np.ndarray], float]] = {
    "Sphere": sphere,
    "Rastrigin": rastrigin,
    "Sinusoidal": sinusoidal,
    "Rosenbrock": rosenbrock,
    "Griewank": griewank,
}

DEFAULT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Sphere": (-5.0, 5.0),
    "Rastrigin": (-5.12, 5.12),
    "Sinusoidal": (-10.0, 10.0),
    "Rosenbrock": (-5.0, 10.0),
    "Griewank": (-5.0, 5.0),  # classic is [-600,600], but [-5,5] is friendlier for demos
}

# ------------------------------
# Pareto utilities (2-objective)
# ------------------------------

def dominates(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])


def pareto_front(points: np.ndarray) -> np.ndarray:
    N = points.shape[0]
    keep = np.ones(N, dtype=bool)
    for i in range(N):
        if not keep[i]:
            continue
        for j in range(N):
            if i == j:
                continue
            if dominates((points[j, 0], points[j, 1]), (points[i, 0], points[i, 1])):
                keep[i] = False
                break
    return np.nonzero(keep)[0]

# ------------------------------
# PSO core (vanilla)
# ------------------------------

def pso_optimize(
    f: Callable[[np.ndarray], float],
    dim: int,
    low: float,
    high: float,
    ns: int,
    iters: int,
    c1: float,
    c2: float,
    r_mode: str,
    r_fixed: Tuple[float, float],
    topology: str,
    neigh_size: int,
    inertia_w: float = 0.7,
    seed: int = 42,
) -> Tuple[np.ndarray, float, List[float], np.ndarray]:
    rng = np.random.default_rng(seed)
    lows = np.full(dim, low)
    highs = np.full(dim, high)
    X = rng.uniform(lows, highs, size=(ns, dim))
    V = np.zeros_like(X)
    fitness = np.array([f(x) for x in X])
    P = X.copy()
    Pfit = fitness.copy()
    g_idx = int(np.argmin(Pfit))
    G = P[g_idx].copy()
    Gfit = float(Pfit[g_idx])
    best_history: List[float] = [Gfit]
    if topology == "lbest":
        half = max(1, neigh_size // 2)
        neighbors = [np.array([(i + d) % ns for d in range(-half, half + 1)]) for i in range(ns)]

    for _ in range(1, iters + 1):
        if r_mode == "random_each_step":
            R1 = rng.random((ns, dim))
            R2 = rng.random((ns, dim))
        else:
            r1_fixed, r2_fixed = r_fixed
            R1 = np.full((ns, dim), r1_fixed)
            R2 = np.full((ns, dim), r2_fixed)

        if topology == "gbest":
            V = 0.0 * V + ( # explicit form for readability
                inertia_w * V + c1 * R1 * (P - X) + c2 * R2 * (G - X)
            )
        else:
            L = np.zeros_like(X)
            for i in range(ns):
                neigh = neighbors[i]
                local_idx = neigh[np.argmin(Pfit[neigh])]
                L[i] = P[local_idx]
            V = 0.0 * V + (
                inertia_w * V + c1 * R1 * (P - X) + c2 * R2 * (L - X)
            )

        vmax = 0.2 * (highs - lows)
        V = np.clip(V, -vmax, vmax)
        X = np.minimum(np.maximum(X + V, lows), highs)
        fitness = np.array([f(x) for x in X])
        improved = fitness < Pfit
        P[improved] = X[improved]
        Pfit[improved] = fitness[improved]
        gi = int(np.argmin(Pfit))
        if Pfit[gi] < Gfit:
            Gfit = float(Pfit[gi])
            G = P[gi].copy()
        best_history.append(Gfit)
    return G, Gfit, best_history, X

# ------------------------------
# Streamlit UI

st.set_page_config(page_title="PSO Optimizer — GUI", layout="wide")
st.title("PSO Optimizer — Convergence and Optional Pareto Analysis")

st.sidebar.header("PSO Parameters")
dim = int(st.sidebar.number_input("Dimensionality", min_value=1, value=2))
benchmark = st.sidebar.selectbox("Benchmark function", list(BENCHMARKS.keys()), index=0)
lo, hi = DEFAULT_BOUNDS[benchmark]
ns = int(st.sidebar.number_input("Swarm size", min_value=2, value=30))
neigh_size = int(st.sidebar.number_input("Neighborhood size (for lbest)", min_value=1, value=3))
iters = int(st.sidebar.number_input("Iterations", min_value=1, value=10000))
c1 = float(st.sidebar.number_input("Acceleration c1", value=1.5, step=0.1))
c2 = float(st.sidebar.number_input("Acceleration c2", value=1.5, step=0.1))
r_mode = st.sidebar.selectbox("Random vectors r1, r2", ["random_each_step", "fixed_scalars"])
if r_mode == "fixed_scalars":
    r1_fixed = float(st.sidebar.slider("r1 fixed scalar", 0.0, 1.0, 0.5))
    r2_fixed = float(st.sidebar.slider("r2 fixed scalar", 0.0, 1.0, 0.5))
else:
    r1_fixed = 0.0
    r2_fixed = 0.0
inertia_w = float(st.sidebar.number_input("Inertia w", value=0.7, step=0.05))
topology = st.sidebar.selectbox("Topology", ["gbest", "lbest"], index=0)
seed = int(st.sidebar.number_input("Random seed", value=42))

# Toggles
show_pareto = st.sidebar.checkbox("Show Pareto Plot (optional)", value=False)
show_plotly = st.sidebar.checkbox("Show Plotly versions of plots", value=True)
show_surface = st.sidebar.checkbox("Show 3D surface preview of selected benchmark", value=True)
run = st.sidebar.button("Run PSO 🚀")

# Matplotlib convergence plot
st.subheader("Best objective over iterations (convergence)")
fig_hist, ax_hist = plt.subplots()
ax_hist.set_xlabel("Iteration")
ax_hist.set_ylabel("Best f")

best_pos = None
best_fit = None
history: List[float] = []
final_swarm = None

if run:
    f = BENCHMARKS[benchmark]
    best_pos, best_fit, history, final_swarm = pso_optimize(
        f=f, dim=dim, low=lo, high=hi, ns=ns, iters=iters, c1=c1, c2=c2,
        r_mode=r_mode, r_fixed=(r1_fixed, r2_fixed), topology=topology,
        neigh_size=neigh_size, inertia_w=inertia_w, seed=seed)

    # ---- Matplotlib plots ----
    ax_hist.plot(np.arange(len(history)), history)
    st.pyplot(fig_hist)

    # ---- Plotly versions ----
    if show_plotly:
        st.subheader("Plotly — Convergence")
        df_hist = pd.DataFrame({"iteration": np.arange(len(history)), "best_f": history})
        fig_pl_hist = px.line(df_hist, x="iteration", y="best_f", title="Convergence (Best f)")
        st.plotly_chart(fig_pl_hist, use_container_width=True)

    # ---- Optional 3D surface for the selected benchmark ----
    if show_surface:
        st.subheader("Plotly — 3D Surface of Selected Benchmark")
        # Build a 2D slice for visualization: use first two dims; others fixed at 0
        grid_n = 60
        x_lin = np.linspace(lo, hi, grid_n)
        y_lin = np.linspace(lo, hi, grid_n)
        Xg, Yg = np.meshgrid(x_lin, y_lin)
        Z = np.zeros_like(Xg)
        for i in range(grid_n):
            for j in range(grid_n):
                vec = np.zeros(dim)
                vec[0] = Xg[i, j]
                if dim >= 2:
                    vec[1] = Yg[i, j]
                # remaining dims left at 0 for the slice
                Z[i, j] = f(vec)
        surf = go.Figure(data=[go.Surface(z=Z, x=Xg, y=Yg)])
        surf.update_layout(scene=dict(xaxis_title="x1", yaxis_title="x2", zaxis_title=benchmark), height=500)
        st.plotly_chart(surf, use_container_width=True)

    # Fitness table across all benchmarks for x*
    table_rows = [{"Function": name, "Fitness at x*": fn(best_pos)} for name, fn in BENCHMARKS.items()]
    df = pd.DataFrame(table_rows).set_index("Function")
    st.subheader("Fitness of x* across benchmark functions")
    st.dataframe(df)

    # Optional Pareto plot
    if show_pareto and final_swarm is not None:
        st.subheader("Pareto Plot (choose 2 objectives)")
        f_names = list(BENCHMARKS.keys())
        f1_name = st.selectbox("Objective 1", f_names, index=0)
        f2_name = st.selectbox("Objective 2", f_names, index=1)

        # Matplotlib
        fig_pareto, ax_pareto = plt.subplots()
        ax_pareto.set_xlabel(f1_name)
        ax_pareto.set_ylabel(f2_name)
        F1 = np.array([BENCHMARKS[f1_name](x) for x in final_swarm])
        F2 = np.array([BENCHMARKS[f2_name](x) for x in final_swarm])
        pts = np.stack([F1, F2], axis=1)
        ax_pareto.scatter(pts[:, 0], pts[:, 1], alpha=0.6, label="Swarm")
        idx = pareto_front(pts)
        pf = pts[idx]
        ax_pareto.plot(pf[:, 0], pf[:, 1], lw=2, label="Pareto front")
        ax_pareto.legend()
        st.pyplot(fig_pareto)

        # Plotly
        if show_plotly:
            st.subheader("Plotly — Pareto")
            df_pts = pd.DataFrame({f1_name: F1, f2_name: F2})
            fig_scatter = px.scatter(df_pts, x=f1_name, y=f2_name, opacity=0.7, title="Swarm Objectives")
            # Pareto line overlay
            pf_df = pd.DataFrame({f1_name: pf[:, 0], f2_name: pf[:, 1]})
            fig_pf = go.Figure(fig_scatter)
            fig_pf.add_trace(go.Scatter(x=pf_df[f1_name], y=pf_df[f2_name], mode="lines+markers", name="Pareto front"))
            st.plotly_chart(fig_pf, use_container_width=True)

    st.markdown("### Best solution (x*)")
    st.write({"f*": best_fit, "x*": np.array(best_pos).round(6).tolist(), "topology": topology})
