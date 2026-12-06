# streamlit_pso.py
# PSO Optimizer — Convergence, Pareto, APSO, 3D Surfaces, Plotly + CSV export
# Summary of features & recent changes (from this chat iteration):
# - Vanilla PSO with choice of gbest/lbest topology, configurable swarm/iterations/c1/c2/r1/r2.
# - Added **APSO** variant (adaptive w, c1, c2) with parameter traces over time.
# - Benchmarks: Sphere, Rastrigin, Sinusoidal, **Rosenbrock**, **Griewank** with sensible bounds.
# - Visuals: convergence (Matplotlib + Plotly), optional 2D Pareto (any two objectives),
#   **3D surface preview** of selected benchmark (Plotly Surface using first two dims).
# - Data outputs: **CSV download buttons** for history, parameter traces, fitness table,
#   and (if computed) Pareto swarm points & Pareto front.
# - UI toggles: Plotly versions, Pareto on/off, APSO on/off, 3D surface on/off.
# - This file has been iteratively refined per your requests in this session.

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
    apso: bool = False,
) -> Tuple[np.ndarray, float, List[float], np.ndarray, List[float], List[float], List[float]]:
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
    # traces for APSO parameters (or constants if APSO disabled)
    w_trace: List[float] = []
    c1_trace: List[float] = []
    c2_trace: List[float] = []
    if topology == "lbest":
        half = max(1, neigh_size // 2)
        neighbors = [np.array([(i + d) % ns for d in range(-half, half + 1)]) for i in range(ns)]

    for t in range(1, iters + 1):
        if r_mode == "random_each_step":
            R1 = rng.random((ns, dim))
            R2 = rng.random((ns, dim))
        else:
            r1_fixed, r2_fixed = r_fixed
            R1 = np.full((ns, dim), r1_fixed)
            R2 = np.full((ns, dim), r2_fixed)

                # --- APSO adaptive parameters ---
        w_curr, c1_curr, c2_curr = inertia_w, c1, c2
        if apso:
            w_max, w_min = max(0.4, inertia_w), 0.3
            w_curr = w_max - (w_max - w_min) * (t / iters)
            mean = np.mean(X, axis=0)
            diversity = float(np.mean(np.sqrt(np.sum((X - mean) ** 2, axis=1))))
            scale = 0.1 * float(np.mean(highs - lows))
            if diversity < scale:
                c1_curr, c2_curr = 1.2, 2.0
            else:
                c1_curr, c2_curr = 2.0, 1.2

        if topology == "gbest":
            V = w_curr * V + c1_curr * R1 * (P - X) + c2_curr * R2 * (G - X)
        else:
            L = np.zeros_like(X)
            for i in range(ns):
                neigh = neighbors[i]
                local_idx = neigh[np.argmin(Pfit[neigh])]
                L[i] = P[local_idx]
            V = w_curr * V + c1_curr * R1 * (P - X) + c2_curr * R2 * (L - X)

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
        # record parameter traces
        w_trace.append(w_curr if 'w_curr' in locals() else inertia_w)
        c1_trace.append(c1_curr if 'c1_curr' in locals() else c1)
        c2_trace.append(c2_curr if 'c2_curr' in locals() else c2)
    return G, Gfit, best_history, X, w_trace, c1_trace, c2_trace

# ------------------------------
# Streamlit UI

st.set_page_config(page_title="PSO Optimizer — GUI", layout="wide")
st.title("PSO Optimizer — Convergence and Optional Pareto Analysis (with APSO)")

# --- Sidebar form to avoid duplicate buttons and reruns ---
with st.sidebar.form("pso_form"):
    st.header("PSO Parameters")
    dim = int(st.number_input("Dimensionality", min_value=1, value=2, key="dim_input"))
    benchmark = st.selectbox("Benchmark function", list(BENCHMARKS.keys()), index=0, key="bench_select")
    lo, hi = DEFAULT_BOUNDS[benchmark]
    ns = int(st.number_input("Swarm size", min_value=2, value=30, key="swarm_input"))
    neigh_size = int(st.number_input("Neighborhood size (for lbest)", min_value=1, value=3, key="neigh_input"))
    iters = int(st.number_input("Iterations", min_value=1, value=10000, key="iters_input"))
    c1 = float(st.number_input("Acceleration c1", value=1.5, step=0.1, key="c1_input"))
    c2 = float(st.number_input("Acceleration c2", value=1.5, step=0.1, key="c2_input"))
    r_mode = st.selectbox("Random vectors r1, r2", ["random_each_step", "fixed_scalars"], key="rmode_select")
    if r_mode == "fixed_scalars":
        r1_fixed = float(st.slider("r1 fixed scalar", 0.0, 1.0, 0.5, key="r1_slider"))
        r2_fixed = float(st.slider("r2 fixed scalar", 0.0, 1.0, 0.5, key="r2_slider"))
    else:
        r1_fixed = 0.0
        r2_fixed = 0.0
    inertia_w = float(st.number_input("Inertia w", value=0.7, step=0.05, key="inertia_input"))
    topology = st.selectbox("Topology", ["gbest", "lbest"], index=0, key="topology_select")
    seed = int(st.number_input("Random seed", value=42, key="seed_input"))

    # Toggles
    apso_enabled = st.checkbox("Use APSO (adaptive parameters)", value=False, key="apso_toggle")
    show_pareto = st.checkbox("Show Pareto Plot (optional)", value=False, key="pareto_toggle")
    show_plotly = st.checkbox("Show Plotly versions of plots", value=True, key="plotly_toggle")
    show_surface = st.checkbox("Show 3D surface preview of selected benchmark", value=True, key="surface_toggle")

    run = st.form_submit_button("Run PSO 🚀", type="primary", use_container_width=True, help="Execute optimization with current settings")
show_plotly = st.sidebar.checkbox("Show Plotly versions of plots", value=True)
show_surface = st.sidebar.checkbox("Show 3D surface preview of selected benchmark", value=True)
run = st.sidebar.button("Run PSO 🚀")

# Adopt values from session_state (prevents duplicate widgets & keeps state consistent)
apso_enabled = st.session_state.get("apso_toggle", False)
show_pareto = st.session_state.get("pareto_toggle", False)
show_plotly = st.session_state.get("plotly_toggle", True)
show_surface = st.session_state.get("surface_toggle", True)

# Matplotlib convergence plot
st.subheader("Best objective over iterations (convergence)")
if apso_enabled:
    st.caption("APSO enabled: inertia and trust parameters adapt using diversity- and schedule-based rules.")
fig_hist, ax_hist = plt.subplots()
ax_hist.set_xlabel("Iteration")
ax_hist.set_ylabel("Best f")

best_pos = None
best_fit = None
history: List[float] = []
final_swarm = None

if run:
    f = BENCHMARKS[benchmark]
    best_pos, best_fit, history, final_swarm, w_trace, c1_trace, c2_trace = pso_optimize(
        f=f, dim=dim, low=lo, high=hi, ns=ns, iters=iters, c1=c1, c2=c2,
        r_mode=r_mode, r_fixed=(r1_fixed, r2_fixed), topology=topology,
        neigh_size=neigh_size, inertia_w=inertia_w, seed=seed, apso=apso_enabled)

    # ---- Matplotlib plots ----
    ax_hist.plot(np.arange(len(history)), history)
    st.pyplot(fig_hist)

    # --- Parameter traces (Matplotlib) ---
    st.subheader("APSO Parameter Traces (w, c1, c2)")
    fig_param, ax_param = plt.subplots()
    ax_param.set_xlabel("Iteration")
    ax_param.set_ylabel("Value")
    ax_param.plot(np.arange(1, len(w_trace)+1), w_trace, label="w")
    ax_param.plot(np.arange(1, len(c1_trace)+1), c1_trace, label="c1")
    ax_param.plot(np.arange(1, len(c2_trace)+1), c2_trace, label="c2")
    ax_param.legend()
    st.pyplot(fig_param)

    # ---- Plotly versions ----
    if show_plotly:
        st.subheader("Plotly — Convergence")
        df_hist = pd.DataFrame({"iteration": np.arange(len(history)), "best_f": history})
        fig_pl_hist = px.line(df_hist, x="iteration", y="best_f", title="Convergence (Best f)")
        st.plotly_chart(fig_pl_hist, use_container_width=True)

        # Plotly parameter traces
        st.subheader("Plotly — APSO Parameter Traces")
        df_tr = pd.DataFrame({
            "iteration": np.arange(1, len(w_trace)+1),
            "w": w_trace,
            "c1": c1_trace,
            "c2": c2_trace,
        })
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=df_tr["iteration"], y=df_tr["w"], mode="lines", name="w"))
        fig_tr.add_trace(go.Scatter(x=df_tr["iteration"], y=df_tr["c1"], mode="lines", name="c1"))
        fig_tr.add_trace(go.Scatter(x=df_tr["iteration"], y=df_tr["c2"], mode="lines", name="c2"))
        fig_tr.update_layout(title="APSO Parameters over Iterations", xaxis_title="Iteration", yaxis_title="Value")
        st.plotly_chart(fig_tr, use_container_width=True)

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
    df_swarm = None
    df_pf = None
    if show_pareto and final_swarm is not None:
        st.subheader("Pareto Plot (choose 2 objectives)")
        f_names = list(BENCHMARKS.keys())
        f1_name = st.selectbox("Objective 1", f_names, index=0, key="pareto_obj1")
        f2_name = st.selectbox("Objective 2", f_names, index=1, key="pareto_obj2")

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

        # Build DataFrames for saving
        df_swarm = pd.DataFrame({f1_name: F1, f2_name: F2})
        df_pf = pd.DataFrame({f1_name: pf[:, 0], f2_name: pf[:, 1]})

        # Plotly
        if show_plotly:
            st.subheader("Plotly — Pareto")
            fig_scatter = px.scatter(df_swarm, x=f1_name, y=f2_name, opacity=0.7, title="Swarm Objectives")
            fig_pf = go.Figure(fig_scatter)
            fig_pf.add_trace(go.Scatter(x=df_pf[f1_name], y=df_pf[f2_name], mode="lines+markers", name="Pareto front"))
            st.plotly_chart(fig_pf, use_container_width=True)

    # --- Save results as CSV ---
    st.subheader("Save results as CSV")
    with st.expander("Download CSV files"):
        # Prepare DataFrames
        df_hist = pd.DataFrame({"iteration": np.arange(len(history)), "best_f": history})
        df_tr = pd.DataFrame({
            "iteration": np.arange(1, len(w_trace)+1),
            "w": w_trace,
            "c1": c1_trace,
            "c2": c2_trace,
        })
        # Filenames
        col_a, col_b = st.columns(2)
        with col_a:
            fname_hist = st.text_input("History filename", value="history.csv")
            fname_tr = st.text_input("Parameter traces filename", value="traces.csv")
            fname_fit = st.text_input("Fitness table filename", value="fitness.csv")
        with col_b:
            fname_swarm = st.text_input("Pareto swarm filename (if available)", value="pareto_swarm.csv")
            fname_pf = st.text_input("Pareto front filename (if available)", value="pareto_front.csv")
        # Download buttons
        st.download_button("Download history CSV", df_hist.to_csv(index=False).encode("utf-8"), file_name=fname_hist, mime="text/csv", key="dl_history") 
        st.download_button("Download parameter traces CSV", df_tr.to_csv(index=False).encode("utf-8"), file_name=fname_tr, mime="text/csv", key="dl_traces")
        st.download_button("Download fitness table CSV", df.to_csv(index=False).encode("utf-8"), file_name=fname_fit, mime="text/csv", key="dl_fitness")
        if df_swarm is not None and df_pf is not None:
            st.download_button("Download Pareto swarm CSV", df_swarm.to_csv(index=False).encode("utf-8"), file_name=fname_swarm, mime="text/csv", key="dl_swarm")
            st.download_button("Download Pareto front CSV", df_pf.to_csv(index=False).encode("utf-8"), file_name=fname_pf, mime="text/csv", key="dl_pf")

    st.markdown("### Best solution (x*)")
    st.write({"f*": best_fit, "x*": np.array(best_pos).round(6).tolist(), "topology": topology})
