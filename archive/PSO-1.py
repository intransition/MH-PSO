# streamlit_pso.py
# Streamlit GUI for a Particle Swarm Optimizer (PSO)
# - Choose local-best (lbest) or global-best (gbest) topology
# - Parameters: swarm size, neighborhood size, iterations, c1, c2, r1/r2 handling
# - Benchmarks: Sphere, Rastrigin, Sinusoidal
# - Outputs: fitness table across benchmarks and Pareto plots between any two
# - Core PSO step is heavily commented: each instruction explains the action performed

import math
from typing import Callable, Dict, Tuple, List

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ------------------------------
# Benchmark functions (minimization)
# ------------------------------

def sphere(x: np.ndarray) -> float:
    """Sphere function: f(x) = sum(x_i^2) — convex, minimum at 0."""
    return float(np.sum(x * x))


def rastrigin(x: np.ndarray) -> float:
    """Rastrigin: multimodal; f(x) = 10n + sum(x_i^2 - 10 cos(2π x_i))."""
    A = 10.0
    n = x.size
    return float(A * n + np.sum(x * x - A * np.cos(2 * np.pi * x)))


def sinusoidal(x: np.ndarray) -> float:
    """A simple sinusoidal landscape: f(x) = sum( sin(x_i)^2 ). Minima at kπ."""
    return float(np.sum(np.sin(x) ** 2))

BENCHMARKS: Dict[str, Callable[[np.ndarray], float]] = {
    "Sphere": sphere,
    "Rastrigin": rastrigin,
    "Sinusoidal": sinusoidal,
}

# Default bounds per benchmark (same across dims)
DEFAULT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Sphere": (-5.0, 5.0),
    "Rastrigin": (-5.12, 5.12),
    "Sinusoidal": (-10.0, 10.0),
}

# ------------------------------
# Pareto utilities (2-objective)
# ------------------------------

def dominates(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Return True if point a = (f1, f2) Pareto-dominates point b for minimization."""
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])


def pareto_front(points: np.ndarray) -> np.ndarray:
    """Compute non-dominated indices from an (N,2) array of objective values."""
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
# PSO core (documented line-by-line)
# ------------------------------

def pso_optimize(
    f: Callable[[np.ndarray], float],  # objective function
    dim: int,                          # dimensionality of the search space
    low: float,                        # lower bound for each dimension
    high: float,                       # upper bound for each dimension
    ns: int,                           # swarm size (number of particles)
    iters: int,                        # number of iterations (time steps)
    c1: float,                         # cognitive acceleration coefficient
    c2: float,                         # social acceleration coefficient
    r_mode: str,                       # "random_each_step" | "fixed_scalars"
    r_fixed: Tuple[float, float],      # (r1, r2) used when r_mode == "fixed_scalars"
    topology: str,                     # "gbest" | "lbest"
    neigh_size: int,                   # neighborhood size for lbest (odd recommended)
    inertia_w: float = 0.7,            # inertia weight
    seed: int = 42,                    # RNG seed for reproducibility
) -> Tuple[np.ndarray, float, List[float], np.ndarray]:
    """Run a vanilla PSO with optional local-best topology.

    Returns: (gbest_position, gbest_fitness, best_history, final_swarm_positions)
    """
    rng = np.random.default_rng(seed)  # create RNG with seed for reproducibility

    # --- Initialization ---
    lows = np.full(dim, low)                     # vector of lower bounds for each dimension
    highs = np.full(dim, high)                   # vector of upper bounds for each dimension
    X = rng.uniform(lows, highs, size=(ns, dim)) # initialize particle positions uniformly within bounds
    V = np.zeros_like(X)                         # initialize particle velocities to zero

    # Evaluate initial fitness for all particles
    fitness = np.array([f(x) for x in X])        # compute f(x) for each particle

    P = X.copy()                                 # personal-best positions start at initial positions
    Pfit = fitness.copy()                        # personal-best fitness values start at initial fitness

    # Determine initial global/local best reference
    if topology == "gbest":
        g_idx = int(np.argmin(Pfit))             # index of the best personal-best fitness
        G = P[g_idx].copy()                      # global-best position vector
        Gfit = float(Pfit[g_idx])                # global-best fitness value
    else:
        # For lbest, we still track a global best for history; neighborhoods defined per particle
        g_idx = int(np.argmin(Pfit))             # index of best overall
        G = P[g_idx].copy()                      # initialize global best (for history only)
        Gfit = float(Pfit[g_idx])                # its fitness

    best_history: List[float] = [Gfit]           # record best fitness at iteration 0

    # Precompute a circular neighborhood for lbest topology (ring)
    if topology == "lbest":
        # create an array of neighbor indices for each particle using ring topology
        half = max(1, neigh_size // 2)           # number of neighbors on each side
        neighbors = []                            # list to hold neighbor index arrays
        for i in range(ns):                       # for each particle index i
            idxs = []                             # start an empty list of indices
            for d in range(-half, half + 1):      # include self and symmetric neighbors
                j = (i + d) % ns                  # wrap-around using modulo for ring
                idxs.append(j)                    # add the neighbor index
            neighbors.append(np.array(idxs, dtype=int))  # store as numpy array

    # --- Main PSO loop ---
    for t in range(1, iters + 1):                 # iterate from 1 to iters inclusive
        if r_mode == "random_each_step":
            R1 = rng.random((ns, dim))            # generate fresh r1 random numbers for all particles and dims
            R2 = rng.random((ns, dim))            # generate fresh r2 random numbers for all particles and dims
        else:
            r1_fixed, r2_fixed = r_fixed          # unpack fixed scalar values for r1 and r2
            R1 = np.full((ns, dim), r1_fixed)     # fill matrix with fixed r1 for all particles and dims
            R2 = np.full((ns, dim), r2_fixed)     # fill matrix with fixed r2 for all particles and dims

        if topology == "gbest":
            # Velocity update using global-best attractor for every particle
            V = (
                inertia_w * V +                   # apply inertia to previous velocity
                c1 * R1 * (P - X) +               # cognitive pull toward particle's personal best
                c2 * R2 * (G - X)                 # social pull toward global best position
            )
        else:
            # lbest: compute a local best for each particle from its neighborhood
            L = np.zeros_like(X)                  # allocate array for each particle's neighborhood best position
            for i in range(ns):                   # for each particle i
                neigh = neighbors[i]              # get indices in particle i's neighborhood
                local_idx = neigh[np.argmin(Pfit[neigh])]  # choose neighbor with smallest personal-best fitness
                L[i] = P[local_idx]               # set local best position for particle i
            # Velocity update using local-best attractor
            V = (
                inertia_w * V +                   # inertia term
                c1 * R1 * (P - X) +               # cognitive term
                c2 * R2 * (L - X)                 # social term using local-best position
            )

        # Optional velocity clamping: limit step size as a fraction of search range
        vmax = 0.2 * (highs - lows)               # 20% of the domain size per dimension
        V = np.clip(V, -vmax, vmax)               # clip velocities to [-vmax, vmax]

        # Position update with bounds handling
        X = X + V                                 # advance positions by velocity
        X = np.minimum(np.maximum(X, lows), highs)# project any out-of-bounds positions back into the domain

        # Evaluate fitness at new positions
        fitness = np.array([f(x) for x in X])     # compute f(x) for updated positions

        # Personal-best update
        improved = fitness < Pfit                 # boolean mask where current fitness improved over personal best
        P[improved] = X[improved]                 # update personal-best positions where improved
        Pfit[improved] = fitness[improved]        # update personal-best fitness values accordingly

        # Global-best tracking (for plotting) and for gbest topology's social term
        gi = int(np.argmin(Pfit))                 # find index of current best personal-best fitness across swarm
        if Pfit[gi] < Gfit:                       # if a new global best is found
            Gfit = float(Pfit[gi])                # update stored global-best fitness
            G = P[gi].copy()                      # update stored global-best position

        best_history.append(Gfit)                 # record best fitness for this iteration

    return G, Gfit, best_history, X               # return best solution, its fitness, history, and final swarm positions

# ------------------------------
# Streamlit GUI
# ------------------------------

st.set_page_config(page_title="PSO Optimizer — GUI", layout="wide")
st.title("PSO Optimizer — GUI with Local/Global Best and Pareto Analysis")

# Sidebar — Parameter inputs
st.sidebar.header("PSO Parameters")
dim = int(st.sidebar.number_input("Dimensionality", min_value=1, value=2))
benchmark = st.sidebar.selectbox("Benchmark function for optimization", list(BENCHMARKS.keys()), index=0)
lo, hi = DEFAULT_BOUNDS[benchmark]
lo = float(st.sidebar.text_input("Lower bound", value=str(lo)))
hi = float(st.sidebar.text_input("Upper bound", value=str(hi)))

ns = int(st.sidebar.number_input("Swarm size (ns)", min_value=2, value=30))
neigh_size = int(st.sidebar.number_input("Neighborhood size (for lbest)", min_value=1, value=3))
iters = int(st.sidebar.number_input("Iterations", min_value=1, value=10000))

c1 = float(st.sidebar.number_input("Acceleration c1", value=1.5, step=0.1))
c2 = float(st.sidebar.number_input("Acceleration c2", value=1.5, step=0.1))

r_mode = st.sidebar.selectbox("Random vectors r1, r2", ["random_each_step", "fixed_scalars"]) 
if r_mode == "fixed_scalars":
    r1_fixed = float(st.sidebar.slider("r1 fixed scalar", min_value=0.0, max_value=1.0, value=0.5))
    r2_fixed = float(st.sidebar.slider("r2 fixed scalar", min_value=0.0, max_value=1.0, value=0.5))
else:
    r1_fixed = 0.0
    r2_fixed = 0.0

inertia_w = float(st.sidebar.number_input("Inertia w", value=0.7, step=0.05))
topology = st.sidebar.selectbox("Topology", ["gbest", "lbest"], index=0)
seed = int(st.sidebar.number_input("Random seed", value=42))

run = st.sidebar.button("Run PSO 🚀")

# Main panels
col1, col2 = st.columns([1,1])

with col1:
    st.subheader("Best objective over iterations")
    fig_hist, ax_hist = plt.subplots()
    ax_hist.set_xlabel("Iteration")
    ax_hist.set_ylabel("Best f")

with col2:
    st.subheader("Pareto plot (choose 2 functions)")
    # Choose any two functions for a bi-objective Pareto scatter of final swarm
    f_names = list(BENCHMARKS.keys())
    f1_name = st.selectbox("Objective 1", f_names, index=0)
    f2_name = st.selectbox("Objective 2", f_names, index=1)
    fig_pareto, ax_pareto = plt.subplots()
    ax_pareto.set_xlabel(f1_name)
    ax_pareto.set_ylabel(f2_name)

# Results placeholders
best_pos = None
best_fit = None
history: List[float] = []
final_swarm = None

# Run optimizer
if run:
    f = BENCHMARKS[benchmark]
    best_pos, best_fit, history, final_swarm = pso_optimize(
        f=f,
        dim=dim,
        low=lo,
        high=hi,
        ns=ns,
        iters=iters,
        c1=c1,
        c2=c2,
        r_mode=r_mode,
        r_fixed=(r1_fixed, r2_fixed),
        topology=topology,
        neigh_size=neigh_size,
        inertia_w=inertia_w,
        seed=seed,
    )

    # Plot convergence history
    ax_hist.plot(np.arange(len(history)), history)
    st.pyplot(fig_hist)

    # Build fitness table across all three benchmarks (evaluate best found position on each)
    table_rows = []
    for name, fn in BENCHMARKS.items():
        val = fn(best_pos)
        table_rows.append({"Function": name, "Fitness at x*": val})
    df = pd.DataFrame(table_rows).set_index("Function")
    st.subheader("Fitness of x* across benchmark functions")
    st.dataframe(df)

    # Pareto plot using final swarm against two chosen objectives
    if final_swarm is not None:
        F1 = np.array([BENCHMARKS[f1_name](x) for x in final_swarm])
        F2 = np.array([BENCHMARKS[f2_name](x) for x in final_swarm])
        pts = np.stack([F1, F2], axis=1)
        ax_pareto.scatter(pts[:, 0], pts[:, 1], alpha=0.6, label="Swarm")
        idx = pareto_front(pts)
        pf = pts[idx]
        ax_pareto.plot(pf[:, 0], pf[:, 1], lw=2, label="Pareto front")
        ax_pareto.legend()
        st.pyplot(fig_pareto)

    # Show best solution details
    st.markdown("### Best solution (x*)")
    st.write({
        "f*": best_fit,
        "x*": np.array(best_pos).round(6).tolist() if best_pos is not None else None,
        "topology": topology,
        "swarm_size": ns,
        "iterations": iters,
    })

# Notes & guidance
with st.expander("Notes"):
    st.markdown(
        """
        - **r1/r2 handling**: choose *random_each_step* for standard PSO, or *fixed_scalars* to experiment with deterministic pulls.
        - **Neighborhood size** applies to *lbest* (ring) topology; odd sizes (3, 5, ...) are typical. In *gbest*, it's ignored.
        - **Bounds** are applied per-dimension. Velocity is softly clamped to 20% of the range per step.
        - Pareto plot shows the final swarm trade-off between any two selected objectives; front is computed on those two only.
        """
    )
