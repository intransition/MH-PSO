# MH-PSO — Particle Swarm Optimisation explorer

A small Streamlit app to see how particle swarm optimisation (PSO) behaves on standard
benchmark functions, and how much the result depends on the random seed and the
coefficients.

![screenshot](docs/screenshot.png)

## Run it

```bash
git clone https://codeberg.org/carlofan/MH-PSO.git
cd MH-PSO
uv sync
uv run streamlit run streamlit_pso2.py
```

Then open http://localhost:8501.

## What it does

- Minimises one of five test functions (Sphere, Rastrigin, Rosenbrock, Griewank, Sinusoidal)
  or an applied example (EV charging cost, below)
  in 2 to 30 dimensions, on the function's standard search domain or a custom one.
- Repeats the optimisation over several seeds and reports the median convergence curve
  with its 25–75 % band, the best, median and worst final values, and the success rate.
- Offers global-best (gbest) and ring (lbest) topologies, and an adaptive option.
- Shows the function surface over the first two coordinates with the final swarm on it.
- Optionally places the final swarm in a two-objective space (any two benchmarks) and
  marks the non-dominated points.
- Exports convergence histories and per-run results as CSV.

## Applied example: EV charging cost

`EV charging cost` schedules one electric vehicle's charging over a day at least cost.
Each coordinate is the charging power in one time slot, as a fraction of the charger's
11 kW maximum; with 24 dimensions the slots are hourly. The objective is the energy cost
under an illustrative time-of-use tariff, plus a penalty per kWh missing from the 40 kWh
required. The exact optimum (fill the cheapest slots first) is known, so the app reports
each run's gap to it.

With 24 dimensions and the other defaults (200 iterations, 10 seeds), gbest reaches the optimum
in 3 runs of 10 (median cost 18 % above it), lbest in 9 of 10 (all within 1 %).

### Adding your own objective

1. Write a function that takes an array `x` of shape `(..., dim)` and returns one value
   per row (`axis=-1`). Map `x` from the search domain to your real decision variables
   inside the function if they have different ranges.
2. Express constraints as penalties added to the value.
3. Register it in `BENCHMARKS`, `STANDARD_BOUNDS` and `OPTIMUM_TEXT`, and in `F_STAR`
   if the minimum is known.

## Default parameters

| Parameter | Default | Why |
|---|---|---|
| Inertia *w* | 0.7298 | Constriction factor χ of Clerc & Kennedy (2002), written in inertia form |
| *c1*, *c2* | 1.49618 | χ × 2.05, the same constriction setting |
| Swarm size | 30 | Usual range 20–50 |
| Velocity clamp | 0.2 × range | Eberhart & Shi (2000) pair constriction with a limit equal to the full range; 0.2 is a tighter choice that keeps 2-D demos readable (set 1.0 to follow them) |
| Iterations | 200 | Enough for 2-D demos; raise for 10–30 dimensions |
| Runs | 10 seeds | One run proves little; compare settings on the statistics |

### Where *w* and *c1*, *c2* come from

Clerc & Kennedy (2002) write the velocity update with a constriction factor χ:

v ← χ [ v + φ₁ r₁ (p − x) + φ₂ r₂ (g − x) ],  χ = 2 / |2 − φ − √(φ² − 4φ)|,  φ = φ₁ + φ₂ > 4

With their recommended φ₁ = φ₂ = 2.05 (φ = 4.1), χ = 0.72984. Multiplying out the
bracket gives the usual inertia form v ← w v + c₁ r₁ (p − x) + c₂ r₂ (g − x) with

w = χ = 0.7298,  c₁ = c₂ = χ × 2.05 = 1.49618.

Eberhart & Shi (2000) compared inertia weights with constriction on five benchmark
functions and concluded that the best approach is the constriction factor combined with a
velocity limit. They used w = 0.729 and c₁ = c₂ = 1.49445, i.e. the same derivation
with χ rounded to 0.729 (0.729 × 2.05 = 1.49445). Bratton & Kennedy (2007) adopted the same constriction setting in their
proposed standard PSO.

The **adaptive option** lowers *w* linearly from 0.9 to 0.4 (Shi & Eberhart, 1998) and
switches *c1*/*c2* between 2.0/1.2 and 1.2/2.0 depending on how spread out the swarm is.
It is a simple heuristic, not the APSO of Zhan et al. (2009).

The **fixed r1, r2** option removes the randomness from the update. It exists to show
why the random factors matter, not as a real setting.

## How to read the plots

- **Convergence**: best value found so far against iteration, median over the runs with
  the 25–75th percentile band. A band that flattens well above zero means the swarm is
  stuck in a local minimum (typical on Rastrigin in 10+ dimensions).
- **Surface**: the function over (x1, x2) with the other coordinates at 0. Above two
  dimensions the swarm is drawn on that slice, so its height is not its true value.
- **Pareto view**: the swarm optimised one function only. The plot shows the trade-off
  between two functions among its final positions; it is not multi-objective PSO.

## Background

Written as a learning exercise on metaheuristics and refreshed in December 2026:
moved to `uv`, literature defaults, multi-seed statistics, vectorised benchmarks,
and results that persist across reruns. Earlier versions are in `archive/`.

## References

- Kennedy, J., Eberhart, R. (1995). Particle swarm optimization. *Proc. ICNN'95*, 1942–1948.
- Shi, Y., Eberhart, R. (1998). A modified particle swarm optimizer. *Proc. IEEE CEC*, 69–73.
- Clerc, M., Kennedy, J. (2002). The particle swarm — explosion, stability, and convergence
  in a multidimensional complex space. *IEEE Trans. Evol. Comput.* 6(1), 58–73.
- Eberhart, R. C., Shi, Y. (2000). Comparing inertia weights and constriction factors in
  particle swarm optimization. *Proc. 2000 Congress on Evolutionary Computation (CEC 2000)*,
  vol. 1, 84–88.
- Bratton, D., Kennedy, J. (2007). Defining a standard for particle swarm optimization.
  *Proc. IEEE Swarm Intelligence Symposium*, 120–127.
- Zhan, Z.-H., Zhang, J., Li, Y., Chung, H. S.-H. (2009). Adaptive particle swarm
  optimization. *IEEE Trans. Syst. Man Cybern. B* 39(6), 1362–1381.

## Licence

MIT
