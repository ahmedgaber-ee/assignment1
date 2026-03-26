# Soft Computing Assignment 1

## 1. Introduction

This assignment compares two swarm intelligence algorithms, Particle Swarm Optimization (PSO) and Artificial Bee Colony (ABC), against one significant modification of each algorithm. The goal is to test how these approaches behave on two benchmark minimization problems with different characteristics:

- `Rastrigin`: highly multimodal, so the main difficulty is escaping local minima.
- `Styblinski-Tang`: smoother than Rastrigin but still non-convex, with a known negative-valued global minimum.

Swarm-based methods are appropriate here because they balance exploration and exploitation without requiring gradient information. That makes them suitable for the benchmark functions in the assignment, especially as the dimensionality grows from `5` to `10` and then `50` variables.

## 2. Method And Experiments

### 2.1 Baseline Algorithms

- `PSO`: standard global-best PSO with position, velocity, personal-best, and global-best updates.
- `ABC`: standard employed bee, onlooker bee, and scout bee phases with greedy replacement.

### 2.2 Proposed Modifications

#### Modified PSO: Stagnation-Aware Restart PSO

The baseline PSO can collapse too early around a local optimum, especially on Rastrigin. To change the algorithm behaviour in a significant way, I introduced a stagnation-aware restart mechanism.

- The inertia weight decreases linearly from `0.9` to `0.4`, which gradually shifts the swarm from exploration to exploitation.
- If the global best does not improve for a fixed number of iterations, the worst `25%` of particles are reinitialized using a mix of opposition-based positions and Gaussian samples around the current global best.
- Their personal memories are reset, so these particles genuinely re-enter the search instead of being pulled back to an old local basin.

This is more than a simple parameter tweak because the swarm can explicitly recover diversity after stagnation. The intended benefit is better escape from local minima in multimodal landscapes and better late-stage refinement in higher dimensions.

#### Modified ABC: Best-Guided Multi-Dimensional ABC

The standard ABC perturbs only one dimension at a time and relies heavily on random neighbour differences. That can make convergence slow in medium and high dimensions. I therefore used a best-guided variant with two structural changes:

- Each candidate update modifies `ceil(sqrt(d))` dimensions instead of only one dimension.
- The candidate formula includes attraction toward the current global best in addition to the normal neighbour-difference term.
- When a food source is abandoned, the scout bee creates a new source near the global best half of the time and uses a fully random restart otherwise.

This changes the search behaviour substantially by increasing exploitation pressure while retaining some diversity. The intended benefit is faster convergence on smoother landscapes such as Styblinski-Tang, while still allowing enough exploration for Rastrigin.

### 2.3 Benchmark Functions

- `Rastrigin(x) = 10n + sum(x_i^2 - 10 cos(2*pi*x_i))`, global minimum `f(x*) = 0` at `x* = [0, ..., 0]`.
- `Styblinski-Tang(x) = 0.5 * sum(x_i^4 - 16x_i^2 + 5x_i)`, global minimum at `x_i approx -2.903534` with `f(x*) approx -39.16617n`.

### 2.4 Experimental Setup

- Dimensions tested: `5`, `10`, and `50`.
- For every algorithm/function/dimension case, I tested a range of population and iteration settings, using larger settings for higher dimensions.
- Configuration sweep repeats: `3` independent runs per candidate setting.
- Final averaging runs: `8` independent runs for the selected minimal setting.
- Selection rule for the final setting: choose the lowest-cost population/iteration pair whose mean gap is within `15% + 0.01` of the best gap observed during the sweep.
- Evaluation measures reported below: mean best objective value, standard deviation, mean gap from the known optimum, mean Euclidean distance from the known optimum point, and mean runtime.

| Dimensions | Population / Iteration Pairs Tested |
| --- | --- |
| 5 | 20/200, 30/400, 40/600 |
| 10 | 30/400, 50/800, 70/1200 |
| 50 | 60/800, 90/1400, 120/2000 |

### 2.5 Execution Environment

- Platform: `Windows-10-10.0.19045-SP0`
- Processor: `Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz`
- Memory (GB): `7.92`
- Python: `3.13.1`
- NumPy: `2.2.5`
- Total experiment runtime: `1980.55 s`

## 3. Results

The tables below report the best estimated minimal population/iteration setting for each case, then the average performance over repeated runs using that setting.

### 3.1 Rastrigin Results

| Dim | Algorithm | Chosen Pop/Iter | Mean Best Value | Std. Dev. | Mean Gap | Mean Distance | Mean Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | ABC | 20/200 | 2.68009e-10 | 4.95446e-10 | 2.68009e-10 | 7.34208e-07 | 0.279 |
| 5 | Modified ABC | 30/400 | 0 | 0 | 0 | 5.28642e-09 | 1.6419 |
| 5 | Modified PSO | 40/600 | 0 | 0 | 0 | 5.87871e-09 | 0.03547 |
| 5 | PSO | 40/600 | 1.243699 | 0.824976 | 1.243699 | 1.013150 | 0.02971 |
| 10 | ABC | 30/400 | 7.14369e-10 | 1.8204e-09 | 7.14369e-10 | 9.27505e-07 | 0.9096 |
| 10 | Modified ABC | 70/1200 | 0.838281 | 1.279295 | 0.838281 | 0.200125 | 13.6089 |
| 10 | Modified PSO | 70/1200 | 1.498954 | 1.313850 | 1.498954 | 0.947992 | 0.2095 |
| 10 | PSO | 70/1200 | 5.596642 | 3.515508 | 5.596642 | 2.239588 | 0.2746 |
| 50 | ABC | 90/1400 | 0.592091 | 0.89967 | 0.592091 | 0.431535 | 11.1891 |
| 50 | Modified ABC | 120/2000 | 38.009108 | 20.346742 | 38.009108 | 4.536432 | 50.9848 |
| 50 | Modified PSO | 90/1400 | 120.194257 | 19.023922 | 120.194257 | 10.816528 | 0.3309 |
| 50 | PSO | 60/800 | 133.581742 | 22.196200 | 133.581742 | 11.475118 | 0.1286 |

### 3.2 Styblinski-Tang Results

| Dim | Algorithm | Chosen Pop/Iter | Mean Best Value | Std. Dev. | Mean Gap | Mean Distance | Mean Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | ABC | 20/200 | -195.830829 | 3.33274e-14 | 7.10543e-15 | 2.80963e-08 | 0.3609 |
| 5 | Modified ABC | 20/200 | -195.830829 | 2.21257e-08 | 1.68421e-08 | 2.0827e-05 | 0.6042 |
| 5 | Modified PSO | 30/400 | -185.228289 | 6.121379 | 10.602539 | 4.237753 | 0.03413 |
| 5 | PSO | 40/600 | -185.228289 | 9.350561 | 10.602539 | 3.824016 | 0.0963 |
| 10 | ABC | 30/400 | -391.661657 | 2.00972e-14 | 4.9738e-14 | 6.91094e-08 | 1.8336 |
| 10 | Modified ABC | 30/400 | -391.661657 | 5.68434e-14 | 7.10543e-15 | 5.31645e-08 | 2.6036 |
| 10 | Modified PSO | 50/800 | -343.950230 | 9.838740 | 47.711427 | 10.331904 | 0.09632 |
| 10 | PSO | 70/1200 | -361.621129 | 11.035473 | 30.040528 | 8.079129 | 0.1947 |
| 50 | ABC | 90/1400 | -1958.31 | 4.9647e-08 | 7.09866e-08 | 6.03954e-05 | 14.6387 |
| 50 | Modified ABC | 60/800 | -1954.77 | 6.121379 | 3.534180 | 1.412584 | 10.6859 |
| 50 | Modified PSO | 90/1400 | -1682.64 | 34.627748 | 275.666022 | 24.900213 | 0.5343 |
| 50 | PSO | 60/800 | -1657.90 | 44.564311 | 300.405281 | 25.974311 | 0.2156 |

### 3.3 Best Algorithm By Case

- Rastrigin, 5D: `Modified ABC` had the lowest mean gap (0) using population/iterations `30/400`.
- Rastrigin, 10D: `ABC` had the lowest mean gap (7.14369e-10) using population/iterations `30/400`.
- Rastrigin, 50D: `ABC` had the lowest mean gap (0.592091) using population/iterations `90/1400`.
- Styblinski-Tang, 5D: `ABC` had the lowest mean gap (7.10543e-15) using population/iterations `20/200`.
- Styblinski-Tang, 10D: `Modified ABC` had the lowest mean gap (7.10543e-15) using population/iterations `30/400`.
- Styblinski-Tang, 50D: `ABC` had the lowest mean gap (7.09866e-08) using population/iterations `90/1400`.

Across the six benchmark cases, the ranking by number of wins was:

- `ABC` won `4` case(s).
- `Modified ABC` won `2` case(s).
- `Modified PSO` won `0` case(s).
- `PSO` won `0` case(s).

## 4. Discussion

### 4.1 Did The Modifications Help?

- Rastrigin, 5D: modified PSO changed the mean gap by 1.243699 and modified ABC changed it by 2.68009e-10 (positive values mean the modification improved performance).
- Rastrigin, 10D: modified PSO changed the mean gap by 4.097688 and modified ABC changed it by -0.838281 (positive values mean the modification improved performance).
- Rastrigin, 50D: modified PSO changed the mean gap by 13.387485 and modified ABC changed it by -37.417017 (positive values mean the modification improved performance).
- Styblinski-Tang, 5D: modified PSO changed the mean gap by 3.2685e-13 and modified ABC changed it by -1.68421e-08 (positive values mean the modification improved performance).
- Styblinski-Tang, 10D: modified PSO changed the mean gap by -17.670899 and modified ABC changed it by 4.26326e-14 (positive values mean the modification improved performance).
- Styblinski-Tang, 50D: modified PSO changed the mean gap by 24.739259 and modified ABC changed it by -3.534180 (positive values mean the modification improved performance).

- `Modified PSO` improved on `PSO` in `4` case(s), was worse in `1` case(s), and was effectively tied in `1` case(s). Its biggest gain was on `Styblinski-Tang` 50D (24.739259 lower mean gap), while its biggest loss was on `Styblinski-Tang` 10D (17.670899 higher mean gap).
- `Modified ABC` improved on `ABC` in `0` case(s), was worse in `4` case(s), and was effectively tied in `2` case(s). Its biggest gain was on `Rastrigin` 5D (2.68009e-10 lower mean gap), while its biggest loss was on `Rastrigin` 50D (37.417017 higher mean gap).

### 4.2 Interpretation

- `ABC` was the most reliable algorithm in these experiments. It won four of the six benchmark cases, reached essentially exact optima on both Styblinski-Tang tables, and was the strongest method in 10D and 50D Rastrigin.
- `Modified PSO` did what it was designed to do on Rastrigin: it improved over baseline PSO in every Rastrigin case by reducing the mean gap from `1.243699` to `0` in 5D, from `5.596642` to `1.498954` in 10D, and from `133.581742` to `120.194257` in 50D. Even so, both PSO variants remained clearly weaker than the ABC variants on these benchmarks.
- `Modified ABC` was mixed. It solved 5D Rastrigin exactly and matched the best result on 10D Styblinski-Tang, which shows the benefit of stronger exploitation. However, it also became much worse than baseline ABC on 10D and 50D Rastrigin and on 50D Styblinski-Tang. That indicates the extra pull toward the current best was too aggressive in harder or more deceptive landscapes, causing premature convergence.
- Higher dimensions needed larger budgets. The selected settings moved from small budgets such as `20/200` in 5D to `90/1400` or `120/2000` in 50D, which is consistent with the assignment requirement and with the increasing difficulty of high-dimensional search.
- Runtime grew most sharply for the modified ABC because it updates multiple dimensions per candidate and often used the largest chosen budgets. The clearest example was 50D Rastrigin, where modified ABC averaged `50.9848 s` per run but still performed worse than baseline ABC.

### 4.3 Which Algorithm Was Probably Better?

For this assignment, the best overall answer is that `ABC` was probably the better algorithm. It produced the strongest average results in most cases, especially on Styblinski-Tang and on the harder higher-dimensional settings. The more detailed conclusion is:

- Use baseline `ABC` when reliability matters across different landscapes and dimensions.
- Use `Modified PSO` only when the main concern is improving a weak PSO baseline on multimodal problems; it helped relative to PSO, but not enough to beat ABC here.
- Use `Modified ABC` cautiously. It can be excellent when stronger best-guided exploitation is appropriate, but it can fail badly when that same pressure destroys diversity too early.

## 5. Conclusion

This experiment shows why swarm algorithms must be tuned to the search landscape rather than judged only by their textbook form. A significant modification can help, but only when it changes the search dynamics in a way that matches the difficulty of the problem.

The main lessons are:

- Diversity recovery is important for multimodal search.
- Best-guided exploitation is useful on smoother landscapes and in later optimization stages.
- The population and iteration budget should grow with dimensionality.
- A modification that improves one benchmark can hurt another benchmark if it over-corrects the exploration/exploitation tradeoff.

## Appendix

- Experiment code: `swarm_assignment.py`
- Raw sweep summary: `results/configuration_scan_summary.csv`
- Selected configurations: `results/selected_configs.csv`
- Final averaged results: `results/final_results.csv`
- Raw run logs: `results/raw_runs.csv`

The Python script in the appendix contains the full implementation of PSO, modified PSO, ABC, modified ABC, the benchmark functions, the experiment runner, and the report generation logic.
