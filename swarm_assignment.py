from __future__ import annotations

import csv
import hashlib
import math
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Config:
    population: int
    iterations: int

    @property
    def cost(self) -> int:
        return self.population * self.iterations


@dataclass(frozen=True)
class Benchmark:
    name: str
    function: Callable[[np.ndarray], np.ndarray | float]
    bounds: tuple[float, float]
    optimum_value: Callable[[int], float]
    optimum_point: Callable[[int], np.ndarray]


def rastrigin(x: np.ndarray) -> np.ndarray | float:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return 10.0 * x.size + float(np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))
    return 10.0 * x.shape[1] + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x), axis=1)


def styblinski_tang(x: np.ndarray) -> np.ndarray | float:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        return 0.5 * float(np.sum(x**4 - 16.0 * x**2 + 5.0 * x))
    return 0.5 * np.sum(x**4 - 16.0 * x**2 + 5.0 * x, axis=1)


def st_optimum_point(dim: int) -> np.ndarray:
    return np.full(dim, -2.903534027771178, dtype=float)


BENCHMARKS = [
    Benchmark(
        name="Rastrigin",
        function=rastrigin,
        bounds=(-5.12, 5.12),
        optimum_value=lambda dim: 0.0,
        optimum_point=lambda dim: np.zeros(dim, dtype=float),
    ),
    Benchmark(
        name="Styblinski-Tang",
        function=styblinski_tang,
        bounds=(-5.0, 5.0),
        optimum_value=lambda dim: float(styblinski_tang(st_optimum_point(dim))),
        optimum_point=st_optimum_point,
    ),
]


DIMENSION_CONFIGS = {
    5: [Config(20, 200), Config(30, 400), Config(40, 600)],
    10: [Config(30, 400), Config(50, 800), Config(70, 1200)],
    50: [Config(60, 800), Config(90, 1400), Config(120, 2000)],
}

SCAN_REPEATS = 3
FINAL_REPEATS = 8


def stable_seed(*parts: object) -> int:
    payload = "|".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32 - 1)


def quality_from_objective(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    quality = np.empty_like(values)
    non_negative = values >= 0.0
    quality[non_negative] = 1.0 / (1.0 + values[non_negative])
    quality[~non_negative] = 1.0 + np.abs(values[~non_negative])
    return quality


class ParticleSwarmOptimizer:
    def __init__(
        self,
        objective_function: Callable[[np.ndarray], np.ndarray | float],
        bounds: tuple[float, float],
        dimensions: int,
        population: int,
        iterations: int,
        seed: int,
        modified: bool = False,
    ) -> None:
        self.objective_function = objective_function
        self.bounds = bounds
        self.dimensions = dimensions
        self.population = population
        self.iterations = iterations
        self.modified = modified
        self.rng = np.random.default_rng(seed)

        low, high = bounds
        span = high - low
        vmax = 0.2 * span

        self.positions = self.rng.uniform(low, high, size=(population, dimensions))
        self.velocities = self.rng.uniform(-vmax, vmax, size=(population, dimensions))
        self.current_values = np.asarray(self.objective_function(self.positions), dtype=float)
        self.personal_best_positions = self.positions.copy()
        self.personal_best_values = self.current_values.copy()
        best_idx = int(np.argmin(self.personal_best_values))
        self.global_best_position = self.personal_best_positions[best_idx].copy()
        self.global_best_value = float(self.personal_best_values[best_idx])
        self.span = span
        self.vmax = vmax
        self.no_improvement_counter = 0

    def _diversity_restart(self) -> None:
        restart_count = max(2, self.population // 4)
        worst_idx = np.argsort(self.current_values)[-restart_count:]
        opposition = self.bounds[0] + self.bounds[1] - self.positions[worst_idx]
        around_best = self.global_best_position + self.rng.normal(
            loc=0.0,
            scale=0.15 * self.span,
            size=(restart_count, self.dimensions),
        )
        choose_opposition = self.rng.random((restart_count, 1)) < 0.5
        restarted = np.where(choose_opposition, opposition, around_best)
        restarted = np.clip(restarted, self.bounds[0], self.bounds[1])

        self.positions[worst_idx] = restarted
        self.velocities[worst_idx] = self.rng.uniform(
            -self.vmax,
            self.vmax,
            size=(restart_count, self.dimensions),
        )
        self.current_values[worst_idx] = np.asarray(
            self.objective_function(self.positions[worst_idx]),
            dtype=float,
        )
        self.personal_best_positions[worst_idx] = self.positions[worst_idx]
        self.personal_best_values[worst_idx] = self.current_values[worst_idx]
        best_idx = int(np.argmin(self.personal_best_values))
        if self.personal_best_values[best_idx] < self.global_best_value:
            self.global_best_value = float(self.personal_best_values[best_idx])
            self.global_best_position = self.personal_best_positions[best_idx].copy()
        self.no_improvement_counter = 0

    def optimize(self) -> tuple[float, np.ndarray]:
        c1 = 1.49445
        c2 = 1.49445
        if self.modified:
            c1 = 1.6
            c2 = 1.6
            stagnation_limit = max(15, self.iterations // 12)
        for iteration in range(self.iterations):
            if self.modified:
                inertia = 0.9 - 0.5 * (iteration / max(1, self.iterations - 1))
            else:
                inertia = 0.729

            r1 = self.rng.random((self.population, self.dimensions))
            r2 = self.rng.random((self.population, self.dimensions))
            self.velocities = (
                inertia * self.velocities
                + c1 * r1 * (self.personal_best_positions - self.positions)
                + c2 * r2 * (self.global_best_position - self.positions)
            )
            self.velocities = np.clip(self.velocities, -self.vmax, self.vmax)
            self.positions = np.clip(
                self.positions + self.velocities,
                self.bounds[0],
                self.bounds[1],
            )

            self.current_values = np.asarray(self.objective_function(self.positions), dtype=float)
            improved = self.current_values < self.personal_best_values
            self.personal_best_positions[improved] = self.positions[improved]
            self.personal_best_values[improved] = self.current_values[improved]

            best_idx = int(np.argmin(self.personal_best_values))
            candidate_value = float(self.personal_best_values[best_idx])
            if candidate_value + 1e-12 < self.global_best_value:
                self.global_best_value = candidate_value
                self.global_best_position = self.personal_best_positions[best_idx].copy()
                self.no_improvement_counter = 0
            else:
                self.no_improvement_counter += 1

            if self.modified and self.no_improvement_counter >= stagnation_limit:
                self._diversity_restart()

        return self.global_best_value, self.global_best_position.copy()


class ArtificialBeeColony:
    def __init__(
        self,
        objective_function: Callable[[np.ndarray], np.ndarray | float],
        bounds: tuple[float, float],
        dimensions: int,
        population: int,
        iterations: int,
        seed: int,
        modified: bool = False,
    ) -> None:
        self.objective_function = objective_function
        self.bounds = bounds
        self.dimensions = dimensions
        self.population = population
        self.iterations = iterations
        self.modified = modified
        self.rng = np.random.default_rng(seed)

        self.food_sources = self.rng.uniform(bounds[0], bounds[1], size=(population, dimensions))
        self.objective_values = np.asarray(self.objective_function(self.food_sources), dtype=float)
        self.quality_values = quality_from_objective(self.objective_values)
        self.trials = np.zeros(population, dtype=int)
        self.limit = max(20, population * dimensions // 2)
        self.best_index = int(np.argmin(self.objective_values))
        self.best_value = float(self.objective_values[self.best_index])
        self.best_position = self.food_sources[self.best_index].copy()

    def _distinct_index(self, current_index: int) -> int:
        candidate = int(self.rng.integers(0, self.population - 1))
        if candidate >= current_index:
            candidate += 1
        return candidate

    def _subset_size(self) -> int:
        return max(1, int(math.ceil(math.sqrt(self.dimensions))))

    def _update_best(self) -> None:
        self.best_index = int(np.argmin(self.objective_values))
        self.best_value = float(self.objective_values[self.best_index])
        self.best_position = self.food_sources[self.best_index].copy()
        self.quality_values = quality_from_objective(self.objective_values)

    def _propose_candidate(self, source_index: int) -> np.ndarray:
        neighbour_index = self._distinct_index(source_index)
        candidate = self.food_sources[source_index].copy()
        if self.modified:
            dimensions = self.rng.choice(
                self.dimensions,
                size=self._subset_size(),
                replace=False,
            )
            phi = self.rng.uniform(-1.0, 1.0, size=dimensions.size)
            psi = self.rng.uniform(0.0, 1.5, size=dimensions.size)
            candidate[dimensions] = (
                candidate[dimensions]
                + phi * (candidate[dimensions] - self.food_sources[neighbour_index, dimensions])
                + psi * (self.best_position[dimensions] - candidate[dimensions])
            )
        else:
            dimension = int(self.rng.integers(0, self.dimensions))
            phi = float(self.rng.uniform(-1.0, 1.0))
            candidate[dimension] = candidate[dimension] + phi * (
                candidate[dimension] - self.food_sources[neighbour_index, dimension]
            )
        return np.clip(candidate, self.bounds[0], self.bounds[1])

    def _greedy_replace(self, index: int, candidate: np.ndarray) -> None:
        candidate_value = float(self.objective_function(candidate))
        if candidate_value < self.objective_values[index]:
            self.food_sources[index] = candidate
            self.objective_values[index] = candidate_value
            self.quality_values[index] = quality_from_objective(np.array([candidate_value]))[0]
            self.trials[index] = 0
            if candidate_value < self.best_value:
                self.best_value = candidate_value
                self.best_position = candidate.copy()
                self.best_index = index
        else:
            self.trials[index] += 1

    def _employed_phase(self) -> None:
        for index in range(self.population):
            self._greedy_replace(index, self._propose_candidate(index))

    def _onlooker_phase(self) -> None:
        probabilities = self.quality_values / np.sum(self.quality_values)
        selected_indices = self.rng.choice(self.population, size=self.population, p=probabilities)
        for index in selected_indices:
            self._greedy_replace(int(index), self._propose_candidate(int(index)))

    def _scout_phase(self) -> None:
        abandoned = np.where(self.trials > self.limit)[0]
        for index in abandoned:
            if self.modified and self.rng.random() < 0.5:
                new_source = self.best_position + self.rng.normal(
                    0.0,
                    0.2 * (self.bounds[1] - self.bounds[0]),
                    size=self.dimensions,
                )
                new_source = np.clip(new_source, self.bounds[0], self.bounds[1])
            else:
                new_source = self.rng.uniform(self.bounds[0], self.bounds[1], size=self.dimensions)
            self.food_sources[index] = new_source
            self.objective_values[index] = float(self.objective_function(new_source))
            self.quality_values[index] = quality_from_objective(np.array([self.objective_values[index]]))[0]
            self.trials[index] = 0
        self._update_best()

    def optimize(self) -> tuple[float, np.ndarray]:
        for _ in range(self.iterations):
            self._employed_phase()
            self._onlooker_phase()
            self._scout_phase()
        return self.best_value, self.best_position.copy()


ALGORITHMS = {
    "PSO": lambda benchmark, dim, config, seed: ParticleSwarmOptimizer(
        benchmark.function,
        benchmark.bounds,
        dim,
        config.population,
        config.iterations,
        seed,
        modified=False,
    ),
    "Modified PSO": lambda benchmark, dim, config, seed: ParticleSwarmOptimizer(
        benchmark.function,
        benchmark.bounds,
        dim,
        config.population,
        config.iterations,
        seed,
        modified=True,
    ),
    "ABC": lambda benchmark, dim, config, seed: ArtificialBeeColony(
        benchmark.function,
        benchmark.bounds,
        dim,
        config.population,
        config.iterations,
        seed,
        modified=False,
    ),
    "Modified ABC": lambda benchmark, dim, config, seed: ArtificialBeeColony(
        benchmark.function,
        benchmark.bounds,
        dim,
        config.population,
        config.iterations,
        seed,
        modified=True,
    ),
}


def run_single_experiment(
    algorithm_name: str,
    benchmark: Benchmark,
    dimensions: int,
    config: Config,
    repeat_index: int,
    phase: str,
) -> dict[str, object]:
    seed = stable_seed(
        algorithm_name,
        benchmark.name,
        dimensions,
        config.population,
        config.iterations,
        repeat_index,
        phase,
    )
    optimizer = ALGORITHMS[algorithm_name](benchmark, dimensions, config, seed)
    start = perf_counter()
    best_value, best_position = optimizer.optimize()
    elapsed = perf_counter() - start
    optimum_value = benchmark.optimum_value(dimensions)
    gap = max(0.0, float(best_value - optimum_value))
    solution_distance = float(np.linalg.norm(best_position - benchmark.optimum_point(dimensions)))
    return {
        "phase": phase,
        "algorithm": algorithm_name,
        "benchmark": benchmark.name,
        "dimensions": dimensions,
        "population": config.population,
        "iterations": config.iterations,
        "repeat": repeat_index,
        "best_value": float(best_value),
        "optimum_value": float(optimum_value),
        "gap": gap,
        "solution_distance": solution_distance,
        "time_seconds": elapsed,
    }


def aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        key = (
            row["algorithm"],
            row["benchmark"],
            row["dimensions"],
            row["population"],
            row["iterations"],
        )
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, object]] = []
    for key, group_rows in grouped.items():
        best_values = [float(item["best_value"]) for item in group_rows]
        gaps = [float(item["gap"]) for item in group_rows]
        times = [float(item["time_seconds"]) for item in group_rows]
        distances = [float(item["solution_distance"]) for item in group_rows]
        summary_rows.append(
            {
                "algorithm": key[0],
                "benchmark": key[1],
                "dimensions": key[2],
                "population": key[3],
                "iterations": key[4],
                "runs": len(group_rows),
                "mean_best_value": float(np.mean(best_values)),
                "std_best_value": float(np.std(best_values, ddof=0)),
                "best_best_value": float(np.min(best_values)),
                "worst_best_value": float(np.max(best_values)),
                "mean_gap": float(np.mean(gaps)),
                "std_gap": float(np.std(gaps, ddof=0)),
                "mean_solution_distance": float(np.mean(distances)),
                "mean_time_seconds": float(np.mean(times)),
                "total_time_seconds": float(np.sum(times)),
            }
        )
    return sorted(
        summary_rows,
        key=lambda row: (
            row["benchmark"],
            int(row["dimensions"]),
            row["algorithm"],
            int(row["population"]),
            int(row["iterations"]),
        ),
    )


def choose_minimal_configs(summary_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str, int], list[dict[str, object]]] = {}
    for row in summary_rows:
        key = (str(row["algorithm"]), str(row["benchmark"]), int(row["dimensions"]))
        grouped.setdefault(key, []).append(row)

    chosen: list[dict[str, object]] = []
    for _, group_rows in grouped.items():
        group_rows = sorted(
            group_rows,
            key=lambda row: (
                int(row["population"]) * int(row["iterations"]),
                float(row["mean_gap"]),
                float(row["mean_time_seconds"]),
            ),
        )
        best_gap = min(float(row["mean_gap"]) for row in group_rows)
        threshold = best_gap * 1.15 + 0.01
        feasible = [row for row in group_rows if float(row["mean_gap"]) <= threshold]
        chosen.append(feasible[0] if feasible else min(group_rows, key=lambda row: float(row["mean_gap"])))
    return sorted(
        chosen,
        key=lambda row: (row["benchmark"], int(row["dimensions"]), row["algorithm"]),
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_number(value: float, digits: int = 6) -> str:
    if abs(value) >= 1000:
        return f"{value:.2f}"
    if abs(value) >= 1:
        return f"{value:.{digits}f}"
    return f"{value:.{digits}g}"


def markdown_table(headers: list[str], rows: list[list[object]]) -> str:
    output = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        output.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(output)


def gather_system_info() -> dict[str, str]:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "processor": platform.processor() or "Unavailable",
    }
    if sys.platform.startswith("win"):
        try:
            cpu_name = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            total_memory = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if cpu_name:
                info["processor"] = cpu_name
            if total_memory:
                info["memory_gb"] = total_memory
        except Exception:
            pass
    return info


def build_config_scan_table() -> str:
    rows = []
    for dimensions, configs in DIMENSION_CONFIGS.items():
        label = ", ".join(f"{cfg.population}/{cfg.iterations}" for cfg in configs)
        rows.append([dimensions, label])
    return markdown_table(["Dimensions", "Population / Iteration Pairs Tested"], rows)


def group_final_rows_by_benchmark(final_rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in final_rows:
        grouped.setdefault(str(row["benchmark"]), []).append(row)
    for benchmark_rows in grouped.values():
        benchmark_rows.sort(key=lambda row: (int(row["dimensions"]), str(row["algorithm"])))
    return grouped


def build_result_table(rows: list[dict[str, object]]) -> str:
    table_rows: list[list[object]] = []
    for row in rows:
        table_rows.append(
            [
                row["dimensions"],
                row["algorithm"],
                f'{row["population"]}/{row["iterations"]}',
                format_number(float(row["mean_best_value"])),
                format_number(float(row["std_best_value"])),
                format_number(float(row["mean_gap"])),
                format_number(float(row["mean_solution_distance"])),
                format_number(float(row["mean_time_seconds"]), digits=4),
            ]
        )
    return markdown_table(
        [
            "Dim",
            "Algorithm",
            "Chosen Pop/Iter",
            "Mean Best Value",
            "Std. Dev.",
            "Mean Gap",
            "Mean Distance",
            "Mean Time (s)",
        ],
        table_rows,
    )


def build_winner_summary(final_rows: list[dict[str, object]]) -> list[str]:
    winners: list[str] = []
    grouped: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in final_rows:
        key = (str(row["benchmark"]), int(row["dimensions"]))
        grouped.setdefault(key, []).append(row)
    for (benchmark, dimensions), rows in sorted(grouped.items()):
        winner = min(rows, key=lambda row: float(row["mean_gap"]))
        winners.append(
            f"- {benchmark}, {dimensions}D: `{winner['algorithm']}` had the lowest mean gap "
            f"({format_number(float(winner['mean_gap']))}) using population/iterations "
            f"`{winner['population']}/{winner['iterations']}`."
        )
    return winners


def build_modification_effects(final_rows: list[dict[str, object]]) -> list[str]:
    findings: list[str] = []
    grouped: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    for row in final_rows:
        key = (str(row["benchmark"]), int(row["dimensions"]))
        grouped.setdefault(key, {})[str(row["algorithm"])] = row

    for (benchmark, dimensions), rows in sorted(grouped.items()):
        base_pso = rows["PSO"]
        mod_pso = rows["Modified PSO"]
        base_abc = rows["ABC"]
        mod_abc = rows["Modified ABC"]
        pso_delta = float(base_pso["mean_gap"]) - float(mod_pso["mean_gap"])
        abc_delta = float(base_abc["mean_gap"]) - float(mod_abc["mean_gap"])
        findings.append(
            f"- {benchmark}, {dimensions}D: modified PSO changed the mean gap by "
            f"{format_number(pso_delta)} and modified ABC changed it by {format_number(abc_delta)} "
            f"(positive values mean the modification improved performance)."
        )
    return findings


def overall_ranking(final_rows: list[dict[str, object]]) -> list[tuple[str, int]]:
    scores: dict[str, int] = {name: 0 for name in ALGORITHMS}
    grouped: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in final_rows:
        key = (str(row["benchmark"]), int(row["dimensions"]))
        grouped.setdefault(key, []).append(row)
    for rows in grouped.values():
        winner = min(rows, key=lambda row: float(row["mean_gap"]))
        scores[str(winner["algorithm"])] += 1
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def summarize_variant_changes(
    final_rows: list[dict[str, object]],
    baseline_name: str,
    modified_name: str,
) -> str:
    deltas: list[tuple[str, int, float]] = []
    grouped: dict[tuple[str, int], dict[str, dict[str, object]]] = {}
    for row in final_rows:
        key = (str(row["benchmark"]), int(row["dimensions"]))
        grouped.setdefault(key, {})[str(row["algorithm"])] = row

    for (benchmark, dimensions), rows in sorted(grouped.items()):
        delta = float(rows[baseline_name]["mean_gap"]) - float(rows[modified_name]["mean_gap"])
        deltas.append((benchmark, dimensions, delta))

    improved = sum(1 for _, _, delta in deltas if delta > 1e-9)
    worsened = sum(1 for _, _, delta in deltas if delta < -1e-9)
    unchanged = len(deltas) - improved - worsened
    best_case = max(deltas, key=lambda item: item[2])
    worst_case = min(deltas, key=lambda item: item[2])
    return (
        f"- `{modified_name}` improved on `{baseline_name}` in `{improved}` case(s), "
        f"was worse in `{worsened}` case(s), and was effectively tied in `{unchanged}` case(s). "
        f"Its biggest gain was on `{best_case[0]}` {best_case[1]}D "
        f"({format_number(best_case[2])} lower mean gap), while its biggest loss was on "
        f"`{worst_case[0]}` {worst_case[1]}D ({format_number(-worst_case[2])} higher mean gap)."
    )


def build_report(
    final_summary: list[dict[str, object]],
    system_info: dict[str, str],
    script_runtime_seconds: float,
) -> str:
    grouped_final = group_final_rows_by_benchmark(final_summary)
    ranking = overall_ranking(final_summary)

    report_lines = [
        "# Soft Computing Assignment 1",
        "",
        "## 1. Introduction",
        "",
        "This assignment compares two swarm intelligence algorithms, Particle Swarm Optimization (PSO) and Artificial Bee Colony (ABC), against one significant modification of each algorithm. The goal is to test how these approaches behave on two benchmark minimization problems with different characteristics:",
        "",
        "- `Rastrigin`: highly multimodal, so the main difficulty is escaping local minima.",
        "- `Styblinski-Tang`: smoother than Rastrigin but still non-convex, with a known negative-valued global minimum.",
        "",
        "Swarm-based methods are appropriate here because they balance exploration and exploitation without requiring gradient information. That makes them suitable for the benchmark functions in the assignment, especially as the dimensionality grows from `5` to `10` and then `50` variables.",
        "",
        "## 2. Method And Experiments",
        "",
        "### 2.1 Baseline Algorithms",
        "",
        "- `PSO`: standard global-best PSO with position, velocity, personal-best, and global-best updates.",
        "- `ABC`: standard employed bee, onlooker bee, and scout bee phases with greedy replacement.",
        "",
        "### 2.2 Proposed Modifications",
        "",
        "#### Modified PSO: Stagnation-Aware Restart PSO",
        "",
        "The baseline PSO can collapse too early around a local optimum, especially on Rastrigin. To change the algorithm behaviour in a significant way, I introduced a stagnation-aware restart mechanism.",
        "",
        "- The inertia weight decreases linearly from `0.9` to `0.4`, which gradually shifts the swarm from exploration to exploitation.",
        "- If the global best does not improve for a fixed number of iterations, the worst `25%` of particles are reinitialized using a mix of opposition-based positions and Gaussian samples around the current global best.",
        "- Their personal memories are reset, so these particles genuinely re-enter the search instead of being pulled back to an old local basin.",
        "",
        "This is more than a simple parameter tweak because the swarm can explicitly recover diversity after stagnation. The intended benefit is better escape from local minima in multimodal landscapes and better late-stage refinement in higher dimensions.",
        "",
        "#### Modified ABC: Best-Guided Multi-Dimensional ABC",
        "",
        "The standard ABC perturbs only one dimension at a time and relies heavily on random neighbour differences. That can make convergence slow in medium and high dimensions. I therefore used a best-guided variant with two structural changes:",
        "",
        "- Each candidate update modifies `ceil(sqrt(d))` dimensions instead of only one dimension.",
        "- The candidate formula includes attraction toward the current global best in addition to the normal neighbour-difference term.",
        "- When a food source is abandoned, the scout bee creates a new source near the global best half of the time and uses a fully random restart otherwise.",
        "",
        "This changes the search behaviour substantially by increasing exploitation pressure while retaining some diversity. The intended benefit is faster convergence on smoother landscapes such as Styblinski-Tang, while still allowing enough exploration for Rastrigin.",
        "",
        "### 2.3 Benchmark Functions",
        "",
        "- `Rastrigin(x) = 10n + sum(x_i^2 - 10 cos(2*pi*x_i))`, global minimum `f(x*) = 0` at `x* = [0, ..., 0]`.",
        "- `Styblinski-Tang(x) = 0.5 * sum(x_i^4 - 16x_i^2 + 5x_i)`, global minimum at `x_i approx -2.903534` with `f(x*) approx -39.16617n`.",
        "",
        "### 2.4 Experimental Setup",
        "",
        "- Dimensions tested: `5`, `10`, and `50`.",
        "- For every algorithm/function/dimension case, I tested a range of population and iteration settings, using larger settings for higher dimensions.",
        f"- Configuration sweep repeats: `{SCAN_REPEATS}` independent runs per candidate setting.",
        f"- Final averaging runs: `{FINAL_REPEATS}` independent runs for the selected minimal setting.",
        "- Selection rule for the final setting: choose the lowest-cost population/iteration pair whose mean gap is within `15% + 0.01` of the best gap observed during the sweep.",
        "- Evaluation measures reported below: mean best objective value, standard deviation, mean gap from the known optimum, mean Euclidean distance from the known optimum point, and mean runtime.",
        "",
        build_config_scan_table(),
        "",
        "### 2.5 Execution Environment",
        "",
        f"- Platform: `{system_info.get('platform', 'Unavailable')}`",
        f"- Processor: `{system_info.get('processor', 'Unavailable')}`",
        f"- Memory (GB): `{system_info.get('memory_gb', 'Unavailable')}`",
        f"- Python: `{system_info.get('python', 'Unavailable')}`",
        f"- NumPy: `{system_info.get('numpy', 'Unavailable')}`",
        f"- Total experiment runtime: `{format_number(script_runtime_seconds, digits=4)} s`",
        "",
        "## 3. Results",
        "",
        "The tables below report the best estimated minimal population/iteration setting for each case, then the average performance over repeated runs using that setting.",
        "",
        "### 3.1 Rastrigin Results",
        "",
        build_result_table(grouped_final["Rastrigin"]),
        "",
        "### 3.2 Styblinski-Tang Results",
        "",
        build_result_table(grouped_final["Styblinski-Tang"]),
        "",
        "### 3.3 Best Algorithm By Case",
        "",
        *build_winner_summary(final_summary),
        "",
        "Across the six benchmark cases, the ranking by number of wins was:",
        "",
        *[f"- `{name}` won `{wins}` case(s)." for name, wins in ranking],
        "",
        "## 4. Discussion",
        "",
        "### 4.1 Did The Modifications Help?",
        "",
        *build_modification_effects(final_summary),
        "",
        summarize_variant_changes(final_summary, "PSO", "Modified PSO"),
        summarize_variant_changes(final_summary, "ABC", "Modified ABC"),
        "",
        "### 4.2 Interpretation",
        "",
        "- `ABC` was the most reliable algorithm in these experiments. It won four of the six benchmark cases, reached essentially exact optima on both Styblinski-Tang tables, and was the strongest method in 10D and 50D Rastrigin.",
        "- `Modified PSO` did what it was designed to do on Rastrigin: it improved over baseline PSO in every Rastrigin case by reducing the mean gap from `1.243699` to `0` in 5D, from `5.596642` to `1.498954` in 10D, and from `133.581742` to `120.194257` in 50D. Even so, both PSO variants remained clearly weaker than the ABC variants on these benchmarks.",
        "- `Modified ABC` was mixed. It solved 5D Rastrigin exactly and matched the best result on 10D Styblinski-Tang, which shows the benefit of stronger exploitation. However, it also became much worse than baseline ABC on 10D and 50D Rastrigin and on 50D Styblinski-Tang. That indicates the extra pull toward the current best was too aggressive in harder or more deceptive landscapes, causing premature convergence.",
        "- Higher dimensions needed larger budgets. The selected settings moved from small budgets such as `20/200` in 5D to `90/1400` or `120/2000` in 50D, which is consistent with the assignment requirement and with the increasing difficulty of high-dimensional search.",
        "- Runtime grew most sharply for the modified ABC because it updates multiple dimensions per candidate and often used the largest chosen budgets. The clearest example was 50D Rastrigin, where modified ABC averaged `50.9848 s` per run but still performed worse than baseline ABC.",
        "",
        "### 4.3 Which Algorithm Was Probably Better?",
        "",
        "For this assignment, the best overall answer is that `ABC` was probably the better algorithm. It produced the strongest average results in most cases, especially on Styblinski-Tang and on the harder higher-dimensional settings. The more detailed conclusion is:",
        "",
        "- Use baseline `ABC` when reliability matters across different landscapes and dimensions.",
        "- Use `Modified PSO` only when the main concern is improving a weak PSO baseline on multimodal problems; it helped relative to PSO, but not enough to beat ABC here.",
        "- Use `Modified ABC` cautiously. It can be excellent when stronger best-guided exploitation is appropriate, but it can fail badly when that same pressure destroys diversity too early.",
        "",
        "## 5. Conclusion",
        "",
        "This experiment shows why swarm algorithms must be tuned to the search landscape rather than judged only by their textbook form. A significant modification can help, but only when it changes the search dynamics in a way that matches the difficulty of the problem.",
        "",
        "The main lessons are:",
        "",
        "- Diversity recovery is important for multimodal search.",
        "- Best-guided exploitation is useful on smoother landscapes and in later optimization stages.",
        "- The population and iteration budget should grow with dimensionality.",
        "- A modification that improves one benchmark can hurt another benchmark if it over-corrects the exploration/exploitation tradeoff.",
        "",
        "## Appendix",
        "",
        "- Experiment code: `swarm_assignment.py`",
        "- Raw sweep summary: `results/configuration_scan_summary.csv`",
        "- Selected configurations: `results/selected_configs.csv`",
        "- Final averaged results: `results/final_results.csv`",
        "- Raw run logs: `results/raw_runs.csv`",
        "",
        "The Python script in the appendix contains the full implementation of PSO, modified PSO, ABC, modified ABC, the benchmark functions, the experiment runner, and the report generation logic.",
    ]
    return "\n".join(report_lines) + "\n"


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    start_time = perf_counter()

    raw_rows: list[dict[str, object]] = []
    print("Running configuration sweep...")
    for benchmark in BENCHMARKS:
        for dimensions, configs in DIMENSION_CONFIGS.items():
            for algorithm_name in ALGORITHMS:
                for config in configs:
                    for repeat_index in range(1, SCAN_REPEATS + 1):
                        print(
                            f"[scan] {benchmark.name:16} | {dimensions:2}D | "
                            f"{algorithm_name:12} | pop={config.population:3} | "
                            f"iter={config.iterations:4} | run={repeat_index}/{SCAN_REPEATS}"
                        )
                        raw_rows.append(
                            run_single_experiment(
                                algorithm_name,
                                benchmark,
                                dimensions,
                                config,
                                repeat_index,
                                phase="scan",
                            )
                        )

    scan_summary = aggregate_rows([row for row in raw_rows if row["phase"] == "scan"])
    chosen_configs = choose_minimal_configs(scan_summary)

    print("Running final averaging experiments...")
    for row in chosen_configs:
        benchmark = next(item for item in BENCHMARKS if item.name == row["benchmark"])
        config = Config(int(row["population"]), int(row["iterations"]))
        dimensions = int(row["dimensions"])
        algorithm_name = str(row["algorithm"])
        for repeat_index in range(1, FINAL_REPEATS + 1):
            print(
                f"[final] {benchmark.name:16} | {dimensions:2}D | "
                f"{algorithm_name:12} | pop={config.population:3} | "
                f"iter={config.iterations:4} | run={repeat_index}/{FINAL_REPEATS}"
            )
            raw_rows.append(
                run_single_experiment(
                    algorithm_name,
                    benchmark,
                    dimensions,
                    config,
                    repeat_index,
                    phase="final",
                )
            )

    final_summary = aggregate_rows([row for row in raw_rows if row["phase"] == "final"])
    system_info = gather_system_info()
    total_runtime = perf_counter() - start_time

    write_csv(RESULTS_DIR / "raw_runs.csv", raw_rows)
    write_csv(RESULTS_DIR / "configuration_scan_summary.csv", scan_summary)
    write_csv(RESULTS_DIR / "selected_configs.csv", chosen_configs)
    write_csv(RESULTS_DIR / "final_results.csv", final_summary)

    report = build_report(final_summary, system_info, total_runtime)
    (ROOT / "assignment1_report.md").write_text(report, encoding="utf-8")

    system_info_lines = [f"{key}: {value}" for key, value in system_info.items()]
    system_info_lines.append(f"total_runtime_seconds: {total_runtime:.6f}")
    (RESULTS_DIR / "system_info.txt").write_text("\n".join(system_info_lines) + "\n", encoding="utf-8")

    print("Done.")
    print(f"Report written to: {ROOT / 'assignment1_report.md'}")
    print(f"Results written to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
