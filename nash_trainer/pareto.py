import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from .game import GameModel


@dataclass
class EquilibriumPoint:
    params: Dict[str, Dict[str, torch.Tensor]]
    losses: Dict[str, float]
    nash_gaps: Dict[str, float]
    stability: float = 0.0
    dominated: bool = False


class ParetoFrontTracker:
    def __init__(
        self,
        game: GameModel,
        crowding_distance_quantile: float = 0.5,
        min_front_size: int = 2,
    ):
        self.game = game
        self.crowding_distance_quantile = crowding_distance_quantile
        self.min_front_size = min_front_size
        self._equilibria: List[EquilibriumPoint] = []
        self._pareto_front_indices: List[int] = []
        self._dominance_matrix: Optional[np.ndarray] = None

    def add_equilibrium(
        self,
        params: Dict[str, Dict[str, torch.Tensor]],
        losses: Dict[str, float],
        nash_gaps: Dict[str, float],
    ) -> int:
        stability = sum(nash_gaps.values()) / len(nash_gaps) if nash_gaps else float("inf")
        eq = EquilibriumPoint(
            params=params,
            losses=losses,
            nash_gaps=nash_gaps,
            stability=stability,
        )
        self._equilibria.append(eq)
        idx = len(self._equilibria) - 1
        self._update_pareto_front()
        return idx

    def _dominates(self, losses_a: Dict[str, float], losses_b: Dict[str, float]) -> bool:
        at_least_one_strictly_better = False
        for key in losses_a:
            if key not in losses_b:
                continue
            if losses_a[key] > losses_b[key]:
                return False
            if losses_a[key] < losses_b[key]:
                at_least_one_strictly_better = True
        return at_least_one_strictly_better

    def _compute_dominance_matrix(self) -> np.ndarray:
        n = len(self._equilibria)
        if n == 0:
            return np.array([]).reshape(0, 0)

        dom_matrix = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j:
                    dom_matrix[i, j] = self._dominates(
                        self._equilibria[i].losses,
                        self._equilibria[j].losses,
                    )
        return dom_matrix

    def _update_pareto_front(self) -> None:
        n = len(self._equilibria)
        if n == 0:
            self._pareto_front_indices = []
            self._dominance_matrix = None
            return

        self._dominance_matrix = self._compute_dominance_matrix()

        dominated_by_any = np.zeros(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if self._dominance_matrix[j, i]:
                    dominated_by_any[i] = True
                    break

        for i in range(n):
            self._equilibria[i].dominated = bool(dominated_by_any[i])

        self._pareto_front_indices = [
            i for i in range(n) if not dominated_by_any[i]
        ]

        if len(self._pareto_front_indices) >= self.min_front_size:
            self._compute_crowding_distances()

    def _compute_crowding_distances(self) -> None:
        front = self._pareto_front_indices
        n_front = len(front)
        if n_front < 2:
            return

        loss_keys = list(self._equilibria[front[0]].losses.keys())
        crowding_distances = {i: 0.0 for i in front}

        for key in loss_keys:
            sorted_front = sorted(
                front, key=lambda i: self._equilibria[i].losses[key]
            )

            crowding_distances[sorted_front[0]] = float("inf")
            crowding_distances[sorted_front[-1]] = float("inf")

            loss_range = (
                self._equilibria[sorted_front[-1]].losses[key]
                - self._equilibria[sorted_front[0]].losses[key]
            )
            if abs(loss_range) < 1e-12:
                continue

            for k in range(1, n_front - 1):
                prev_loss = self._equilibria[sorted_front[k - 1]].losses[key]
                next_loss = self._equilibria[sorted_front[k + 1]].losses[key]
                crowding_distances[sorted_front[k]] += (
                    (next_loss - prev_loss) / loss_range
                )

        for i in front:
            self._equilibria[i].crowding_distance = crowding_distances[i]

    def get_pareto_front(self) -> List[EquilibriumPoint]:
        return [self._equilibria[i] for i in self._pareto_front_indices]

    def get_pareto_optimal_indices(self) -> List[int]:
        return list(self._pareto_front_indices)

    def compute_hypervolume(
        self,
        reference_point: Optional[Dict[str, float]] = None,
    ) -> float:
        front = self.get_pareto_front()
        if len(front) < 2:
            return 0.0

        loss_keys = sorted(front[0].losses.keys())
        if reference_point is None:
            reference_point = {}
            for key in loss_keys:
                max_val = max(eq.losses[key] for eq in front)
                reference_point[key] = max_val * 1.1 + 0.1

        if len(loss_keys) == 2:
            return self._hypervolume_2d(front, loss_keys, reference_point)

        return self._hypervolume_mc(front, loss_keys, reference_point)

    def _hypervolume_2d(
        self,
        front: List[EquilibriumPoint],
        keys: List[str],
        ref: Dict[str, float],
    ) -> float:
        sorted_front = sorted(front, key=lambda eq: eq.losses[keys[0]])
        hv = 0.0
        prev_y = ref[keys[1]]
        for eq in sorted_front:
            y = eq.losses[keys[1]]
            x = ref[keys[0]] - eq.losses[keys[0]]
            hv += x * (prev_y - y)
            prev_y = y
        return hv

    def _hypervolume_mc(
        self,
        front: List[EquilibriumPoint],
        keys: List[str],
        ref: Dict[str, float],
        num_samples: int = 10000,
    ) -> float:
        min_vals = {k: min(eq.losses[k] for eq in front) for k in keys}
        samples = np.random.uniform(
            [min_vals[k] for k in keys],
            [ref[k] for k in keys],
            size=(num_samples, len(keys)),
        )

        dominated_count = 0
        for s in samples:
            sample_losses = {keys[i]: s[i] for i in range(len(keys))}
            for eq in front:
                if all(eq.losses[k] <= sample_losses[k] for k in keys):
                    dominated_count += 1
                    break

        volume = np.prod([ref[k] - min_vals[k] for k in keys])
        return volume * dominated_count / num_samples

    def suggest_next_perturbation_direction(
        self,
    ) -> Optional[Dict[str, torch.Tensor]]:
        if len(self._pareto_front_indices) < 2:
            return None

        front = self.get_pareto_front()
        if len(front) < 2:
            return None

        loss_keys = sorted(front[0].losses.keys())
        mid_idx = len(front) // 2
        target = front[mid_idx]

        direction: Dict[str, torch.Tensor] = {}
        for name in target.params:
            direction[name] = {}
            for pname, ptensor in target.params[name].items():
                direction[name][pname] = torch.randn_like(ptensor) * 0.01

        return direction

    @property
    def num_equilibria(self) -> int:
        return len(self._equilibria)

    @property
    def equilibria(self) -> List[EquilibriumPoint]:
        return self._equilibria
