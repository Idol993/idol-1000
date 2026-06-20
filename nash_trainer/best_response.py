import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from .game import GameModel
from .nash_searcher import NashEquilibriumSearcher


class BestResponseIterator:
    def __init__(
        self,
        game: GameModel,
        nash_searcher: NashEquilibriumSearcher,
        step_size: float = 1e-3,
        damping: float = 0.1,
        async_mode: bool = False,
    ):
        self.game = game
        self.nash_searcher = nash_searcher
        self.step_size = step_size
        self.damping = damping
        self.async_mode = async_mode
        self._snapshots: Dict[str, Dict[str, torch.Tensor]] = {}

    def _snapshot_all(self) -> None:
        for name in self.game.agent_order:
            self._snapshots[name] = self.game.agents[name].snapshot_params()

    def _restore_agent(self, name: str) -> None:
        if name in self._snapshots:
            self.game.agents[name].restore_params(self._snapshots[name])

    def compute_best_response_step(
        self,
        agent_name: str,
        batch: Dict[str, torch.Tensor],
        gradients: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        best_response = self.nash_searcher.decomposer.compute_best_response_map(
            agent_name, batch, gradients
        )
        current_params = self.game.agents[agent_name].get_flat_params()
        return current_params - self.step_size * best_response

    def synchronous_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        self._snapshot_all()
        gradients = self.game.compute_coupled_gradients(batch)

        new_params: Dict[str, torch.Tensor] = {}
        for name in self.game.agent_order:
            new_params[name] = self.compute_best_response_step(
                name, batch, gradients
            )

        for name in self.game.agent_order:
            agent = self.game.agents[name]
            agent.set_flat_params(new_params[name])

        return new_params

    def asynchronous_step(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        self._snapshot_all()
        new_params: Dict[str, torch.Tensor] = {}

        for name in self.game.agent_order:
            self._restore_agent(name)
            gradients = self.game.compute_coupled_gradients(batch)
            new_params[name] = self.compute_best_response_step(
                name, batch, gradients
            )
            self.game.agents[name].set_flat_params(new_params[name])

        return new_params

    def step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.async_mode:
            return self.asynchronous_step(batch)
        return self.synchronous_step(batch)


class DistributedBestResponse:
    def __init__(
        self,
        game: GameModel,
        nash_searcher: NashEquilibriumSearcher,
        max_iterations: int = 1000,
        convergence_tol: float = 1e-6,
        step_size: float = 1e-3,
        step_size_decay: float = 0.999,
        min_step_size: float = 1e-6,
        extrapolation_factor: float = 0.1,
        async_mode: bool = False,
    ):
        self.game = game
        self.nash_searcher = nash_searcher
        self.max_iterations = max_iterations
        self.convergence_tol = convergence_tol
        self.current_step_size = step_size
        self.step_size_decay = step_size_decay
        self.min_step_size = min_step_size
        self.extrapolation_factor = extrapolation_factor

        self.iterator = BestResponseIterator(
            game, nash_searcher, step_size=step_size, async_mode=async_mode
        )

        self._iteration_count = 0
        self._convergence_history: List[Dict[str, float]] = []
        self._equilibrium_snapshots: List[Dict[str, Dict[str, torch.Tensor]]] = []

    def _check_convergence(
        self,
        old_params: Dict[str, torch.Tensor],
        new_params: Dict[str, torch.Tensor],
    ) -> Tuple[bool, float]:
        total_change = 0.0
        for name in self.game.agent_order:
            change = torch.norm(new_params[name] - old_params[name]).item()
            total_change += change
        avg_change = total_change / self.game.num_agents()
        return avg_change < self.convergence_tol, avg_change

    def _save_equilibrium(self) -> None:
        snapshot = {}
        for name in self.game.agent_order:
            snapshot[name] = self.game.agents[name].snapshot_params()
        self._equilibrium_snapshots.append(snapshot)

    def run(
        self,
        batch: Dict[str, torch.Tensor],
        callback: Optional[callable] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        self._iteration_count = 0
        self._convergence_history = []

        old_params = {
            name: self.game.agents[name].get_flat_params().clone()
            for name in self.game.agent_order
        }

        for iteration in range(self.max_iterations):
            new_params = self.iterator.step(batch)

            converged, avg_change = self._check_convergence(old_params, new_params)
            self._convergence_history.append(
                {"iteration": iteration, "avg_change": avg_change}
            )

            if callback is not None:
                callback(iteration, avg_change)

            if converged:
                self._save_equilibrium()
                break

            old_params = {k: v.clone() for k, v in new_params.items()}
            self.current_step_size = max(
                self.min_step_size,
                self.current_step_size * self.step_size_decay,
            )
            self.iterator.step_size = self.current_step_size
            self._iteration_count += 1

        if not converged:
            self._save_equilibrium()

        gaps = self.nash_searcher.compute_nash_gap(batch)
        return {"gaps": gaps, "snapshots": self._equilibrium_snapshots[-1] if self._equilibrium_snapshots else {}}

    def run_multiple_starts(
        self,
        batch: Dict[str, torch.Tensor],
        num_starts: int = 3,
        perturbation_scale: float = 0.01,
    ) -> List[Dict[str, Dict[str, torch.Tensor]]]:
        results = []

        initial_snapshot = {}
        for name in self.game.agent_order:
            initial_snapshot[name] = self.game.agents[name].snapshot_params()

        for start_idx in range(num_starts):
            if start_idx > 0:
                for name in self.game.agent_order:
                    agent = self.game.agents[name]
                    for p in agent.module.parameters():
                        p.data.add_(
                            torch.randn_like(p) * perturbation_scale
                        )

            result = self.run(batch)
            results.append(result)

            if start_idx < num_starts - 1:
                for name in self.game.agent_order:
                    self.game.agents[name].restore_params(initial_snapshot[name])

        return results

    @property
    def convergence_history(self) -> List[Dict[str, float]]:
        return self._convergence_history

    @property
    def equilibrium_snapshots(self) -> List[Dict[str, Dict[str, torch.Tensor]]]:
        return self._equilibrium_snapshots
