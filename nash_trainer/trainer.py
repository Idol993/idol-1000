import torch
import torch.nn as nn
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass
import logging

from .game import GameModel, ModuleAgent
from .nash_searcher import NashEquilibriumSearcher, ImplicitFunctionDecomposer
from .best_response import DistributedBestResponse
from .pareto import ParetoFrontTracker, EquilibriumPoint
from .meta_controller import MetaController
from .transition import SmoothTransitionScheduler

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    num_epochs: int = 100
    steps_per_epoch: int = 10
    ne_tolerance: float = 1e-5
    max_ne_iterations: int = 50
    br_step_size: float = 1e-3
    br_step_size_decay: float = 0.999
    br_min_step_size: float = 1e-6
    br_max_iterations: int = 100
    br_convergence_tol: float = 1e-6
    num_perturbation_starts: int = 3
    perturbation_scale: float = 0.01
    transition_steps: int = 20
    transition_schedule: str = "smootherstep"
    val_check_interval: int = 5
    equilibrium_switch_threshold: float = 0.01
    coupling_strength: float = 1.0
    balance_weight: float = 0.5
    logging_interval: int = 1


class NashGameTrainer:
    def __init__(
        self,
        agents: List[ModuleAgent],
        global_loss_fn: Optional[Callable] = None,
        config: Optional[TrainerConfig] = None,
    ):
        self.config = config or TrainerConfig()

        self.game = GameModel(
            agents=agents,
            global_loss_fn=global_loss_fn,
            coupling_strength=self.config.coupling_strength,
        )

        self.nash_searcher = NashEquilibriumSearcher(
            game=self.game,
            ne_tolerance=self.config.ne_tolerance,
            max_ne_iter=self.config.max_ne_iterations,
        )

        self.best_response = DistributedBestResponse(
            game=self.game,
            nash_searcher=self.nash_searcher,
            max_iterations=self.config.br_max_iterations,
            convergence_tol=self.config.br_convergence_tol,
            step_size=self.config.br_step_size,
            step_size_decay=self.config.br_step_size_decay,
            min_step_size=self.config.br_min_step_size,
        )

        self.pareto_tracker = ParetoFrontTracker(game=self.game)

        self.meta_controller = MetaController(
            game=self.game,
            pareto_tracker=self.pareto_tracker,
            transition_length=self.config.transition_steps,
            balance_weight=self.config.balance_weight,
        )

        self.transition_scheduler = SmoothTransitionScheduler(
            num_transition_steps=self.config.transition_steps,
            schedule_type=self.config.transition_schedule,
        )

        self._epoch = 0
        self._step = 0
        self._history: List[Dict] = []
        self._current_equilibrium_idx: Optional[int] = None
        self._previous_val_loss: Optional[float] = None

    def train_epoch(
        self,
        train_batch: Dict[str, torch.Tensor],
        val_batch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, float]:
        epoch_metrics: Dict[str, float] = {}

        for step in range(self.config.steps_per_epoch):
            if self.transition_scheduler.is_active:
                interpolated_params, alpha = self.transition_scheduler.step()
                for name in self.game.agent_order:
                    self.game.agents[name].restore_params(interpolated_params[name])

            br_results = self.best_response.run(train_batch)

            is_ne, gaps = self.nash_searcher.is_nash_equilibrium(train_batch)

            if is_ne:
                losses = self.game.compute_all_losses(train_batch)
                loss_values = {
                    name: losses[name].item() for name in self.game.agent_order
                }

                params = {
                    name: self.game.agents[name].snapshot_params()
                    for name in self.game.agent_order
                }

                eq_idx = self.pareto_tracker.add_equilibrium(
                    params=params,
                    losses=loss_values,
                    nash_gaps=gaps,
                )

                if self._current_equilibrium_idx is None:
                    self._current_equilibrium_idx = eq_idx
                    self.meta_controller._current_equilibrium_idx = eq_idx

            self._step += 1

        losses = self.game.compute_all_losses(train_batch)
        for name in self.game.agent_order:
            epoch_metrics[f"train_loss/{name}"] = losses[name].item()

        is_ne, gaps = self.nash_searcher.is_nash_equilibrium(train_batch)
        for name in self.game.agent_order:
            epoch_metrics[f"nash_gap/{name}"] = gaps[name]

        if val_batch is not None and (
            self._epoch % self.config.val_check_interval == 0
        ):
            val_metrics = self._validate_and_select(val_batch)
            epoch_metrics.update(val_metrics)

        self._epoch += 1
        self._history.append(epoch_metrics)

        return epoch_metrics

    def _validate_and_select(
        self, val_batch: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        val_losses = self.game.compute_all_losses(val_batch)
        val_error = {
            name: val_losses[name].item() for name in self.game.agent_order
        }

        metrics = {f"val_loss/{name}": val_error[name] for name in val_error}

        front = self.pareto_tracker.get_pareto_front()
        if len(front) > 1:
            selected_idx = self.meta_controller.select_equilibrium(val_error)

            if selected_idx != self._current_equilibrium_idx:
                source_eq = self.pareto_tracker.equilibria[
                    self._current_equilibrium_idx
                ]
                target_eq = self.pareto_tracker.equilibria[selected_idx]

                self.transition_scheduler.initiate(
                    source_params=source_eq.params,
                    target_params=target_eq.params,
                )

                self._current_equilibrium_idx = selected_idx

                metrics["equilibrium_switched"] = 1.0
                metrics["new_equilibrium_idx"] = float(selected_idx)
            else:
                metrics["equilibrium_switched"] = 0.0

            self.meta_controller.record_observation(
                self._current_equilibrium_idx, val_error
            )

        metrics["pareto_front_size"] = float(len(front))
        metrics["num_equilibria"] = float(self.pareto_tracker.num_equilibria)

        if len(front) > 0:
            metrics["hypervolume"] = self.pareto_tracker.compute_hypervolume()

        return metrics

    def train(
        self,
        train_data: Callable[[], Dict[str, torch.Tensor]],
        val_data: Optional[Callable[[], Dict[str, torch.Tensor]]] = None,
        callbacks: Optional[List[Callable]] = None,
    ) -> List[Dict]:
        for epoch in range(self.config.num_epochs):
            train_batch = train_data()
            val_batch = val_data() if val_data is not None else None

            metrics = self.train_epoch(train_batch, val_batch)

            if callbacks is not None:
                for cb in callbacks:
                    cb(self, epoch, metrics)

            if (
                epoch % self.config.logging_interval == 0
            ):
                logger.info(
                    f"Epoch {epoch}: "
                    + ", ".join(f"{k}={v:.6f}" for k, v in metrics.items())
                )

        return self._history

    def search_multiple_equilibria(
        self,
        train_batch: Dict[str, torch.Tensor],
        num_starts: Optional[int] = None,
    ) -> List[int]:
        n_starts = num_starts or self.config.num_perturbation_starts
        results = self.best_response.run_multiple_starts(
            train_batch,
            num_starts=n_starts,
            perturbation_scale=self.config.perturbation_scale,
        )

        equilibrium_indices = []
        for result in results:
            if "gaps" in result:
                losses = self.game.compute_all_losses(train_batch)
                loss_values = {
                    name: losses[name].item() for name in self.game.agent_order
                }
                params = {
                    name: self.game.agents[name].snapshot_params()
                    for name in self.game.agent_order
                }
                eq_idx = self.pareto_tracker.add_equilibrium(
                    params=params,
                    losses=loss_values,
                    nash_gaps=result["gaps"],
                )
                equilibrium_indices.append(eq_idx)

        return equilibrium_indices

    def get_pareto_front(self) -> List[EquilibriumPoint]:
        return self.pareto_tracker.get_pareto_front()

    def get_current_equilibrium(self) -> Optional[EquilibriumPoint]:
        if self._current_equilibrium_idx is not None:
            return self.pareto_tracker.equilibria[
                self._current_equilibrium_idx
            ]
        return None

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def history(self) -> List[Dict]:
        return self._history
