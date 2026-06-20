import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from scipy.stats import norm
from scipy.optimize import minimize
import warnings

from .game import GameModel
from .pareto import ParetoFrontTracker, EquilibriumPoint


@dataclass
class BOObservation:
    params_vector: np.ndarray
    objectives: np.ndarray
    val_error: float
    acquisition_value: float = 0.0


class GaussianProcessSurrogate:
    def __init__(
        self,
        input_dim: int,
        num_objectives: int,
        length_scale: float = 1.0,
        noise_variance: float = 1e-4,
    ):
        self.input_dim = input_dim
        self.num_objectives = num_objectives
        self.length_scale = length_scale
        self.noise_variance = noise_variance
        self._X: Optional[np.ndarray] = None
        self._Y: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None
        self._L: Optional[np.ndarray] = None

    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        sq_dist = (
            np.sum(X1 ** 2, axis=1, keepdims=True)
            + np.sum(X2 ** 2, axis=1, keepdims=True).T
            - 2 * X1 @ X2.T
        )
        return np.exp(-0.5 * sq_dist / (self.length_scale ** 2))

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self._X = X.copy()
        self._Y = Y.copy()

        K = self._rbf_kernel(X, X) + self.noise_variance * np.eye(len(X))

        try:
            self._L = np.linalg.cholesky(K)
            self._alpha = np.linalg.solve(
                self._L.T, np.linalg.solve(self._L, Y)
            )
        except np.linalg.LinAlgError:
            K += 1e-3 * np.eye(len(X))
            self._L = np.linalg.cholesky(K)
            self._alpha = np.linalg.solve(
                self._L.T, np.linalg.solve(self._L, Y)
            )

    def predict(self, X_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self._X is None:
            raise RuntimeError("GP not fitted yet")

        K_star = self._rbf_kernel(X_new, self._X)
        K_ss = self._rbf_kernel(X_new, X_new)

        mu = K_star @ self._alpha

        v = np.linalg.solve(self._L, K_star.T)
        var = np.diag(K_ss - v.T @ v)
        var = np.maximum(var, 1e-8)

        return mu, var

    @property
    def is_fitted(self) -> bool:
        return self._X is not None


class ExpectedHyperVolumeImprovement:
    def __init__(
        self,
        gp: GaussianProcessSurrogate,
        reference_point: np.ndarray,
        num_mc_samples: int = 1000,
    ):
        self.gp = gp
        self.reference_point = reference_point
        self.num_mc_samples = num_mc_samples

    def compute(self, X: np.ndarray) -> np.ndarray:
        if X.ndim == 1:
            X = X.reshape(1, -1)

        mu, var = self.gp.predict(X)
        std = np.sqrt(var)

        if not self.gp.is_fitted:
            return np.zeros(len(X))

        current_pareto_losses = self.gp._Y

        eHVI = np.zeros(len(X))
        for i in range(len(X)):
            samples = np.random.randn(self.num_mc_samples, self.gp.num_objectives)
            samples = mu[i] + std[i] * samples

            improvements = np.maximum(self.reference_point - samples, 0)

            dominated = np.ones(self.num_mc_samples, dtype=bool)
            for j in range(self.gp.num_objectives):
                dominated &= samples[:, j] < self.reference_point[j]

            for existing in current_pareto_losses:
                for k in range(self.num_mc_samples):
                    if dominated[k]:
                        if np.any(samples[k] >= existing):
                            dominated[k] = False

            hv_improvements = np.sum(improvements, axis=1) * dominated
            eHVI[i] = np.mean(hv_improvements)

        return eHVI


class MetaController:
    def __init__(
        self,
        game: GameModel,
        pareto_tracker: ParetoFrontTracker,
        bo_num_restarts: int = 5,
        bo_length_scale: float = 1.0,
        transition_length: int = 10,
        balance_weight: float = 0.5,
    ):
        self.game = game
        self.pareto_tracker = pareto_tracker
        self.bo_num_restarts = bo_num_restarts
        self.transition_length = transition_length
        self.balance_weight = balance_weight

        self._observations: List[BOObservation] = []
        self._current_equilibrium_idx: Optional[int] = None
        self._target_equilibrium_idx: Optional[int] = None
        self._transition_progress: float = 0.0
        self._in_transition: bool = False
        self._transition_start_params: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        self._transition_end_params: Optional[Dict[str, Dict[str, torch.Tensor]]] = None

        loss_keys = self.game.agent_order
        self._surrogate = GaussianProcessSurrogate(
            input_dim=len(loss_keys),
            num_objectives=len(loss_keys),
            length_scale=bo_length_scale,
        )

        self._ref_point: Optional[np.ndarray] = None
        self._acquisition: Optional[ExpectedHyperVolumeImprovement] = None

    def _equilibrium_to_vector(self, eq: EquilibriumPoint) -> np.ndarray:
        return np.array([eq.losses[name] for name in self.game.agent_order])

    def _select_equilibrium_via_bo(
        self,
        val_errors: Dict[str, float],
    ) -> int:
        front = self.pareto_tracker.get_pareto_front()
        if len(front) == 0:
            return 0
        if len(front) == 1:
            return self.pareto_tracker.get_pareto_optimal_indices()[0]

        X_list = []
        Y_list = []
        for obs in self._observations:
            X_list.append(obs.params_vector)
            Y_list.append(obs.objectives)

        current_losses = np.array(
            [front[i].losses[name] for i in range(len(front)) for name in self.game.agent_order]
        ).reshape(len(front), -1)

        for i, eq in enumerate(front):
            vec = self._equilibrium_to_vector(eq)
            X_list.append(vec)
            Y_list.append(vec)

        if len(X_list) < 2:
            return self.pareto_tracker.get_pareto_optimal_indices()[0]

        X = np.array(X_list)
        Y = np.array(Y_list)

        X_mean = X.mean(axis=0)
        X_std = X.std(axis=0) + 1e-8
        X_norm = (X - X_mean) / X_std
        Y_mean = Y.mean(axis=0)
        Y_std = Y.std(axis=0) + 1e-8
        Y_norm = (Y - Y_mean) / Y_std

        self._surrogate.fit(X_norm, Y_norm)

        if self._ref_point is None:
            self._ref_point = np.max(Y_norm, axis=0) + 0.1
        self._acquisition = ExpectedHyperVolumeImprovement(
            self._surrogate, self._ref_point
        )

        best_idx = 0
        best_score = float("-inf")

        for i, eq in enumerate(front):
            vec = self._equilibrium_to_vector(eq)
            vec_norm = (vec - X_mean) / X_std

            acq_val = self._acquisition.compute(vec_norm.reshape(1, -1))[0]

            total_val_error = sum(val_errors.values())

            competition_score = -np.std(list(eq.losses.values()))
            cooperation_score = -np.mean(list(eq.losses.values()))
            balance_score = (
                self.balance_weight * competition_score
                + (1 - self.balance_weight) * cooperation_score
            )

            score = acq_val + balance_score - total_val_error * 0.01

            stability_bonus = -eq.stability * 0.1
            score += stability_bonus

            if score > best_score:
                best_score = score
                best_idx = i

        pareto_indices = self.pareto_tracker.get_pareto_optimal_indices()
        return pareto_indices[best_idx] if best_idx < len(pareto_indices) else pareto_indices[0]

    def record_observation(
        self,
        equilibrium_idx: int,
        val_errors: Dict[str, float],
    ) -> None:
        eq = self.pareto_tracker.equilibria[equilibrium_idx]
        params_vec = self._equilibrium_to_vector(eq)
        objectives = params_vec.copy()

        obs = BOObservation(
            params_vector=params_vec,
            objectives=objectives,
            val_error=sum(val_errors.values()),
        )
        self._observations.append(obs)

    def select_equilibrium(
        self,
        val_errors: Dict[str, float],
        force_switch: bool = False,
    ) -> int:
        selected_idx = self._select_equilibrium_via_bo(val_errors)

        if (
            self._current_equilibrium_idx is not None
            and selected_idx != self._current_equilibrium_idx
            and not force_switch
        ):
            current_eq = self.pareto_tracker.equilibria[self._current_equilibrium_idx]
            selected_eq = self.pareto_tracker.equilibria[selected_idx]

            current_val = sum(val_errors.values())
            improvement = current_eq.stability - selected_eq.stability

            if improvement < 0.01:
                return self._current_equilibrium_idx

        if (
            self._current_equilibrium_idx is not None
            and selected_idx != self._current_equilibrium_idx
        ):
            self._initiate_transition(selected_idx)

        self._current_equilibrium_idx = selected_idx
        return selected_idx

    def _initiate_transition(self, target_idx: int) -> None:
        self._target_equilibrium_idx = target_idx
        self._transition_progress = 0.0
        self._in_transition = True

        self._transition_start_params = {}
        self._transition_end_params = {}

        current_eq = self.pareto_tracker.equilibria[self._current_equilibrium_idx]
        target_eq = self.pareto_tracker.equilibria[target_idx]

        for name in self.game.agent_order:
            self._transition_start_params[name] = current_eq.params[name]
            self._transition_end_params[name] = target_eq.params[name]

    def get_transition_params(self) -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
        if not self._in_transition:
            return None

        alpha = self._smooth_interpolation(self._transition_progress)

        interpolated: Dict[str, Dict[str, torch.Tensor]] = {}
        for name in self.game.agent_order:
            interpolated[name] = {}
            for pname in self._transition_start_params[name]:
                start_p = self._transition_start_params[name][pname]
                end_p = self._transition_end_params[name][pname]
                interpolated[name][pname] = (
                    (1 - alpha) * start_p + alpha * end_p
                )

        return interpolated

    def _smooth_interpolation(self, t: float) -> float:
        t = max(0.0, min(1.0, t))
        return t * t * (3 - 2 * t)

    def advance_transition(self) -> bool:
        if not self._in_transition:
            return True

        self._transition_progress += 1.0 / self.transition_length

        if self._transition_progress >= 1.0:
            self._transition_progress = 1.0
            self._in_transition = False
            return True

        return False

    def apply_transition(self) -> None:
        params = self.get_transition_params()
        if params is not None:
            for name in self.game.agent_order:
                self.game.agents[name].restore_params(params[name])

    @property
    def is_transitioning(self) -> bool:
        return self._in_transition

    @property
    def transition_progress(self) -> float:
        return self._transition_progress

    @property
    def current_equilibrium(self) -> Optional[int]:
        return self._current_equilibrium_idx
