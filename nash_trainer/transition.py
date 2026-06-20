import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


class SmoothTransitionScheduler:
    def __init__(
        self,
        num_transition_steps: int = 20,
        schedule_type: str = "smoothstep",
        warmup_fraction: float = 0.2,
        cooldown_fraction: float = 0.2,
        max_interpolation_rate: float = 0.1,
    ):
        self.num_transition_steps = num_transition_steps
        self.schedule_type = schedule_type
        self.warmup_fraction = warmup_fraction
        self.cooldown_fraction = cooldown_fraction
        self.max_interpolation_rate = max_interpolation_rate

        self._current_step = 0
        self._is_active = False
        self._source_params: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        self._target_params: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
        self._loss_history: List[Tuple[int, float]] = []

    def smoothstep(self, t: float) -> float:
        t = max(0.0, min(1.0, t))
        return t * t * (3 - 2 * t)

    def smootherstep(self, t: float) -> float:
        t = max(0.0, min(1.0, t))
        return t * t * t * (t * (6 * t - 15) + 10)

    def cosine_schedule(self, t: float) -> float:
        t = max(0.0, min(1.0, t))
        return 0.5 * (1 - torch.cos(torch.tensor(torch.pi * t)).item())

    def get_alpha(self, step: int) -> float:
        t = step / max(self.num_transition_steps - 1, 1)

        if self.schedule_type == "smoothstep":
            alpha = self.smoothstep(t)
        elif self.schedule_type == "smootherstep":
            alpha = self.smootherstep(t)
        elif self.schedule_type == "cosine":
            alpha = self.cosine_schedule(t)
        else:
            alpha = t

        warmup_end = self.warmup_fraction
        cooldown_start = 1.0 - self.cooldown_fraction

        if t < warmup_end:
            warmup_t = t / warmup_end
            alpha *= self.smoothstep(warmup_t)
        elif t > cooldown_start:
            cooldown_t = (t - cooldown_start) / self.cooldown_fraction
            remaining = 1.0 - alpha
            alpha += remaining * self.smoothstep(cooldown_t) * self.max_interpolation_rate

        return max(0.0, min(1.0, alpha))

    def initiate(
        self,
        source_params: Dict[str, Dict[str, torch.Tensor]],
        target_params: Dict[str, Dict[str, torch.Tensor]],
    ) -> None:
        self._source_params = {
            name: {k: v.clone() for k, v in params.items()}
            for name, params in source_params.items()
        }
        self._target_params = {
            name: {k: v.clone() for k, v in params.items()}
            for name, params in target_params.items()
        }
        self._current_step = 0
        self._is_active = True

    def step(self) -> Tuple[Dict[str, Dict[str, torch.Tensor]], float]:
        if not self._is_active or self._source_params is None or self._target_params is None:
            raise RuntimeError("Transition not active")

        alpha = self.get_alpha(self._current_step)

        interpolated: Dict[str, Dict[str, torch.Tensor]] = {}
        for name in self._source_params:
            interpolated[name] = {}
            for pname in self._source_params[name]:
                s = self._source_params[name][pname]
                t = self._target_params[name][pname]
                interpolated[name][pname] = (1 - alpha) * s + alpha * t

        self._current_step += 1
        if self._current_step >= self.num_transition_steps:
            self._is_active = False

        return interpolated, alpha

    def compute_loss_jump(
        self,
        current_loss: float,
        previous_loss: float,
    ) -> float:
        if abs(previous_loss) < 1e-8:
            return abs(current_loss)
        return abs(current_loss - previous_loss) / (abs(previous_loss) + 1e-8)

    def adaptive_step_adjustment(
        self,
        loss_jump: float,
        threshold: float = 0.1,
    ) -> int:
        if loss_jump > threshold:
            extra_steps = int(self.num_transition_steps * (loss_jump / threshold - 1))
            self.num_transition_steps += min(extra_steps, 50)
        return self.num_transition_steps

    def should_apply(
        self,
        current_loss: float,
        previous_loss: float,
        jump_threshold: float = 0.1,
    ) -> bool:
        if not self._is_active:
            return False

        loss_jump = self.compute_loss_jump(current_loss, previous_loss)
        if loss_jump > jump_threshold * 5:
            self._current_step = max(0, self._current_step - 1)
            return False

        return True

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def progress(self) -> float:
        if not self._is_active:
            return 1.0 if self._current_step >= self.num_transition_steps else 0.0
        return self._current_step / self.num_transition_steps

    @property
    def remaining_steps(self) -> int:
        if not self._is_active:
            return 0
        return self.num_transition_steps - self._current_step
