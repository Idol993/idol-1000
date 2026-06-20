import torch
import torch.nn as nn
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass, field


@dataclass
class ModuleSpec:
    name: str
    parameters: List[nn.Parameter]
    loss_fn: Callable[[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], torch.Tensor]
    constrained: bool = False


class ModuleAgent:
    def __init__(
        self,
        name: str,
        module: nn.Module,
        loss_fn: Callable[[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], torch.Tensor],
        lr: float = 1e-3,
    ):
        self.name = name
        self.module = module
        self.loss_fn = loss_fn
        self.lr = lr
        self.optimizer = torch.optim.Adam(module.parameters(), lr=lr)
        self._prev_params: Optional[Dict[str, torch.Tensor]] = None
        self._current_loss: Optional[torch.Tensor] = None

    def compute_loss(
        self,
        shared_outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        loss = self.loss_fn(shared_outputs, batch)
        self._current_loss = loss
        return loss

    def get_parameters(self) -> List[nn.Parameter]:
        return list(self.module.parameters())

    def get_flat_params(self) -> torch.Tensor:
        return torch.cat([p.data.flatten() for p in self.module.parameters()])

    def set_flat_params(self, flat: torch.Tensor) -> None:
        offset = 0
        for p in self.module.parameters():
            numel = p.numel()
            p.data.copy_(flat[offset : offset + numel].view_as(p))
            offset += numel

    def snapshot_params(self) -> Dict[str, torch.Tensor]:
        return {n: p.data.clone() for n, p in self.module.named_parameters()}

    def restore_params(self, snapshot: Dict[str, torch.Tensor]) -> None:
        for n, p in self.module.named_parameters():
            p.data.copy_(snapshot[n])

    def zero_grad(self) -> None:
        self.optimizer.zero_grad()

    def step(self) -> None:
        self.optimizer.step()

    @property
    def current_loss(self) -> Optional[torch.Tensor]:
        return self._current_loss


class GameModel:
    def __init__(
        self,
        agents: List[ModuleAgent],
        global_loss_fn: Optional[
            Callable[[Dict[str, torch.Tensor], Dict[str, torch.Tensor]], torch.Tensor]
        ] = None,
        coupling_strength: float = 1.0,
    ):
        self.agents = {a.name: a for a in agents}
        self.agent_order = [a.name for a in agents]
        self.global_loss_fn = global_loss_fn
        self.coupling_strength = coupling_strength

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        outputs: Dict[str, torch.Tensor] = {}
        intermediate = dict(batch)
        for name in self.agent_order:
            agent = self.agents[name]
            out = agent.module(intermediate)
            if isinstance(out, dict):
                intermediate.update(out)
                outputs.update(out)
            else:
                intermediate[name + "_output"] = out
                outputs[name + "_output"] = out
        return outputs

    def compute_all_losses(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        shared_outputs = self.forward(batch)
        losses: Dict[str, torch.Tensor] = {}
        for name in self.agent_order:
            agent = self.agents[name]
            individual_loss = agent.compute_loss(shared_outputs, batch)
            losses[name] = individual_loss

        if self.global_loss_fn is not None:
            global_loss = self.global_loss_fn(shared_outputs, batch)
            for name in self.agent_order:
                agent_loss = losses[name]
                losses[name] = (
                    agent_loss
                    + self.coupling_strength * global_loss / len(self.agents)
                )

        return losses

    def compute_coupled_gradients(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        losses = self.compute_all_losses(batch)
        grads: Dict[str, torch.Tensor] = {}
        for name in self.agent_order:
            self.agents[name].zero_grad()
        for name in self.agent_order:
            if losses[name].requires_grad:
                losses[name].backward(retain_graph=True)
        for name in self.agent_order:
            agent = self.agents[name]
            grad_parts = []
            for p in agent.get_parameters():
                if p.grad is not None:
                    grad_parts.append(p.grad.clone().flatten())
                else:
                    grad_parts.append(torch.zeros_like(p).flatten())
            grads[name] = torch.cat(grad_parts)
        return grads

    def num_agents(self) -> int:
        return len(self.agents)

    def param_dim(self, name: str) -> int:
        return sum(p.numel() for p in self.agents[name].get_parameters())

    def total_param_dim(self) -> int:
        return sum(self.param_dim(n) for n in self.agent_order)
