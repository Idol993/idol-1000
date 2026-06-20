import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from .game import GameModel


class ImplicitFunctionDecomposer:
    def __init__(
        self,
        game: GameModel,
        damping: float = 1e-4,
        max_cg_iter: int = 20,
        cg_tolerance: float = 1e-6,
    ):
        self.game = game
        self.damping = damping
        self.max_cg_iter = max_cg_iter
        self.cg_tolerance = cg_tolerance

    def compute_jacobian_vector_product(
        self,
        agent_name: str,
        batch: Dict[str, torch.Tensor],
        vector: torch.Tensor,
        create_graph: bool = False,
    ) -> torch.Tensor:
        agent = self.game.agents[agent_name]
        params = agent.get_parameters()

        losses = self.game.compute_all_losses(batch)
        loss_i = losses[agent_name]

        grad_params = torch.autograd.grad(
            loss_i,
            params,
            create_graph=True,
            retain_graph=True,
        )

        flat_grad = torch.cat([g.flatten() for g in grad_params])

        jvp = torch.autograd.grad(
            flat_grad,
            params,
            grad_outputs=vector,
            create_graph=create_graph,
            retain_graph=True,
        )

        return torch.cat([j.flatten() for j in jvp])

    def compute_cross_jacobian_block(
        self,
        source_name: str,
        target_name: str,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        source_agent = self.game.agents[source_name]
        source_params = source_agent.get_parameters()
        target_agent = self.game.agents[target_name]
        target_params = target_agent.get_parameters()

        source_dim = sum(p.numel() for p in source_params)
        target_dim = sum(p.numel() for p in target_params)

        if source_dim == 0 or target_dim == 0:
            return torch.zeros(target_dim, source_dim)

        losses = self.game.compute_all_losses(batch)
        loss_j = losses[target_name]

        grad_list = []
        for p in source_params:
            g = torch.autograd.grad(
                loss_j, p, retain_graph=True, allow_unused=True
            )[0]
            if g is not None:
                grad_list.append(g.flatten())
            else:
                grad_list.append(torch.zeros(p.numel(), device=p.device))

        flat_grad_source = torch.cat(grad_list)

        jacobian_rows = []
        for i in range(target_dim):
            if i < flat_grad_source.shape[0] and flat_grad_source.requires_grad:
                row_grads = torch.autograd.grad(
                    flat_grad_source[i],
                    target_params,
                    retain_graph=True,
                    allow_unused=True,
                )
                row = torch.cat(
                    [
                        rg.flatten() if rg is not None else torch.zeros(tp.numel(), device=tp.device)
                        for rg, tp in zip(row_grads, target_params)
                    ]
                )
            else:
                row = torch.zeros(target_dim, device=flat_grad_source.device)
            jacobian_rows.append(row)

        return torch.stack(jacobian_rows)

    def decompose_coupled_gradients(
        self,
        agent_name: str,
        batch: Dict[str, torch.Tensor],
        gradients: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        if gradients is None:
            gradients = self.game.compute_coupled_gradients(batch)

        own_grad = gradients[agent_name]
        decomposed = {"own": own_grad.clone()}
        indirect = torch.zeros_like(own_grad)

        for other_name in self.game.agent_order:
            if other_name == agent_name:
                continue

            other_grad = gradients[other_name]

            jacobian = self.compute_cross_jacobian_block(
                other_name, agent_name, batch
            )

            damping_matrix = self.damping * torch.eye(
                jacobian.shape[1], device=jacobian.device
            )

            try:
                solution = self._conjugate_gradient_solve(
                    jacobian.T @ jacobian + damping_matrix,
                    jacobian.T @ other_grad,
                )
                indirect_contribution = jacobian @ solution
                indirect += indirect_contribution
            except Exception:
                indirect += torch.zeros_like(own_grad)

        decomposed["indirect"] = indirect
        decomposed["total"] = own_grad + indirect

        return decomposed

    def _conjugate_gradient_solve(
        self,
        A: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.zeros_like(b)
        r = b.clone()
        p = r.clone()
        rs_old = (r @ r).item()

        for _ in range(self.max_cg_iter):
            Ap = A @ p
            pAp = (p @ Ap).item()
            if abs(pAp) < 1e-12:
                break
            alpha = rs_old / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = (r @ r).item()
            if rs_new < self.cg_tolerance:
                break
            beta = rs_new / rs_old
            p = r + beta * p
            rs_old = rs_new

        return x

    def compute_best_response_map(
        self,
        agent_name: str,
        batch: Dict[str, torch.Tensor],
        gradients: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        decomposed = self.decompose_coupled_gradients(
            agent_name, batch, gradients
        )
        total_grad = decomposed["total"]
        own_grad = decomposed["own"]

        if torch.norm(total_grad) > 1e-8:
            indirect_norm = torch.norm(decomposed["indirect"])
            own_norm = torch.norm(own_grad)
            if own_norm > 1e-8:
                correction_factor = torch.clamp(
                    indirect_norm / own_norm, max=1.0
                )
                best_response = own_grad + correction_factor * decomposed["indirect"]
            else:
                best_response = total_grad
        else:
            best_response = own_grad

        return best_response


class NashEquilibriumSearcher:
    def __init__(
        self,
        game: GameModel,
        damping: float = 1e-4,
        max_cg_iter: int = 20,
        ne_tolerance: float = 1e-5,
        max_ne_iter: int = 100,
    ):
        self.game = game
        self.decomposer = ImplicitFunctionDecomposer(
            game, damping=damping, max_cg_iter=max_cg_iter
        )
        self.ne_tolerance = ne_tolerance
        self.max_ne_iter = max_ne_iter
        self._ne_history: List[Dict[str, float]] = []

    def compute_nash_gap(
        self,
        batch: Dict[str, torch.Tensor],
        gradients: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, float]:
        if gradients is None:
            gradients = self.game.compute_coupled_gradients(batch)

        gaps = {}
        for name in self.game.agent_order:
            best_response = self.decomposer.compute_best_response_map(
                name, batch, gradients
            )
            current_grad = gradients[name]
            gap = torch.norm(best_response - current_grad).item()
            gaps[name] = gap

        self._ne_history.append(gaps)
        return gaps

    def compute_stability_measure(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> float:
        gradients = self.game.compute_coupled_gradients(batch)

        total_instability = 0.0
        for name in self.game.agent_order:
            best_response = self.decomposer.compute_best_response_map(
                name, batch, gradients
            )
            deviation = best_response - gradients[name]
            total_instability += torch.norm(deviation).item()

        return total_instability / self.game.num_agents()

    def is_nash_equilibrium(
        self,
        batch: Dict[str, torch.Tensor],
        tolerance: Optional[float] = None,
    ) -> Tuple[bool, Dict[str, float]]:
        tol = tolerance or self.ne_tolerance
        gaps = self.compute_nash_gap(batch)
        is_ne = all(g <= tol for g in gaps.values())
        return is_ne, gaps

    def search_local_nash_equilibrium(
        self,
        batch: Dict[str, torch.Tensor],
        step_size: float = 1e-3,
        momentum: float = 0.9,
    ) -> Dict[str, float]:
        velocities = {
            name: torch.zeros(self.game.param_dim(name))
            for name in self.game.agent_order
        }

        for iteration in range(self.max_ne_iter):
            gradients = self.game.compute_coupled_gradients(batch)
            gaps = self.compute_nash_gap(batch, gradients)

            max_gap = max(gaps.values())
            if max_gap < self.ne_tolerance:
                break

            for name in self.game.agent_order:
                best_response = self.decomposer.compute_best_response_map(
                    name, batch, gradients
                )

                velocities[name] = (
                    momentum * velocities[name] + (1 - momentum) * best_response
                )

                agent = self.game.agents[name]
                current_params = agent.get_flat_params()
                new_params = current_params - step_size * velocities[name]
                agent.set_flat_params(new_params)

        return gaps

    @property
    def ne_history(self) -> List[Dict[str, float]]:
        return self._ne_history
