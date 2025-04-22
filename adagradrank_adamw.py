import math
import warnings
from typing import Callable, Iterable, Tuple
import torch
from torch import nn
from torch.optim import Optimizer
from transformers.utils.versions import require_version
global epsilon
epsilon = 1e-6


class AdaptiveAdamW(Optimizer):
    def __init__(
        self,
        params: Iterable[nn.parameter.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        no_deprecation_warning: bool = False,
        grad_matrix_norm_thresh = 0.001,
    ):
        if not no_deprecation_warning:
            warnings.warn(
                "This implementation of AdamW is deprecated and will be removed in a future version. Use the PyTorch"
                " implementation torch.optim.AdamW instead, or set `no_deprecation_warning=True` to disable this"
                " warning",
                FutureWarning,
            )
        require_version("torch>=1.5.0")  # add_ with alpha
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]} - should be in [0.0, 1.0)")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "correct_bias": correct_bias,
            "grad_matrix_norm_thresh": grad_matrix_norm_thresh,
            "log_dict": {}
        }

        super().__init__(params, defaults)
        self.log_dict = {}

    @torch.no_grad()
    def step(self, closure: Callable = None):
        """
        Performs a single optimization step.

        Arguments:
            closure (`Callable`, *optional*): A closure that reevaluates the model and returns the loss.
        """
        mean_grad_norm = []
        low_rank_updates = 0
        attention_ranks = []
        mlp_ranks = []
        loss = None
        if closure is not None:
            loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Adam does not support sparse gradients, please consider SparseAdam instead")
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                # Low Rank Projection
                if "max_rank" in group:
                    if "projector" not in state:
                        state["projector"] = AdaptiveProjector(
                            min_rank=group["min_rank"],
                            max_rank=group["max_rank"],
                            rank_step=1 if 'rank_step' not in group else group['rank_step'],
                            update_proj_gap=group["update_proj_gap"],
                            scale=group["scale"],
                            proj_type=group["proj_type"],
                            xi_threshold=group["xi_threshold"]
                        )
                    if "low_gradients" not in state:
                        if "n" not in state:
                            n, m = grad.shape
                            state["n"] = n
                            state["m"] = m
                        grad, ada_rank, flag_updated = state["projector"].project(
                            grad,
                            state["step"],
                            update_projection_matrix=True)
                    elif state["low_gradients"]:
                        # print("Updated proj matrix")
                        grad, ada_rank, flag_updated = state["projector"].project(
                            grad,
                            state["step"],
                            update_projection_matrix=True)
                        low_rank_updates += 1
                    else:
                        grad, ada_rank, flag_updated = state["projector"].project(grad, state["step"])

                    if flag_updated:
                        # # Exponential moving average of gradient values
                        # state["exp_avg"] = torch.zeros_like(grad)
                        # # Exponential moving average of squared gradient values
                        # state["exp_avg_sq"] = torch.zeros_like(grad)
                        state["low_gradients"] = False
                        if "exp_avg" not in state:
                            # Exponential moving average of gradient values
                            state["exp_avg"] = torch.zeros_like(grad)
                            # Exponential moving average of squared gradient values
                            state["exp_avg_sq"] = torch.zeros_like(grad)
                        else:
                            n, m = grad.shape
                            n_, m_ = state["exp_avg"].shape
                            if ada_rank == m: # right projection
                                if ada_rank <= m_:
                                  state["exp_avg"] = state["exp_avg"][:, :ada_rank]
                                  state["exp_avg_sq"] = state["exp_avg_sq"][:, :ada_rank]
                                else:
                                    temp = torch.zeros((n_, ada_rank), device=state["exp_avg"].device, dtype=state["exp_avg"].dtype)
                                    temp[:, :m_] = state["exp_avg"]
                                    state["exp_avg"] = temp
                                    temp = torch.zeros((n_, ada_rank), device=state["exp_avg_sq"].device, dtype=state["exp_avg_sq"].dtype)
                                    temp[:, :m_] = state["exp_avg_sq"]
                                    state["exp_avg_sq"] = temp
                            if ada_rank == n: # left projection
                                if ada_rank <= n_:
                                    state["exp_avg"] = state["exp_avg"][:ada_rank, :]
                                    state["exp_avg_sq"] = state["exp_avg_sq"][:ada_rank, :]
                                else:
                                    temp = torch.zeros((ada_rank, m_), device=state["exp_avg"].device, dtype=state["exp_avg"].dtype)
                                    temp[:n_, :] = state["exp_avg"]
                                    state["exp_avg"] = temp
                                    temp = torch.zeros((ada_rank, m_), device=state["exp_avg_sq"].device, dtype=state["exp_avg_sq"].dtype)
                                    temp[:n_, :] = state["exp_avg_sq"]
                                    state["exp_avg_sq"] = temp


                    grad_norm = torch.norm(grad)
                    mean_grad_norm.append(grad_norm)
                    if grad_norm < group["grad_matrix_norm_thresh"]:
                        state["low_gradients"] = True
                    else:
                        state["low_gradients"] = False
                    if "is_attention" in group.keys():
                        if group["is_attention"]:
                            attention_ranks.append((ada_rank, p.grad.size(0), p.grad.size(1)))
                        else:
                            mlp_ranks.append((ada_rank, p.grad.size(0), p.grad.size(1)))

                # State initialization
                if "exp_avg" not in state:
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(grad)
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                beta1, beta2 = group["betas"]

                state["step"] += 1

                # Decay the first and second moment runrning average coefficient
                # In-place operations to update the averages at the same time
                exp_avg.mul_(beta1).add_(grad, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                state["exp_avg"], state["exp_avg_sq"] = exp_avg, exp_avg_sq
                denom = exp_avg_sq.sqrt().add_(group["eps"])

                step_size = group["lr"]
                if group["correct_bias"]:  # No bias correction for Bert
                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                # compute norm gradient
                norm_grad = exp_avg / denom

                # GaLore Projection Back
                if "max_rank" in group:
                    norm_grad = state["projector"].project_back(norm_grad)




                p.add_(norm_grad, alpha=-step_size)


                # Just adding the square of the weights to the loss function is *not*
                # the correct way of using L2 regularization/weight decay with Adam,
                # since that will interact with the m and v parameters in strange ways.
                #
                # Instead we want to decay the weights in a manner that doesn't interact
                # with the m/v parameters. This is equivalent to adding the square
                # of the weights to the loss with plain (non-momentum) SGD.
                # Add weight decay at the end (fixed version)
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))

        self.log_dict["mlp_ranks"] = mlp_ranks
        self.log_dict["attention_ranks"] = attention_ranks

        self.log_dict["low_rank_updates"] = low_rank_updates
        self.log_dict["mean_grad_norm"] = mean_grad_norm

        return loss


class AdaptiveProjector:
    def __init__(self, min_rank, max_rank, rank_step, verbose=False, update_proj_gap=200, scale=1.0, proj_type='std', xi_threshold=0.2):
        self.min_rank = min_rank
        self.max_rank = max_rank
        self.rank_step = rank_step
        self.verbose = verbose
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.ortho_matrix = None
        # self.ortho_matrix_old = None
        self.const_k = False
        self.proj_type = proj_type
        self.xi_threshold = xi_threshold
        self.k_t = None

    def project(self, full_rank_grad, iter, update_projection_matrix=False):
        flag_updated = False
        if self.proj_type == 'std':
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                    self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='right')
                    flag_updated = True
                low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t())
            else:
                if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                    self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='left')
                    flag_updated = True
                low_rank_grad = torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        elif self.proj_type == 'reverse_std':
            if full_rank_grad.shape[0] >= full_rank_grad.shape[1]:
                if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                    self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='left')
                    flag_updated = True
                low_rank_grad = torch.matmul(self.ortho_matrix.t(), full_rank_grad)
            else:
                if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                    self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='right')
                    flag_updated = True
                low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t())

        elif self.proj_type == 'right':
            if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='right')
                flag_updated = True
            low_rank_grad = torch.matmul(full_rank_grad, self.ortho_matrix.t())
        elif self.proj_type == 'left':
            if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='left')
                flag_updated = True
            low_rank_grad = torch.matmul(self.ortho_matrix.t(), full_rank_grad)
        elif self.proj_type == 'full':
            if self.ortho_matrix is None or update_projection_matrix or iter % self.update_proj_gap == 0:
                self.ortho_matrix, self.k_t, self.x_i = self.get_orthogonal_matrix(full_rank_grad, type='full')
                flag_updated = True
            low_rank_grad = torch.matmul(self.ortho_matrix[0].t(), full_rank_grad) @ self.ortho_matrix[1].t()
        return low_rank_grad, self.k_t, flag_updated

    def project_back(self, low_rank_grad):

        if self.proj_type == 'std':
            if low_rank_grad.shape[0] >= low_rank_grad.shape[1]:
                full_rank_grad = torch.matmul(low_rank_grad, self.ortho_matrix)
            else:
                full_rank_grad = torch.matmul(self.ortho_matrix, low_rank_grad)
        elif self.proj_type == 'reverse_std':
            if low_rank_grad.shape[0] <= low_rank_grad.shape[1]: # note this is different from std
                full_rank_grad = torch.matmul(self.ortho_matrix, low_rank_grad)
            else:
                full_rank_grad = torch.matmul(low_rank_grad, self.ortho_matrix)
        elif self.proj_type == 'right':
            full_rank_grad = torch.matmul(low_rank_grad, self.ortho_matrix)
        elif self.proj_type == 'left':
            full_rank_grad = torch.matmul(self.ortho_matrix, low_rank_grad)
        elif self.proj_type == 'full':
            full_rank_grad = torch.matmul(self.ortho_matrix[0], low_rank_grad) @ self.ortho_matrix[1]

        return full_rank_grad * self.scale


    def get_orthogonal_matrix(self, weights, type):
        module_params = weights
        if module_params.data.dtype != torch.float:
            float_data = False
            original_type = module_params.data.dtype
            original_device = module_params.data.device
            matrix = module_params.data.float()
        else:
            float_data = True
            matrix = module_params.data
        if self.const_k == True:
            U, s, Vh = torch.linalg.svd(matrix, full_matrices=False)
        else:
            U, S, V, k_t, xi = self.adaptive_projection(matrix)
        if type == 'right':
            if self.const_k == True:
                B = Vh[:k_t, :]
            else:
                B = V  # Vh[:rank, :]U#[:, :rank]
            if not float_data:
                B = B.to(original_device).type(original_type)
            return B, k_t, xi
        elif type == 'left':
            if self.const_k == True:
                A = U[:, :k_t]
            else:
                A = U
            if not float_data:
                A = A.to(original_device).type(original_type)
            return A, k_t, xi
        elif type == 'full':
            if self.const_k == True:
                B = Vh[:k_t, :]
                A = U[:, :k_t]
            else:
                A = U
                B = V
            if not float_data:
                A = A.to(original_device).type(original_type)
                B = B.to(original_device).type(original_type)
            return [A, B], k_t, xi
        else:
            raise ValueError('type should be left, right or full')

    def adaptive_projection(self, A):
        k_t = self.min_rank
        xi = torch.inf
        U, S, V = torch.svd_lowrank(A, self.max_rank * 2) # we multiply the rank value for more stable results
        V_T = V.T
        U, S, V_T = U[:, :self.max_rank], S[:self.max_rank], V_T[:self.max_rank,:]
        while xi >= self.xi_threshold and k_t <= self.max_rank:
            U_proj = U[:, :k_t]
            S_proj = S[:k_t]
            V_T_proj = V_T[:k_t, :]
            A_approx = torch.matmul(U_proj, torch.matmul(torch.diag(S_proj), V_T_proj))
            xi = torch.norm(A - A_approx) / (torch.norm(A) + 1e-8)
            k_t = k_t + self.rank_step
        return U_proj, S_proj, V_T_proj , k_t-self.rank_step, xi