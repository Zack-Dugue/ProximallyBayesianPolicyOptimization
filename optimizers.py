"""
From https://github.com/igolan/bgd/tree/master/utils
"""

import torch
from torch.optim.optimizer import Optimizer
import math
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.distributed as dist
from torch import Tensor
import math

from typing import Iterable, List, Dict, Any, Tuple

import math
import torch
from torch import Tensor
from torch.optim import Optimizer

def zeropower_via_newtonschulz5(G, steps: int):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2  # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A  # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def muon_update(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:  # for the case of conv filters
        update = update.view(len(update), -1)
    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
    return update

def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0]**step)
    buf2c = buf2 / (1 - betas[1]**step)
    return buf1c / (buf2c.sqrt() + eps)



class BGD(Optimizer):
    """Implements BGD.
    A simple usage of BGD would be:
    for samples, labels in batches:
        for mc_iter in range(mc_iters):
            optimizer.randomize_weights()
            output = model.forward(samples)
            loss = cirterion(output, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.aggregate_grads()
        optimizer.step()
    """
    def __init__(self, params, std_init, mean_eta=.01, std_eta = .01, std_exp_factor = 1,mc_iters=10, warm_up_iters = 50, paranoia=1, momentum=0):
        """
        Initialization of BGD optimizer
        group["mean_param"] is the learned mean.
        group["std_param"] is the learned STD.
        :param params: List of model parameters
        :param std_init: Initialization value for STD parameter
        :param mean_eta: Eta value
        :param mc_iters: Number of Monte Carlo iteration. Used for correctness check.
                         Use None to disable the check.
        """
        super(BGD, self).__init__(params, defaults={})
        assert mc_iters is None or (type(mc_iters) == int and mc_iters > 0), "mc_iters should be positive int or None."
        self.std_init = std_init
        self.mean_eta = mean_eta
        self.std_eta = std_eta
        self.std_exp_factor = std_exp_factor
        self.mc_iters = mc_iters
        self.m = momentum

        self.n_steps = 0
        # Initialize mu (mean_param) and sigma (std_param)
        for group in self.param_groups:
            assert len(group["params"]) == 1, "BGD optimizer does not support multiple params in a group"
            # group['params'][0] is the weights
            assert isinstance(group["params"][0], torch.Tensor), "BGD expect param to be a tensor"
            # We use the initialization of weights to initialize the mean.
            group["mean_param"] = group["params"][0].data.clone()
            group["std_param"] = torch.zeros_like(group["params"][0].data).add_(self.std_init)
        self._init_accumulators()

    def get_mc_iters(self):
        return self.mc_iters

    def _init_accumulators(self):
        self.mc_iters_taken = 0
        for group in self.param_groups:
            group["eps"] = None
            group["grad_mul_eps_sum"] = torch.zeros_like(group["params"][0].data)
            group["grad_sum"] = torch.zeros_like(group["params"][0].data)
            group["mom"] = torch.zeros_like(group["params"][0].data)

    def randomize_weights(self, force_std=-1):
        """
        Randomize the weights according to N(mean, std).
        :param force_std: If force_std>=0 then force_std is used for STD instead of the learned STD.
        :return: None
        """
        for group in self.param_groups:
            mean = group["mean_param"]
            std = group["std_param"]
            if force_std >= 0:
                std = std.mul(0).add(force_std)
            group["eps"] = torch.normal(torch.zeros_like(mean), self.paranoia)
            # Reparameterization trick (here we set the weights to their randomized value):
            group["params"][0].data.copy_(mean.add(std.mul(group["eps"])))

    def aggregate_grads(self, batch_size):
        """
        Aggregates a single Monte Carlo iteration gradients. Used in step() for the expectations calculations.
        optimizer.zero_grad() should be used before calling .backward() once again.
        :param batch_size: BGD is using non-normalized gradients, but PyTorch gives normalized gradients.
                            Therefore, we multiply the gradients by the batch size.
        :return: None
        """
        self.mc_iters_taken += 1
        groups_cnt = 0
        for group in self.param_groups:
            if group["params"][0].grad is None:
                continue
            assert group["eps"] is not None, "Must randomize weights before using aggregate_grads"
            groups_cnt += 1
            grad = group["params"][0].grad.data.mul(batch_size)
            group["grad_sum"].add_(grad)
            group["grad_mul_eps_sum"].add_(grad.mul(group["eps"]))
            group["eps"] = None
        assert groups_cnt > 0, "Called aggregate_grads, but all gradients were None. Make sure you called .backward()"

    def get_stats(self):
        avg_mean_sq = 0
        avg_var = 0
        param_count = 0
        avg_grad_sq = 0
        avg_grad_epsilon = 0
        with torch.no_grad():
            for group in self.param_groups:
                mean = group["mean_param"]
                std = group["std_param"]
                e_grad = group["grad_sum"].div(self.mc_iters_taken)
                e_grad_epsilon = group["grad_mul_eps_sum"].div(self.mc_iters_taken)
                avg_mean_sq += torch.sum(mean ** 2)
                avg_var += torch.sum(std ** 2)
                param_count += torch.numel(mean)
                avg_grad_sq += torch.sum(e_grad ** 2)
                avg_grad_epsilon += torch.sum(e_grad_epsilon)


        return {"avg_mean_sq": float(avg_mean_sq / param_count), "avg_var" : float(avg_var / param_count), "avg_grad_sq" : float(avg_grad_sq / param_count), "avg_grad_eps" : float(avg_grad_epsilon / param_count)}



    def get_std_distribution(self, bucket_range = None, num_buckets = 1000):
        if bucket_range == None:
            bucket_range = self.std_init * 2
        with torch.no_grad():
            running_hist = torch.zeros(num_buckets)
            param_count = 0
            for group in self.param_groups:
                std = group["std_param"]

                if std.device != running_hist.device:
                    running_hist.to(std.device)

                new_hist = torch.histc(std,num_buckets, min = 0, max =bucket_range)
                running_hist = running_hist + new_hist
                param_count += torch.numel(std)

            return running_hist / param_count


    def step(self, closure=None):
        """
        Updates the learned mean and STD.
        :return:
        """
        # Makes sure that self.mc_iters had been taken.
        assert self.mc_iters is None or self.mc_iters == self.mc_iters_taken, "MC iters is set to " \
                                                                              + str(self.mc_iters) \
                                                                              + ", but took " + \
                                                                              str(self.mc_iters_taken) + " MC iters"

        mean_eta = self.mean_eta
        std_eta = self.std_eta
        self.n_steps += 1

        if self.n_steps < self.warm_up_iters:
            mean_eta = mean_eta * math.sin(self.n_steps * (2 * math.pi / self.warm_up_iters))
            std_eta = std_eta * math.sin(self.n_steps * (2 * math.pi / self.warm_up_iters))


        for group in self.param_groups:
            mean = group["mean_param"]
            std = group["std_param"]
            # Divide gradients by MC iters to get expectation
            e_grad = group["grad_sum"].div(self.mc_iters_taken)
            e_grad_eps = group["grad_mul_eps_sum"].div(self.mc_iters_taken)

            # Update mean and STD params
            mom = group["mom"]
            mom.copy_(self.m * mom + (1 - self.m) * (e_grad))
            mean.add_(-std.pow(2).mul(mom).mul(mean_eta))
            sqrt_term = torch.sqrt(e_grad_eps.mul(std_eta).mul(std).div(2).pow(2).add(self.std_exp_factor)).mul(std)
            std_val =  sqrt_term.add(-e_grad_eps.mul(std_eta).mul(std.pow(2)).div(2))
            std.copy_(torch.clamp(std_val,min=.0001*self.std_init, max = 2*self.std_init))

        self.randomize_weights(force_std=0)
        self._init_accumulators()


# ==============================
# MuonWithAuxAdam (normalized Muon + aux AdamW)
# ==============================


class ProximallyBayesianOptimizer(torch.optim.Optimizer):
    """
    Non-distributed variant of MuonWithAuxAdam.
    """
    def __init__(self, param_groups, std_init = .04, std_eta = 100, std_exp_factor = 1,mc_iters=2, std_beta = .9, lmbda = 0.0001):
        for group in param_groups:
            # assert "use_muon" in group
            if group["use_muon"]:
                # defaults
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
                assert set(group.keys()) == set(["params", "lr", "momentum", "weight_decay", "use_muon"])
            else:
                # defaults
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", (0.9, 0.95))
                group["eps"] = group.get("eps", 1e-10)
                group["weight_decay"] = group.get("weight_decay", 0)
                assert set(group.keys()) == set(["params", "lr", "betas", "eps", "weight_decay", "use_muon"])



        self.std_eta = std_eta / std_init**2
        self.std_exp_factor = std_exp_factor
        self.std_beta = std_beta
        self.mc_iters = mc_iters
        self.std_init = std_init
        self.lmbda = lmbda

        # Logging cache populated by std_step(). Values are Python floats so
        # training scripts can safely send them to TensorBoard / WandB.
        self.last_std_stats = {}

        self.mc_iters_taken = 0
        super().__init__(param_groups, dict())
        self._init_accumulators()


    def _init_accumulators(self):
        self.mc_iters_taken = 0
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                state["eps"] = None
                state["grad_mul_eps_sum"] = torch.zeros_like(param.data)
                state["std_momentum_buffer"] = torch.zeros_like(param.data)
                state["mean_param"] = param.data.clone()
                state["std_param"] = torch.zeros_like(param.data).add_(self.std_init)

    @torch.no_grad()
    def set_old_weights(self):
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                state["mean_param"] = param.data.clone()

    def randomize_weights(self, force_std=-1):
        """
        Randomize the weights according to N(mean, std).
        :param force_std: If force_std>=0 then force_std is used for STD instead of the learned STD.
        :return: None
        """
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                mean = state["mean_param"]
                std = state["std_param"]
                if force_std >= 0:
                    std = std.mul(0).add(force_std)
                state["eps"] = torch.normal(torch.zeros_like(mean), torch.ones_like(mean))
                # Reparameterization trick (here we set the weights to their randomized value):
                param.data.copy_(mean.add(std.mul(state["eps"])))

    def reset_weight(self):
        """
        Randomize the weights according to N(mean, std).
        :param force_std: If force_std>=0 then force_std is used for STD instead of the learned STD.
        :return: None
        """
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                param.data = state["mean_param"].data.clone()

    def aggregate_grads(self):
        """
        Aggregates a single Monte Carlo iteration gradients. Used in step() for the expectations calculations.
        optimizer.zero_grad() should be used before calling .backward() once again.
        :param batch_size: BGD is using non-normalized gradients, but PyTorch gives normalized gradients.
                            Therefore, we multiply the gradients by the batch size.
        :return: None
        """
        self.mc_iters_taken += 1
        groups_cnt = 0
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                if param.grad is None:
                    continue
                assert state["eps"] is not None, "Must randomize weights before using aggregate_grads"
                groups_cnt += 1
                grad = param.grad.data
                state["grad_mul_eps_sum"].add_(grad.mul(state["eps"]).clamp_min(0.0))
                state["eps"] = None
        assert groups_cnt > 0, "Called aggregate_grads, but all gradients were None. Make sure you called .backward()"
    @torch.no_grad()
    def std_step(self):
        total_params = 0

        e_grad_eps_sum = 0.0
        e_grad_eps_abs_sum = 0.0
        e_grad_eps_pos_sum = 0.0
        a_abs_sum = 0.0

        std_before_sum = 0.0
        std_after_sum = 0.0
        std_min = None
        std_max = None

        delta_sum = 0.0
        delta_abs_sum = 0.0
        ratio_sum = 0.0
        precision_sum = 0.0

        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                ## Add init accumulators
                state["std_momentum_buffer"] = torch.lerp(
                    state["std_momentum_buffer"],
                    state["grad_mul_eps_sum"],
                    1 - self.std_beta,
                    out=state["std_momentum_buffer"],
                )
                state["grad_mul_eps_sum"].zero_()

                e_grad_eps = state["std_momentum_buffer"]
                std_eta = self.std_eta
                std = state["std_param"]
                old_std = std.clone()

                a = e_grad_eps.mul(std_eta).mul(std).div(2)
                sqrt_term = torch.sqrt(a.pow(2).add(self.std_exp_factor)).mul(std)
                std_val = sqrt_term.add(-e_grad_eps.mul(std_eta).mul(std.pow(2)).div(2))
                std.copy_(torch.clamp(std_val, min=.0001 * self.std_init, max=4 * self.std_init))

                delta = std - old_std
                ratio = std / (old_std + 1e-12)
                precision = self.std_init**2 / (std.pow(2) + 1e-12)

                n = param.numel()
                total_params += n

                e_grad_eps_sum += e_grad_eps.sum().item()
                e_grad_eps_abs_sum += e_grad_eps.abs().sum().item()
                e_grad_eps_pos_sum += (e_grad_eps > 0).float().sum().item()
                a_abs_sum += a.abs().sum().item()

                std_before_sum += old_std.sum().item()
                std_after_sum += std.sum().item()
                current_min = std.min().item()
                current_max = std.max().item()
                std_min = current_min if std_min is None else min(std_min, current_min)
                std_max = current_max if std_max is None else max(std_max, current_max)

                delta_sum += delta.sum().item()
                delta_abs_sum += delta.abs().sum().item()
                ratio_sum += ratio.sum().item()
                precision_sum += precision.sum().item()

        denom = max(total_params, 1)
        self.last_std_stats = {
            "std/e_grad_eps_mean": e_grad_eps_sum / denom,
            "std/e_grad_eps_abs_mean": e_grad_eps_abs_sum / denom,
            "std/e_grad_eps_positive_fraction": e_grad_eps_pos_sum / denom,
            "std/a_abs_mean": a_abs_sum / denom,
            "std/std_before_mean": std_before_sum / denom,
            "std/std_after_mean": std_after_sum / denom,
            "std/std_min": 0.0 if std_min is None else std_min,
            "std/std_max": 0.0 if std_max is None else std_max,
            "std/std_delta_mean": delta_sum / denom,
            "std/std_delta_abs_mean": delta_abs_sum / denom,
            "std/std_ratio_mean": ratio_sum / denom,
            "std/precision_mean": precision_sum / denom,
        }

        self.mc_iters_taken = 0

    def get_last_std_stats(self):
        return dict(self.last_std_stats)
    def compute_average_std(self):
        total = 0
        count = 0
        for group in self.param_groups:
            for param in group["params"]:
                state = self.state[param]
                total += state["std_param"].sum()
                count += param.numel()

        return total/count

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                    p.add_(update.reshape(p.shape), alpha=-group["lr"])
                    std = state["std_param"]
                    p.add_(group["lr"]*self.lmbda * self.std_init**2/std**2*(state["mean_param"] -  p.data) )
            else:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if "exp_avg" not in state:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"],
                                         state["step"], group["betas"], group["eps"])
                    # p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

                    std = state["std_param"]
                    p.add_(torch.clip(group["lr"]*self.lmbda * self.std_init**2/std**2,0,1)*(state["mean_param"] -  p.data))

        return loss


class SingleDeviceMuonWithAuxAdam(torch.optim.Optimizer):
    """
    Non-distributed variant of MuonWithAuxAdam.
    """
    def __init__(self, param_groups):
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                # defaults
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
                assert set(group.keys()) == set(["params", "lr", "momentum", "weight_decay", "use_muon"])
            else:
                # defaults
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", (0.9, 0.95))
                group["eps"] = group.get("eps", 1e-10)
                group["weight_decay"] = group.get("weight_decay", 0)
                assert set(group.keys()) == set(["params", "lr", "betas", "eps", "weight_decay", "use_muon"])
        super().__init__(param_groups, dict())

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum_buffer"], beta=group["momentum"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update.reshape(p.shape), alpha=-group["lr"])
            else:
                for p in group["params"]:
                    if p.grad is None:
                        # continue
                        p.grad = torch.zeros_like(p)  # Force synchronization
                    state = self.state[p]
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                        state["step"] = 0
                    state["step"] += 1
                    update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"],
                                         state["step"], group["betas"], group["eps"])
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

        return loss

class SimpleConvNet(nn.Module):
    """
    Small ConvNet intended for CIFAR-like images.

    Parameter-splitting convention:
      - Input conv: Aux Adam
      - Hidden conv/linear weights: Muon
      - Output classifier: Aux Adam
      - Biases/norm params: Aux Adam
    """

    def __init__(self, in_channels=3, num_classes=10, width=64):
        super().__init__()

        # Input layer: keep on Aux Adam
        self.conv_in = nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=True)
        self.bn_in = nn.BatchNorm2d(width)

        # Hidden trunk: matrix-like weights can go to Muon
        self.conv1 = nn.Conv2d(width, width, kernel_size=3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(width)

        self.conv2 = nn.Conv2d(width, 2 * width, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(2 * width)

        self.conv3 = nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1, bias=True)
        self.bn3 = nn.BatchNorm2d(2 * width)

        self.conv4 = nn.Conv2d(2 * width, 4 * width, kernel_size=3, padding=1, bias=True)
        self.bn4 = nn.BatchNorm2d(4 * width)

        # Hidden fully connected: can go to Muon
        self.fc_hidden = nn.Linear(4 * width, 4 * width, bias=True)

        # Output layer: keep on Aux Adam
        self.fc_out = nn.Linear(4 * width, num_classes, bias=True)

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        x = F.relu(self.bn4(self.conv4(x)))

        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)

        x = F.relu(self.fc_hidden(x))
        logits = self.fc_out(x)

        return logits


def split_muon_aux_params(model: nn.Module):
    """
    Splits parameters into:
      muon_params:
        hidden matrix-like weights only

      aux_adam_params:
        input layer, output layer, biases, batchnorm params, 1D params

    Returns:
      muon_params, aux_adam_params
    """

    muon_params = []
    aux_adam_params = []

    muon_names = []
    aux_names = []

    # Explicit exclusions
    input_prefixes = ("conv_in", "bn_in")
    output_prefixes = ("fc_out",)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        is_input = name.startswith(input_prefixes)
        is_output = name.startswith(output_prefixes)
        is_bias = name.endswith(".bias")
        is_norm = "bn" in name or "norm" in name
        is_vector = p.ndim < 2

        # Conv/Linear hidden weights only
        use_muon = (
            p.ndim >= 2
            and not is_input
            and not is_output
            and not is_bias
            and not is_norm
        )

        if use_muon:
            muon_params.append(p)
            muon_names.append(name)
        else:
            aux_adam_params.append(p)
            aux_names.append(name)

    return muon_params, aux_adam_params, muon_names, aux_names


if __name__ == "__main__":
    model = SimpleConvNet(in_channels=3, num_classes=10, width=64)

    muon_params, aux_adam_params, muon_names, aux_names = split_muon_aux_params(model)
    learning_rate = .0001
    param_groups = [
        dict(params=muon_params, lr=learning_rate, weight_decay=1e-4, use_muon=True),
        dict(params=aux_adam_params, lr=learning_rate / 300, weight_decay=1e-4, use_muon=False),
    ]

    print("Muon params:")
    for n in muon_names:
        print("  ", n)

    print("\nAux Adam params:")
    for n in aux_names:
        print("  ", n)

    x = torch.randn(8, 3, 32, 32)
    y = model(x)
    optimizer = ProximallyBayesianOptimizer(param_groups)

    loss = (y**2).mean()
    loss.backward()
    optimizer.step()
    optimizer.randomize_weights()

    y = model(x)
    loss = (y**2).mean()
    loss.backward()
    optimizer.aggregate_grads()
    optimizer.std_step()


    print("\nOutput shape:", y.shape)