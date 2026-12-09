"""Trainable outer iterations for the certified strong-convex image solver."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "outer_split_pc_20261118"
sys.path.insert(0, str(SOURCE))
from outer_solver import CertifiedSplit, Problem, Reference, SR2, load_image, np
from model import coeff
import torch
from torch import nn


def frozen_config():
    return json.loads((SOURCE / "frozen_selection.json").read_text(encoding="utf-8"))["candidate"]


class Wavelet(torch.autograd.Function):
    """The periodized orthonormal db2 analysis and synthesis are adjoints."""

    @staticmethod
    def forward(ctx, x, problem, analysis):
        ctx.problem, ctx.analysis = problem, analysis
        transform = problem.analysis if analysis else problem.synthesis
        return torch.from_numpy(transform(x.detach().numpy()))

    @staticmethod
    def backward(ctx, grad):
        return Wavelet.apply(grad, ctx.problem, not ctx.analysis), None, None


def soft_threshold(x, threshold):
    return x.sign() * (x.abs() - threshold).clamp_min(0)


class ImageOperators:
    def __init__(self, p):
        self.p = p
        self.hessian_spectrum = torch.from_numpy(p.power + p.ridge)
        self.b = torch.from_numpy(p.b)
        self.penalty = torch.from_numpy(p.penalty)
        spectrum = (self.hessian_spectrum - p.mu).clamp_min(0)
        multiplicity = torch.full((spectrum.shape[1],), 2., dtype=torch.double)
        multiplicity[0] = 1.
        if p.shape[1] % 2 == 0:
            multiplicity[-1] = 1.
        self.epsilon_spectrum = spectrum * multiplicity / (2 * p.N)

    def analysis(self, x):
        return Wavelet.apply(x, self.p, True)

    def synthesis(self, x):
        return Wavelet.apply(x, self.p, False)

    def fft(self, x):
        return torch.fft.rfft2(self.synthesis(x))

    def ifft(self, spectrum):
        return self.analysis(torch.fft.irfft2(spectrum, s=self.p.shape))

    def grad(self, x):
        return self.ifft(self.hessian_spectrum * self.fft(x)) - self.b


@dataclass
class State:
    x: torch.Tensor
    u: torch.Tensor
    t: float
    split: torch.Tensor
    memory: list = field(default_factory=list)


class CertifiedClock:
    # The discrete search and safe-step policy are exactly those of the benchmark.
    coefficients = CertifiedSplit.coefficients
    safe = CertifiedSplit.safe
    clock = CertifiedSplit.clock

    def __init__(self, problem, config, t):
        self.p, self.cfg, self.t = problem, config, t
        self.delta = config["delta"]
        self.sigma = config["sigma"]
        self.scalar_calls = 0


def differentiable_prediction(ops, state, delta, tau):
    p = ops.p
    t_next = state.t + tau
    root = math.sqrt(p.mu)
    scaled = root * t_next
    r = 2 * root / torch.tanh(scaled) + delta / (3 * t_next)
    log_a_next = delta * torch.log(t_next) / 3 + 2 * (
        scaled + torch.log1p(-torch.exp(-2 * scaled)) - math.log(2)
    )
    log_a, _, _, _, b_over_a, _ = coeff(state.t, p.mu, delta)
    theta = torch.expm1(log_a_next - log_a)
    b_next_over_a = (1 + theta) * r.square() / (4 * t_next.pow(delta))
    omega = (1 - b_next_over_a / b_over_a) / 2
    denominator = 1 + theta - omega
    prox_step = theta.square() / (2 * b_over_a * denominator)
    center = ((1 - omega) * state.x + theta * state.u) / denominator
    return center, prox_step


class OuterLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.raw_gamma = nn.Parameter(torch.zeros((), dtype=torch.double))
        self.raw_prediction = nn.Parameter(torch.zeros((), dtype=torch.double))

    def scales(self):
        # Each scale lies between half and twice its original value.
        gamma = self.config["gamma"] * torch.exp(math.log(2) * self.raw_gamma.tanh())
        prediction = self.config["prediction_tau"] * torch.exp(math.log(2) * self.raw_prediction.tanh())
        return gamma, prediction

    def split_candidate(self, ops, state):
        p = ops.p
        gamma_scale, prediction_scale = self.scales()
        gamma = gamma_scale / math.sqrt(p.mu * p.L)
        tau_prediction = prediction_scale / math.sqrt(p.L)
        center, step = differentiable_prediction(ops, state, self.config["delta"], tau_prediction)
        a, b = state.split.reshape((2, *p.shape)).unbind()
        rhs = a - gamma * b + gamma * ops.b + (gamma / step) * center
        s = ops.ifft(ops.fft(rhs) / (1 + gamma * ops.hessian_spectrum + gamma / step))
        z = soft_threshold(s + gamma * b, gamma * ops.penalty)
        q_h = b + (s - z) / gamma
        w = (a - z) / gamma + (center - s) / step + p.mu * (z - s)
        epsilon = (ops.epsilon_spectrum * ops.fft(z - s).abs().square()).sum()
        return z, q_h, w, epsilon, gamma, tau_prediction

    def extrapolate(self, state, z, q_h):
        output = torch.cat((z.flatten(), q_h.flatten()))
        memory = (state.memory + [(output, output - state.split)])[-(self.config["depth"] + 1):]
        if len(memory) == 1:
            return output, memory
        residuals = torch.stack([pair[1] for pair in memory])
        gram = residuals @ residuals.T
        reg = self.config["regularization"] * (gram.trace() / len(memory)).clamp_min(1e-30)
        eye = torch.eye(len(memory), dtype=z.dtype)
        weights = torch.linalg.solve(gram + reg * eye, torch.ones_like(gram[0]))
        weights = weights / weights.sum()
        if not torch.isfinite(weights).all().item() or weights.norm().item() > 10:
            return output, memory
        return weights @ torch.stack([pair[0] for pair in memory]), memory

    def forward(self, ops, state):
        clock = CertifiedClock(ops.p, self.config, state.t)
        minimum, safe_coefficients = clock.safe()
        z, q_h, w, epsilon, gamma, tau_prediction = self.split_candidate(ops, state)
        # The search is a hard branch. Backpropagation holds its decision fixed.
        clock.x, clock.u = state.x.detach().numpy(), state.u.detach().numpy()
        ratio, selected = clock.clock(z.detach().numpy(), w.detach().numpy(), epsilon.item(), minimum)
        fallback = not math.isfinite(ratio) or ratio > 1 - 1e-8
        if not fallback:
            tau, d = selected
            u, actual = self.correct(state, z, w, epsilon, d)
            fallback = not math.isfinite(actual) or actual > 1 or tau < minimum
        if fallback:
            tau, d = minimum, safe_coefficients
            y = self.center(state, d)
            gy = ops.grad(y)
            z = soft_threshold(y - d["lam"] * gy, d["lam"] * ops.penalty)
            q_h = (y - z) / d["lam"] - gy
            w = ops.grad(z) + q_h
            epsilon = z.new_zeros(())
            u, actual = self.correct(state, z, w, epsilon, d)
            if not math.isfinite(actual) or actual > 1:
                raise ArithmeticError(f"Guaranteed step failed the certificate: {actual}")
            split = torch.cat((z.flatten(), q_h.flatten()))
            memory = []
        else:
            split, memory = self.extrapolate(state, z, q_h)
        diagnostics = dict(tau=tau, t=state.t + tau, safe_tau=minimum, ratio=actual,
                           Q_over_A=d["Q"], K_eff_over_A=d["Keff"], epsilon=epsilon.item(),
                           fallback=bool(fallback), gamma=gamma.item(),
                           prediction_tau=tau_prediction.item(), log_a=d["logAp"])
        return State(z, u, state.t + tau, split, memory), diagnostics

    @staticmethod
    def center(state, d):
        return ((1 - d["omega"]) * state.x + d["theta"] * state.u) / d["den"]

    def correct(self, state, z, w, epsilon, d):
        residual = w + (z - self.center(state, d)) / d["lam"]
        temporary = z + (z - state.x) / d["theta"]
        left = d["ba"] * d["chi"] * d["alpha"] ** 2 * residual.square().sum()
        left = left + (1 + d["theta"]) * epsilon
        right = self.config["sigma"] ** 2 * (
            d["ba"] * (temporary - state.u).square().sum()
            + d["Keff"] * (z - state.x).square().sum()
        )
        left, right = left.item(), right.item()
        ratio = left / right if right > 0 else (0. if left == 0 else math.inf)
        return temporary - d["alpha"] * residual, ratio


class UnrolledSplit(nn.Module):
    def __init__(self, depth=20, config=None):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be positive")
        self.config = frozen_config() if config is None else dict(config)
        self.layers = nn.ModuleList(OuterLayer(self.config) for _ in range(depth))

    @classmethod
    def from_checkpoint(cls, path):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(saved["depth"], saved["config"])
        model.load_state_dict(saved["state_dict"])
        return model.eval()

    def forward(self, problem):
        ops = ImageOperators(problem)
        x0 = torch.from_numpy(problem.x0)
        delta = self.config["delta"]
        t0 = max(1 / math.sqrt(problem.mu), 2 ** (1 / delta),
                 2 * delta / (3 * math.sqrt(problem.mu)))
        state = State(x0, x0, t0, torch.cat((x0.flatten(), torch.zeros_like(x0).flatten())))
        states = [state]
        diagnostics = []
        for layer in self.layers:
            state, info = layer(ops, state)
            states.append(state)
            diagnostics.append(info)
        return states, diagnostics
