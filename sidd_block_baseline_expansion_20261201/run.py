"""Matched SIDD block-inpainting benchmark, run once per scene and regime."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image
from scipy.fft import irfft2, rfft2
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
sys.path.insert(0, str(OUT / "recent_baselines_20261020"))
from recent_methods import Oracle, State, create

SCENES = {"strong": (2, 3, 6, 7), "convex": (4, 5, 8, 10)}
BUDGETS = (5, 10, 20)
CAP = 160
INTERNAL = ("sr2", "split", "learned")
BASELINES = {
    "strong": ("FISTA-SC", "ISTA", "M-APM", "AdProxBB", "ABF-SC", "B-adaPG"),
    "convex": ("PDHG", "FISTA", "M-APM", "AC-FGM", "GPGM", "B-adaPG"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


class OracleProblem:
    def __init__(self, problem, mu):
        self.problem = problem
        self.mu = mu
        self.L = problem.L
        self.x0 = torch.from_numpy(problem.x0).reshape(1, -1)
        self.penalty = torch.from_numpy(problem.penalty).reshape(1, -1)

    def grad(self, x, ids):
        return torch.from_numpy(self.problem.grad(x.numpy().reshape(self.problem.shape))).reshape_as(x)

    def prox(self, x, t, ids):
        return x - torch.clamp(x, min=-t*self.penalty, max=t*self.penalty)

    def h(self, x, ids):
        return (x.abs()*self.penalty).sum(dim=1, keepdim=True)

    def f(self, x, ids):
        point = x.numpy().reshape(self.problem.shape)
        b = self.problem.b
        return torch.tensor([[float(np.vdot(point, self.problem.grad(point)-b))/2]], dtype=x.dtype)

    def breg(self, d, ids):
        direction = d.numpy().reshape(self.problem.shape)
        return torch.tensor([[float(np.vdot(direction, self.problem.hessian(direction)))/2]], dtype=d.dtype)


class ISTA(State):
    def update(self):
        oracle = self.o
        ids = oracle.ids()
        step = 1/oracle.L
        return self.finish(oracle.prox(self.x-step*oracle.grad(self.x, ids), step, ids))


class FISTA(State):
    def __init__(self, oracle, strong, restart=False):
        super().__init__(oracle)
        self.y = self.x
        self.t = 1.
        self.restart = restart
        q = math.sqrt(oracle.p.mu / oracle.L)
        self.fixed_momentum = (1-q)/(1+q) if strong else None

    def update(self):
        oracle = self.o
        ids = oracle.ids()
        step = 1/oracle.L
        new = oracle.prox(self.y-step*oracle.grad(self.y, ids), step, ids)
        momentum = self.fixed_momentum
        if momentum is None:
            t_new = (1+math.sqrt(1+4*self.t**2))/2
            momentum, self.t = (self.t-1)/t_new, t_new
            if self.restart and torch.sum((self.y-new)*(new-self.x)).item() > 0:
                momentum, self.t = 0., 1.
        self.y = new+momentum*(new-self.x)
        return self.finish(new)


class ADMM:
    def __init__(self, problem, spectrum, penalty=.5):
        self.p = problem
        self.z = problem.x0.copy()
        self.u = np.zeros_like(self.z)
        self.penalty = penalty
        self.inverse = 1/(spectrum+penalty)
        self.fft_rhs = rfft2(problem.b)

    def update(self):
        p, r = self.p, self.penalty
        x = irfft2((self.fft_rhs + r*rfft2(self.z-self.u))*self.inverse, s=p.shape)
        point = x+self.u
        self.z = p.prox(point, 1/r)
        self.u = point-self.z
        return self.z


class PDHG:
    """Chambolle–Pock splitting of the weighted periodic image gradient."""
    def __init__(self, problem):
        self.p = problem
        self.x = problem.x0.copy()
        self.extrapolated = self.x
        self.dual_row = np.zeros_like(self.x)
        self.dual_col = np.zeros_like(self.x)
        self.step = .99 / math.sqrt(2.)

    def update(self):
        step = self.step
        point = self.extrapolated
        grad_row = .5 * (np.roll(point, -1, axis=0) - point)
        grad_col = .5 * (np.roll(point, -1, axis=1) - point)
        self.dual_row = (self.dual_row + step*grad_row) / (1 + step)
        self.dual_col = (self.dual_col + step*grad_col) / (1 + step)
        adjoint = .5 * (np.roll(self.dual_row, 1, axis=0) - self.dual_row
                       + np.roll(self.dual_col, 1, axis=1) - self.dual_col)
        new = self.p.prox(self.x - step*(adjoint-self.p.b), step)
        self.extrapolated = 2*new - self.x
        self.x = new
        return new


def scene_inputs(scene, common):
    protocol_path = OUT / "sidd_pixel_inpainting_20261129" / "protocol.json"
    plan = read_json(protocol_path)
    capture = plan["captures"][scene-1]
    clean, metadata = common.load_capture(capture, plan["size"])
    archived = read_json(protocol_path.parent / "cases" / f"{scene:02}_block" / "summary.json")
    assert metadata["source_sha256"] == archived["source_sha256"]
    assert list(metadata["crop"]) == archived["crop"]
    seed = archived["mask_seed"]
    rng = np.random.default_rng(seed)
    blocks = np.zeros((clean.shape[0]//4, clean.shape[1]//4), dtype=bool)
    blocks.flat[rng.choice(blocks.size, round(.4*blocks.size), replace=False)] = True
    observed = blocks.repeat(4, 0).repeat(4, 1)
    return clean, observed, metadata, seed, plan


def load(regime, scene):
    if regime == "strong":
        sys.path.insert(0, str(OUT / "sidd_block_inpainting_noaa_20261130"))
        import run_ablation as adapter
        core = adapter.original
        clean, observed, metadata, seed, plan = scene_inputs(scene, core)
        p = core.Inpainting(clean, observed)
        ref = core.Reference(p)
        checkpoint = core.CHECKPOINT
        assert core.sha(checkpoint) == read_json(adapter.HERE/"protocol.json")["checkpoint_sha256"]
        layers = {
            "split": adapter.PlainSplit(plan["split"]).eval(),
            "learned": adapter.LearnedSplitNoAA("residual_inverse").eval(),
            "sr2": None,
        }

        def trace(method, folder, cap, budgets):
            mapping = {"sr2": "sr2", "split": "split_aa", "learned": "learned"}
            return core.trace(p, ref, mapping[method], layers[method], folder, cap,
                              split_layer=layers[method], budgets=(0, *budgets))

        def metric(frame):
            return core.metrics(frame, p)

        files = {"sr2": "sr2", "split": "split_aa", "learned": "learned"}
        spectrum = p.power+p.ridge
    else:
        sys.path.insert(0, str(OUT / "sidd_general_convex_block_20261201"))
        import pilot as adapter
        core = adapter.gc
        clean, observed, metadata, seed, plan = scene_inputs(scene, core_for_images(core))
        p = adapter.Inpainting(clean, observed)
        ref = adapter.Reference(p)
        checkpoint = adapter.HERE/"block_residual.pt"
        assert core.sha(checkpoint) == read_json(adapter.HERE/"training.json")["checkpoint_sha256"]
        layers = {"learned": core.Split().eval()}
        core.metrics = adapter.quality

        def trace(method, folder, cap, budgets):
            core.BUDGETS = (0, *budgets)
            return core.trace(p, ref, files[method], layers["learned"], folder, cap)

        def metric(frame):
            return adapter.quality(frame, p, ref)

        files = {"sr2": "sr2", "split": "split_noaa", "learned": "learned_noaa"}
        spectrum = p.spectrum
    layers["learned"].load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"])
    metadata.update(mask_seed=seed, observed_fraction=float(observed.mean()),
                    reference_uncertainty=float(ref.cert/ref.denominator),
                    checkpoint_sha256=core.sha(checkpoint))
    return p, ref, core, metric, trace, files, spectrum, metadata


def core_for_images(core):
    class Images:
        @staticmethod
        def load_capture(capture, size):
            clean, crop, dim, digest = core.load_photo(capture, size)
            return clean, dict(source=capture, source_sha256=digest, crop=crop, native_shape=dim)

    return Images


def baseline(p, ref, core, metric, regime, method, spectrum, folder, cap, budgets):
    start = perf_counter()
    if method == "ADMM":
        rho = read_json(HERE / "admm_configuration.json")[regime]
        algorithm = ADMM(p, spectrum, rho)
    elif method == "PDHG":
        algorithm = PDHG(p)
    else:
        oracle = Oracle(OracleProblem(p, getattr(p, "mu", 0.)))
        if method == "ISTA":
            algorithm = ISTA(oracle)
        elif method.startswith("FISTA"):
            algorithm = FISTA(oracle, strong=regime == "strong", restart=method == "FISTA-R")
        else:
            name = "ABF" if method == "ABF-SC" else method
            # ABF's initialization proximal-gradient update counts as iteration 1.
            algorithm = create(name, oracle)
    elapsed = perf_counter()-start
    position = p.x0
    rows, snapshots = [], []
    for k in range(cap+1):
        if k:
            start = perf_counter()
            position = algorithm.update()
            if isinstance(position, torch.Tensor):
                position = position.numpy().reshape(p.shape)
            elapsed += perf_counter()-start
        gap = ref.upper(p, position)/ref.denominator
        assert np.isfinite(gap) and gap >= 0, (method, k, gap)
        rows.append(dict(k=k, seconds=elapsed, gap_upper=gap))
        if k in budgets:
            frame = p.frame(position)
            scores = metric(frame)
            snapshots.append(dict(k=k, **scores))
            core.save_frame(folder/f"frame_{k:03}.png", frame)
        if k >= max(budgets) and gap <= 1e-9:
            break
    write_csv(folder/"curve.csv", rows)
    write_csv(folder/"quality.csv", snapshots)
    if method == "ADMM":
        return dict(rho=rho, fft_pairs=k, precompute_forward_ffts=1)
    if method == "PDHG":
        return dict(primal_dual_step=algorithm.step, gradient_adjoint_pairs=k, primal_dual_prox_pairs=k)
    return dict(gradient_prox_objective_h=algorithm.o.count[0].tolist())


def run(regime, scene, cap, budgets, root, size=None, only=None):
    if size:
        raise ValueError("The benchmark uses the native 1792 x 1792 crop.")
    p, ref, core, metric, trace, files, spectrum, metadata = load(regime, scene)
    folder = root/regime/f"S{scene:02}"
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in (("reference", p.clean), ("input", p.frame(p.x0))):
        if not (folder/f"{name}.png").exists():
            core.save_frame(folder/f"{name}.png", frame)
    Image.fromarray(p.observed).save(folder/"mask.png")
    metadata.update(shape=p.shape, mu=getattr(p, "mu", 0.), L=p.L, budgets=budgets, cap=cap)
    core.write_json(folder/"instance.json", metadata)
    methods = (*INTERNAL, *BASELINES[regime])
    # Rotate the sequence between scenes with a frozen order.
    rotation = SCENES[regime].index(scene) * 2
    methods = methods[rotation:] + methods[:rotation]
    for method in methods:
        if only is not None and method not in only:
            continue
        dest = folder/method
        dest.mkdir(exist_ok=True)
        if (dest/"done.json").exists():
            continue
        print(f"{regime} S{scene:02} starting {method}", flush=True)
        if method in INTERNAL:
            details = trace(method, dest, cap, budgets)
            prefix = files[method]
            (dest/f"{prefix}_curve.csv").replace(dest/"curve.csv")
            (dest/f"{prefix}_quality.csv").replace(dest/"quality.csv")
            for k in budgets:
                (dest/f"{prefix}_{k:03}.png").replace(dest/f"frame_{k:03}.png")
        else:
            details = baseline(p, ref, core, metric, regime, method, spectrum, dest, cap, budgets)
        details["method"] = method
        core.write_json(dest/"done.json", details)
        print(f"{regime} S{scene:02} completed {method}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("regime", choices=BASELINES)
    parser.add_argument("scene", type=int)
    parser.add_argument("--cap", type=int, default=CAP)
    parser.add_argument("--root", type=Path, default=HERE/"runs")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if args.scene not in SCENES[args.regime]:
        parser.error(f"scenes for {args.regime}: {', '.join(map(str, SCENES[args.regime]))}")
    run(args.regime, args.scene, 2 if args.smoke else args.cap, (1, 2) if args.smoke else BUDGETS,
        args.root, only=args.only)


if __name__ == "__main__":
    main()
