"""Certified general-convex super-resolution on native SIDD photographs."""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sidd_motion_deblur_20261128"))
from benchmark import (CAPTURES, IDS, METHODS, Y_WEIGHTS, LearnedLayer,
                       Image, np, quality, save_frame, sha, torch, write_csv, write_json)
from unrolled import CertifiedClock, OuterLayer, State
from scipy.fft import irfft2, rfft2
from scipy.ndimage import laplace
from scipy.sparse.linalg import cg, LinearOperator

SIZE = 1792
BORDER = 32
MODES = {"x4": 4, "x8": 8}
SMOOTH = .25
PENALTY = 10.
SEED = 20261130
BUDGETS = (0, 1, 2, 3, 5, 10, 20, 40)
THRESHOLDS = (2, 4, 6, 8)
CAP = 160
STOP = 1e-9
TRAIN = ("astronaut", "retina", "hubble_deep_field", "horse")
VALIDATION = ("camera", "page")
CHECKPOINT = HERE / "sr_residual.pt"
CONFIG = dict(delta=1., t0=2., gamma=8., prediction_tau=4., max_tau=16.,
              sigma=.9999, clock_grid=17, depth=2, regularization=1e-8)
POLICY = dict(cutoff=50, period=1)


def dot(a, b):
    return float(np.vdot(a, b))


def average(x, block):
    height, width = x.shape
    grid = x.reshape(height//block, block, width//block, block)
    if isinstance(x, torch.Tensor):
        return grid.mean(dim=(1, 3))
    return grid.mean(axis=(1, 3))


def lift(x, block):
    if isinstance(x, torch.Tensor):
        return x.repeat_interleave(block, 0).repeat_interleave(block, 1)
    return x.repeat(block, axis=0).repeat(block, axis=1)


class SuperResolution:
    def __init__(self, clean, block):
        self.clean, self.block = clean, block
        self.shape, self.N = clean.shape, clean.size
        self.low = average(clean, block)
        self.observation = lift(self.low, block)
        self.x0 = np.zeros_like(clean)
        self.b = -self.hessian(self.observation)
        self.L = 8*SMOOTH
        fy = np.arange(self.shape[0]) / self.shape[0]
        fx = np.arange(self.shape[1]//2+1) / self.shape[1]
        self.spectrum = 4*SMOOTH*(np.sin(np.pi*fy[:, None])**2 + np.sin(np.pi*fx)**2)
        self.slices = (np.s_[:, :],)

    def hessian(self, z):
        return -SMOOTH*laplace(z, mode="wrap")

    def grad(self, z):
        return self.hessian(z) - self.b

    def project(self, z):
        return z - lift(average(z, self.block), self.block)

    def prox(self, z, step):
        mean = average(z, self.block)
        threshold = step*PENALTY/self.block
        if isinstance(z, torch.Tensor):
            removed = mean.clamp(-threshold, threshold)
        else:
            removed = np.clip(mean, -threshold, threshold)
        return z - lift(removed, self.block)

    def frame(self, z):
        return self.observation + z

    def objective(self, z):
        x = self.frame(z)
        return .5*dot(x, self.hessian(x)) + PENALTY*self.block*np.abs(average(z, self.block)).sum()

    def synthesis(self, z):
        return z


class Reference:
    """Projected CG on the block-average constraints with a feasible dual."""
    def __init__(self, p):
        def matvec(flat):
            z = flat.reshape(p.shape)
            projected = p.project(z)
            return (p.project(p.hessian(projected)) + z-projected).ravel()

        operator = LinearOperator((p.N, p.N), matvec=matvec, dtype=np.float64)
        self.iterations = 0

        def count(_):
            self.iterations += 1

        z, status = cg(operator, p.project(p.b).ravel(), rtol=2e-11, maxiter=400, callback=count)
        if status:
            raise ArithmeticError(f"Projected CG status {status}")
        self.x = p.project(z.reshape(p.shape))
        dual = -p.block*average(p.grad(self.x), p.block)
        dual -= dual.mean()
        # Enforce the Fourier zero-mode constraint in stored arithmetic.
        dual.flat[-1] -= dual.sum(dtype=np.float64)
        self.box_max = float(np.max(np.abs(dual)))
        if self.box_max >= PENALTY:
            raise ArithmeticError((self.box_max, PENALTY))
        self.dual = dual
        rhs = rfft2(p.b-lift(dual/p.block, p.block), workers=1)
        rhs[0, 0] = 0.
        spectrum = p.spectrum.copy()
        spectrum[0, 0] = 1.
        self.center = irfft2(rhs/spectrum, s=p.shape, workers=1)
        self.cert = self.upper(p, self.x, feasible=True)
        self.denominator = self.upper(p, p.x0, feasible=True)-self.cert
        if self.denominator <= 0 or self.cert/self.denominator > 1e-11:
            raise ArithmeticError((self.cert, self.denominator))

    def upper(self, p, z, feasible=False):
        d = z-self.center
        value = .5*dot(d, p.hessian(d))
        if not feasible:
            q = p.block*average(z, p.block)
            value += float((PENALTY*np.abs(q)-q*self.dual).sum())
        return max(0., value)


def coefficients(t, tau, delta):
    a = delta/3
    exponent = a+2
    change = math.log1p(tau/t)
    theta = math.expm1(exponent*change)
    dchi = math.expm1(-2*a*change)
    chi = 1+dchi
    omega = -dchi/2
    ba = exponent**2/(4*t**(2+delta))
    ca = a*ba/exponent
    q = (ba+ca)*dchi
    # This expression avoids cancellation as tau/t tends to zero.
    h = ca*(math.expm1(exponent*change)/(exponent*change)
            - math.expm1(-2*a*change)/(-2*a*change))*(exponent*change/theta)
    keff = ca+h*h/q
    den = 1+theta-omega
    lam = theta**2/(2*ba*den)
    alpha = theta/(2*ba*chi)
    fb_bound = ba*chi*(alpha/den)**2*(theta**2/ba+omega**2/keff) if keff > 0 else math.inf
    return dict(theta=theta, chi=chi, omega=omega, ba=ba, Q=q, Keff=keff, den=den,
                lam=lam, alpha=alpha, fb_bound=fb_bound, valid=q < 0 and keff > 0,
                logAp=exponent*math.log(t+tau))


class GeneralClock(CertifiedClock):
    def coefficients(self, tau):
        return coefficients(self.t, tau, self.delta)


class Operators:
    def __init__(self, p):
        self.p = p
        self.b = torch.from_numpy(p.b)
        self.spectrum = torch.from_numpy(p.spectrum)

    def grad(self, x):
        return SMOOTH*(4*x-sum(x.roll(step, axis)
                               for axis in (0, 1) for step in (-1, 1)))-self.b

    def eps(self, diff):
        return .5*SMOOTH*sum((diff-diff.roll(1, axis)).square().sum() for axis in (0, 1))


class Split(LearnedLayer):
    def __init__(self, config=CONFIG, anderson=False):
        super().__init__("residual_inverse")
        self.config = dict(config)
        self.use_anderson = anderson

    def gamma(self, p):
        return self.config["gamma"]/p.L

    def time_feature(self, p, t):
        return min(t/(20*self.config["t0"]), 3)

    def split_candidate(self, ops, state, clock):
        p = ops.p
        gamma = self.gamma(p)
        d = clock.coefficients(self.config["prediction_tau"]/math.sqrt(p.L))
        y, lam = self.center(state, d), d["lam"]
        a, b = state.split.reshape((2, *p.shape)).unbind()
        rhs = a-gamma*b+gamma*ops.b+(gamma/lam)*y
        s = torch.fft.irfft2(torch.fft.rfft2(rhs)/(1+gamma*ops.spectrum+gamma/lam), s=p.shape)
        z = p.prox(s+gamma*b, gamma)
        qh = b+(s-z)/gamma
        w = (a-z)/gamma+(y-s)/lam
        return s, z, qh, w, ops.eps(z-s)

    def extrapolate(self, state, z, q_h):
        if self.use_anderson:
            split, memory = OuterLayer.extrapolate(self, state, z, q_h)
        else:
            output = torch.cat((z.flatten(), q_h.flatten()))
            memory = (state.memory + [(output, output-state.split)])[-(self.config["depth"]+1):]
            split = output
        if self.active and self.kind == "residual_inverse":
            split = self.residual_update(self._ops, state, split, memory)
        return split, memory

    def forward(self, ops, state):
        self._ops = ops
        p = ops.p
        clock = GeneralClock(p, self.config, state.t)
        safe_tau, safe = clock.safe()
        _, z, qh, w, epsilon = self.split_candidate(ops, state, clock)
        clock.x, clock.u = state.x.detach().numpy(), state.u.detach().numpy()
        estimate, selected = clock.clock(z.detach().numpy(), w.detach().numpy(), epsilon.item(), safe_tau)
        fallback = selected is None or not math.isfinite(estimate) or estimate > 1-1e-8
        if not fallback:
            tau, d = selected
            u, ratio = self.correct(state, z, w, epsilon, d)
            fallback = not math.isfinite(ratio) or ratio > 1 or tau < safe_tau
        if fallback:
            tau, d = safe_tau, safe
            y = self.center(state, d)
            gy = ops.grad(y)
            z = p.prox(y-d["lam"]*gy, d["lam"])
            qh = (y-z)/d["lam"]-gy
            w = ops.grad(z)+qh
            u, ratio = self.correct(state, z, w, z.new_zeros(()), d)
            if not math.isfinite(ratio) or ratio > 1:
                raise ArithmeticError(f"Safe step failed with ratio {ratio}")
            split, history = torch.cat((z.flatten(), qh.flatten())), []
        else:
            split, history = self.extrapolate(state, z, qh)
        return State(z, u, state.t+tau, split, history), dict(
            tau=tau, safe_tau=safe_tau, q=d["Q"], keff=d["Keff"], ratio=ratio, fallback=bool(fallback))


def initial(p, config):
    x = torch.from_numpy(p.x0)
    return State(x, x, config["t0"], torch.cat((x.flatten(), torch.zeros_like(x).flatten())))


class SR2:
    """SR2 with mu=0, using the same composite objective and exact prox."""
    def __init__(self, p):
        self.p = p
        self.x = self.u = p.x0
        self.A = 0.

    def step(self):
        p, A = self.p, self.A
        Ap = A+(1+math.sqrt(2*p.L*A+1))/p.L
        theta = (Ap-A)/Ap
        eta = .5*(Ap-A)*theta
        center = self.x+theta*(self.u-self.x)
        xn = p.prox(center-eta*p.grad(center), eta)
        self.u = xn+(A/(Ap-A))*(xn-self.x)
        self.x, self.A = xn, Ap
        return xn


class TrainingCase:
    def __init__(self, p):
        self.problem = p
        ref = Reference(p)
        self.center = torch.from_numpy(ref.center)
        self.dual = torch.from_numpy(ref.dual)
        self.normalizer = ref.denominator

    def gap(self, z):
        p = self.problem
        diff = z-self.center
        q = p.block*average(z, p.block)
        value = .5*SMOOTH*sum((diff-diff.roll(1, d)).square().sum() for d in (0, 1))
        return (value+(PENALTY*q.abs()-q*self.dual).sum())/self.normalizer


def examples(names, rng, train):
    cases = []
    for name in names:
        with np.load(HERE.parent/"iteration_learning_20261125"/f"{name}_512_problem.npz") as data:
            clean = data["clean"]
        for block in MODES.values():
            for n in ((64, 80, 96) if train else (96,)):
                for _ in range(128):
                    row, col = (rng.integers(0, d+1-n) for d in clean.shape)
                    patch = clean[row:row+n, col:col+n]
                    if average(patch, block).std() > .003:
                        break
                else:
                    raise ArithmeticError(f"Could not find a textured patch in {name}")
                cases.append(TrainingCase(SuperResolution(patch, block)))
    return cases


def trajectory_loss(layer, example, depth):
    p = example.problem
    ops, state = Operators(p), initial(p, layer.config)
    losses = []
    for k in range(1, depth+1):
        state, _ = layer(ops, state)
        if k in (3, 5, 10, depth):
            losses.append(example.gap(state.x).clamp_min(1e-14).log())
    return torch.stack(losses).mean()


def fit(updates):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    train, val = examples(TRAIN, rng, True), examples(VALIDATION, rng, False)
    layer = Split()
    optimizer = torch.optim.Adam(layer.net.parameters(), lr=.001)

    @torch.no_grad()
    def evaluate():
        return float(np.mean([trajectory_loss(layer, ex, 20).item() for ex in val]))

    best = initial_score = evaluate()
    best_at, snapshot, history = 0, copy.deepcopy(layer.state_dict()), []
    begin = perf_counter()
    print(f"Training {len(train)} patches, validation {len(val)}, initial {best:.6f}", flush=True)
    for k in range(1, updates+1):
        optimizer.zero_grad(set_to_none=True)
        loss = trajectory_loss(layer, train[int(rng.integers(len(train)))], int(rng.choice((10, 15, 20))))
        if loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layer.net.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
        if k % 20 == 0 or k == updates:
            score = evaluate()
            history.append(dict(update=k, score=score, seconds=perf_counter()-begin))
            if score < best:
                best, best_at, snapshot = score, k, copy.deepcopy(layer.state_dict())
            print(f"update {k}: {score:.6f}, best {best:.6f}", flush=True)
    torch.save(dict(state_dict=snapshot, best_update=best_at, config=CONFIG), CHECKPOINT)
    write_json(HERE/"training.json", dict(seed=SEED, initial=initial_score, best=best, best_update=best_at,
        updates=updates, training_seconds=perf_counter()-begin, train_names=TRAIN, val_names=VALIDATION,
        train_examples=len(train), val_examples=len(val), parameters=sum(x.numel() for x in layer.net.parameters()),
        checkpoint_sha256=sha(CHECKPOINT), history=history))


def metrics(image, p, reference):
    scores = quality(image, p.clean, BORDER)
    crop = (slice(BORDER, -BORDER),)*2
    grad = np.hypot(*(np.gradient(p.clean[crop])))
    edge = grad >= np.quantile(grad, .9)
    error = np.abs(np.clip(image[crop], 0, 1)-p.clean[crop])
    return dict(**scores, edge_mae=float(error[edge].mean()),
                lr_rmse=float(np.mean((average(image, p.block)-p.low)**2)**.5),
                optimum_rmse=float(np.mean((image-p.frame(reference.x))**2)**.5))


@torch.no_grad()
def trace(p, ref, method, layer, root, cap, keep_frames=True):
    start = perf_counter()
    sr2 = SR2(p) if method == "sr2" else None
    learned_method = method.startswith("learned")
    no_anderson = method.endswith("_noaa")
    solver = layer if learned_method else Split(anderson=not no_anderson).eval() if sr2 is None else None
    state, ops = None, None
    if solver is not None:
        # The final learned method uses the residual policy without AA.
        # AA remains available explicitly for the split_aa baseline.
        solver.use_anderson = method == "split_aa" and not no_anderson
        state, ops = initial(p, solver.config), Operators(p)
        solver.network_calls = 0
    elapsed = perf_counter()-start
    exponent = 2+CONFIG["delta"]/3
    weight_b = exponent**2/4
    weight_c = (CONFIG["delta"]/3)*exponent/4
    rows, scores = [], []
    previous = math.inf
    previous_roundoff = 0.
    for k in range(cap+1):
        z, info = p.x0, {}
        if k:
            start = perf_counter()
            if sr2 is None:
                solver.active = learned_method and k <= POLICY["cutoff"]
                state, info = solver(ops, state)
                z = state.x.numpy()
            else:
                z = sr2.step()
            elapsed += perf_counter()-start
        upper = ref.upper(p, z)
        gap = upper/ref.denominator
        energy = roundoff = None
        if state is not None:
            dx, du = z-ref.x, state.u.numpy()-ref.x
            energy = state.t**exponent*(upper-ref.cert) + state.t**(-2*CONFIG["delta"]/3)*(
                weight_b*dot(du, du)+weight_c*dot(dx, dx))
            # Summing a block and subtracting its mean in the prox leaves
            # floating-point remainders in the L1 term even at exact feasibility.
            sum_terms = p.block**2+4
            roundoff = (state.t**exponent * 4*np.finfo(np.float64).eps * sum_terms *
                        (PENALTY+ref.box_max)*np.abs(z).sum()/p.block)
            if info:
                assert 0 <= info["ratio"] <= 1 and info["tau"] >= info["safe_tau"] > 0
                assert info["q"] < 0 < info["keff"]
                assert energy <= previous*(1+1e-6)+previous_roundoff+roundoff+1e-14, (
                    method, k, energy, previous, roundoff)
            previous, previous_roundoff = energy, roundoff
        rows.append(dict(k=k, seconds=elapsed, gap_upper=gap, gap_lower=max(0., gap-ref.cert/ref.denominator),
                         t=state.t if state else None, tau=info.get("tau"), safe_tau=info.get("safe_tau"),
                         ratio=info.get("ratio"), q=info.get("q"), keff=info.get("keff"), energy=energy,
                         energy_roundoff=roundoff,
                         fallback=info.get("fallback"), network_calls=solver.network_calls if solver else 0))
        if keep_frames and k in BUDGETS:
            image = p.frame(z)
            scores.append(dict(k=k, **metrics(image, p, ref)))
            if k:
                save_frame(root/f"{method}_{k:03}.png", image)
        if k >= max(BUDGETS) and gap <= STOP:
            break
    persistent = np.maximum.accumulate([r["gap_upper"] for r in rows][::-1])[::-1]
    hits = {}
    for threshold in THRESHOLDS:
        index = np.flatnonzero(persistent <= 10.**-threshold)
        reached = rows[int(index[0])] if len(index) else {}
        hits[str(threshold)] = dict(k=reached.get("k"), seconds=reached.get("seconds"))
    result = dict(method=method, steps=k, seconds=elapsed, final_gap=gap, hits=hits,
                  fallbacks=sum(r["fallback"] is True for r in rows), network_calls=rows[-1]["network_calls"],
                  max_ratio=max(r["ratio"] or 0. for r in rows))
    if root is not None:
        write_csv(root/f"{method}_curve.csv", rows)
        write_csv(root/f"{method}_quality.csv", scores)
    return result


def load_photo(capture, size):
    source = CAPTURES/capture/"GT_SRGB_010.PNG"
    with Image.open(source) as image:
        width, height = image.size
        col, row = (width-size)//2, (height-size)//2
        assert col >= 0 and row >= 0
        crop = (col, row, col+size, row+size)
        clean = np.asarray(image.crop(crop).convert("RGB")) @ Y_WEIGHTS
    return clean, crop, (width, height), sha(source)


def protocol():
    return dict(dataset="SIDD clean sRGB", captures=IDS, size=SIZE, border=BORDER, modes=MODES,
                budgets=BUDGETS, thresholds=THRESHOLDS, smooth=SMOOTH, penalty=PENALTY, mu=0,
                maximum_steps=CAP, final_relative_gap=STOP, seed=SEED, split=CONFIG, learned_policy=POLICY,
                training_updates=200, primary_cases=("02_x8", "06_x4", "09_x8"), primary_budget=5)


def run(args):
    layer = Split().eval()
    payload = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    assert payload["config"] == CONFIG
    layer.load_state_dict(payload["state_dict"])
    size = args.size or SIZE
    output = HERE/"aa_ablation" if args.aa_ablation else HERE
    root = output/("pilot" if args.size else "cases")
    cap = args.cap or CAP
    for scene, capture in enumerate(IDS, 1):
        if args.scene and scene not in args.scene:
            continue
        clean, crop, dimensions, digest = load_photo(capture, size)
        for mode, block in MODES.items():
            if args.mode and mode not in args.mode:
                continue
            tag = f"{scene:02}_{mode}"
            path = root/tag
            path.mkdir(parents=True, exist_ok=True)
            if (path/"summary.json").is_file():
                continue
            p = SuperResolution(clean, block)
            begin = perf_counter()
            ref = Reference(p)
            print(tag, "reference", ref.iterations, ref.cert/ref.denominator, perf_counter()-begin, flush=True)
            for name, frame in (("clean", clean), ("observation", p.observation), ("optimum", p.frame(ref.x)),
                                ("low_resolution", p.low)):
                save_frame(path/f"{name}.png", frame)
            methods = ["split_noaa", "learned_noaa"] if args.aa_ablation else list(METHODS)
            random.Random(SEED+100*scene+block).shuffle(methods)
            result = []
            for method in methods:
                entry = trace(p, ref, method, layer, path, cap)
                print(tag, entry, flush=True)
                result.append(entry)
            write_json(path/"summary.json", dict(case=tag, scene=scene, mode=mode, block=block,
                source=capture, source_sha256=digest, checkpoint_sha256=sha(CHECKPOINT), crop=crop, dimensions=dimensions,
                reference_steps=ref.iterations, reference_dual_max=ref.box_max,
                reference_uncertainty=ref.cert/ref.denominator, optimum=metrics(p.frame(ref.x), p, ref), results=result))


def verify():
    rng = np.random.default_rng(SEED)
    p = SuperResolution(rng.random((64, 64)), 8)
    ref = Reference(p)
    x = rng.normal(size=p.shape)
    ops, state, solver = Operators(p), initial(p, CONFIG), Split()
    z = torch.from_numpy(x)
    grad_error = np.max(np.abs(ops.grad(z).numpy()-p.grad(x)))
    prox_error = np.max(np.abs(p.prox(z, .25).numpy()-p.prox(x, .25)))
    clock = GeneralClock(p, CONFIG, state.t)
    s, candidate, qh, w, eps = solver.split_candidate(ops, state, clock)
    s, candidate, qh, w = (v.numpy() for v in (s, candidate, qh, w))
    w_error = np.max(np.abs(w-p.grad(s)-qh))
    diff = candidate-s
    eps_error = abs(eps.item()-.5*dot(diff, p.hessian(diff)))
    direct_gap = p.objective(x)-p.objective(ref.x)
    gap_error = abs(ref.upper(p, x)-ref.cert-direct_gap)
    shifts = [p.objective(p.x0+c) for c in (.01, .02, .03)]
    affine_error = abs(shifts[0]+shifts[2]-2*shifts[1])
    kkt_error = np.max(np.abs(p.project(p.grad(ref.x))))
    assert max(grad_error, prox_error, w_error, eps_error, gap_error, affine_error, kkt_error) < 1e-8
    for t in (2., 10., 100., 1000.):
        for tau in (.01, .1, .7, 4.):
            d = coefficients(t, tau, CONFIG["delta"])
            aa = CONFIG["delta"]/3
            direct = aa*d["ba"]/(aa+2)-d["ba"]*d["omega"]/d["theta"]
            assert abs(d["Keff"]-(aa*d["ba"]/(aa+2)+direct**2/d["Q"])) < 1e-14
    report = dict(gradient_max_error=float(grad_error), prox_max_error=float(prox_error),
                  weak_gradient_max_error=float(w_error), epsilon_absolute_error=eps_error,
                  direct_vs_dual_gap_absolute_error=float(gap_error), affine_midpoint_error=float(affine_error),
                  reference_projected_gradient_max=float(kkt_error), reference_dual_max=ref.box_max,
                  reference_relative_uncertainty=ref.cert/ref.denominator)
    print(report, flush=True)
    write_json(HERE/"implementation_check.json", report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "train", "test"))
    parser.add_argument("--scene", type=int, choices=range(1, len(IDS)+1), action="append")
    parser.add_argument("--mode", choices=tuple(MODES), action="append")
    parser.add_argument("--size", type=int)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--aa-ablation", action="store_true")
    args = parser.parse_args()
    if args.size:
        assert args.action == "test" and args.size >= 192 and args.size % 16 == 0
    if args.cap:
        assert args.action == "test" and args.cap >= max(BUDGETS)
    if args.action == "verify":
        verify()
    elif args.action == "train":
        fit(protocol()["training_updates"])
    else:
        filepath = HERE/"protocol.json"
        if filepath.exists():
            assert json.loads(filepath.read_text(encoding="utf-8")) == json.loads(json.dumps(protocol()))
        else:
            write_json(filepath, protocol())
        run(args)


if __name__ == "__main__":
    main()
