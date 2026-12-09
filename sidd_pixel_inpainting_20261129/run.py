"""Certified split optimization for pixel inpainting of native SIDD photographs."""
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
from benchmark import (CAPTURES, IDS, METHODS, Y_WEIGHTS, initial, quality, save_frame,
                       sha, scheduled, coeff, write_csv, write_json, np, torch, Image)
from experiment import LearnedLayer
from unrolled import ImageOperators, OuterLayer, SR2, frozen_config, load_image
from scipy.ndimage import laplace
from scipy.sparse.linalg import cg, LinearOperator

SIZE = 1792
BORDER = 32
BLOCK = 16
KEEP = .20
RIDGE = .01
SMOOTH = .25
OBS_L1 = 1.1
SEED = 20261129
MODES = ("random", "block")
BUDGETS = (0, 1, 2, 3, 5, 10, 20, 40)
THRESHOLDS = (2, 4, 6, 8)
CAP = 160
TRAIN_NAMES = ("astronaut", "retina", "hubble_deep_field", "horse")
VALIDATION_NAMES = ("camera", "page")
UPDATES = 160
POLICY = {"cutoff": 50, "period": 1}
CHECKPOINT = HERE / "inpainting_residual.pt"


def sampling_mask(shape, mode, seed):
    rng = np.random.default_rng(seed)
    grid = shape if mode == "random" else tuple(n // BLOCK for n in shape)
    sample = np.zeros(math.prod(grid), dtype=bool)
    sample[rng.choice(len(sample), round(KEEP * len(sample)), replace=False)] = True
    mask = sample.reshape(grid)
    if mode == "block":
        mask = mask.repeat(BLOCK, axis=0).repeat(BLOCK, axis=1)
    return mask


def identity(z):
    return z


class Inpainting:
    """Use translated pixels z=x-y0 so the observation penalty is weighted l1."""
    def __init__(self, clean, observed):
        self.clean, self.observed = clean, observed
        self.shape, self.N = clean.shape, clean.size
        self.mean = float(clean[observed].mean())
        self.noisy = np.where(observed, clean, self.mean)
        self.penalty = OBS_L1 * observed
        self.ridge, self.mu, self.L = RIDGE, RIDGE, RIDGE + 8 * SMOOTH
        fy = np.arange(self.shape[0]) / self.shape[0]
        fx = np.arange(self.shape[1]//2 + 1) / self.shape[1]
        self.power = 4 * SMOOTH * (np.sin(np.pi*fy[:, None])**2 + np.sin(np.pi*fx)**2)
        self.b = -self.hessian(self.noisy - self.mean)
        self.x0 = np.zeros(self.shape)
        # One residual group in image coordinates, with no coefficient transform.
        self.slices = (np.s_[:, :],)
        self.analysis = self.synthesis = identity

    def hessian(self, z):
        return RIDGE*z - SMOOTH*laplace(z, mode="wrap")

    def grad(self, z):
        return self.hessian(z) - self.b

    def prox(self, z, step):
        return np.sign(z) * np.maximum(np.abs(z) - step*self.penalty, 0)

    def frame(self, z):
        return self.noisy + z


def dot(a, b):
    return float(np.vdot(a, b))


class Reference:
    """Independent masked CG reference and rigorous feasible-dual gap expression."""
    def __init__(self, p):
        missing = ~p.observed
        def restricted(flat):
            array = np.zeros(p.shape)
            array[missing] = flat
            return p.hessian(array)[missing]

        size = int(missing.sum())
        operator = LinearOperator((size, size), matvec=restricted, dtype=np.float64)
        self.iterations = 0

        def count(_):
            self.iterations += 1

        value, status = cg(operator, p.b[missing], rtol=2e-11, maxiter=750, callback=count)
        if status:
            raise ArithmeticError(f"Reference CG status: {status}")
        self.x = p.x0.copy()
        self.x[missing] = value
        # Restrict the dual to observed entries and project onto the box |q| <= penalty.
        self.dual = np.clip(-p.grad(self.x), -p.penalty, p.penalty)
        if np.max(np.abs(self.dual)) >= OBS_L1 or np.max(np.abs(self.x[p.observed])) > 0:
            raise ArithmeticError("Reference does not satisfy the observed-pixel active set.")
        from scipy.fft import rfft2, irfft2
        self.center = irfft2(rfft2(p.b-self.dual)/(p.power+p.ridge), s=p.shape)
        self.cert = self.upper(p, self.x)
        self.denominator = self.upper(p, p.x0) - self.cert
        if self.denominator <= 0 or self.cert / self.denominator > 1e-11:
            raise ArithmeticError("Independent reference has an insufficient certificate.")

    def upper(self, p, z):
        delta = z-self.center
        slack = np.abs(z)*p.penalty - z*self.dual
        return max(0., .5*dot(delta, p.hessian(delta)) + float(slack.sum()))


class TrainingCase:
    def __init__(self, p):
        self.problem = p
        ref = Reference(p)
        self.center = torch.from_numpy(ref.center)
        self.dual = torch.from_numpy(ref.dual)
        self.penalty = torch.from_numpy(p.penalty)
        self.normalizer = ref.denominator

    def gap(self, state):
        z = state.x
        d = z-self.center
        gradients = sum((d-d.roll(1, axis)).square().sum() for axis in (0, 1))
        value = .5*(RIDGE*d.square().sum()+SMOOTH*gradients)
        value += (z.abs()*self.penalty - z*self.dual).sum()
        return value / self.normalizer


def create_examples(names, rng, train):
    result = []
    for name in names:
        source = load_image(name, 512)
        for mode in MODES:
            for index in range(3 if train else 1):
                extent = (64, 64, 96)[index] if train else 96
                for _ in range(128):
                    row, col = (rng.integers(0, dimension+1-extent) for dimension in source.shape)
                    photo = source[row:row+extent, col:col+extent]
                    mask = sampling_mask(photo.shape, mode, rng.integers(2**32))
                    if photo[mask].std() > 1e-3:
                        break
                else:
                    raise ArithmeticError(f"No nonconstant observed training patch in {name}.")
                result.append(TrainingCase(Inpainting(photo, mask)))
    return result


def loss(layer, example, steps):
    p = example.problem
    ops = ImageOperators(p)
    state = initial(p, layer.config)
    losses = []
    for k in range(1, steps+1):
        state, _ = layer(ops, state)
        if k in (3, 5, 10, steps):
            losses.append(example.gap(state).clamp_min(1e-14).log())
    return torch.stack(losses).mean()


@torch.no_grad()
def validation(layer, examples):
    return float(np.mean([loss(layer, ex, 20).item() for ex in examples]))


def fit():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    train = create_examples(TRAIN_NAMES, rng, True)
    val = create_examples(VALIDATION_NAMES, rng, False)
    layer = LearnedLayer("residual_inverse")
    optimizer = torch.optim.Adam(layer.net.parameters(), lr=.001)
    best = validation(layer, val)
    initial_score, best_at, history = best, 0, []
    snapshot = copy.deepcopy(layer.state_dict())
    start = perf_counter()
    print(f"Training {len(train)} separate patches, validation {len(val)}, initial {best:.5f}", flush=True)
    for update in range(1, UPDATES+1):
        optimizer.zero_grad(set_to_none=True)
        ex = train[int(rng.integers(len(train)))]
        value = loss(layer, ex, int(rng.choice((10, 15, 20))))
        if value.requires_grad:
            value.backward()
            torch.nn.utils.clip_grad_norm_(layer.net.parameters(), 3., error_if_nonfinite=True)
            optimizer.step()
        if update % 20 == 0:
            score = validation(layer, val)
            history.append(dict(update=update, score=score, seconds=perf_counter()-start))
            if score < best:
                best, best_at, snapshot = score, update, copy.deepcopy(layer.state_dict())
            print(f"update {update}, validation {score:.5f}, best {best:.5f}", flush=True)
    torch.save(dict(state_dict=snapshot, best_update=best_at), CHECKPOINT)
    write_json(HERE/"training.json", dict(seed=SEED, initial=initial_score, best=best, best_update=best_at,
        training_seconds=perf_counter()-start, train_names=TRAIN_NAMES, val_names=VALIDATION_NAMES,
        train_examples=len(train), val_examples=len(val), parameters=sum(x.numel() for x in layer.net.parameters()),
        photo_archive="scikit-image example images, resized to 512 x 512",
        history=history))


def metrics(im, p):
    scores = quality(im, p.clean, BORDER)
    region = (slice(BORDER, -BORDER),) * 2
    missing = ~p.observed[region]
    a, b = np.clip(im[region], 0, 1), p.clean[region]
    residual = a-b
    rmse = math.sqrt(float(np.mean(residual[missing]**2)))
    gx, gy = np.gradient(b)
    edge_mask = missing & (np.hypot(gx, gy) >= np.quantile(np.hypot(gx, gy)[missing], .9))
    scores.update(missing_psnr_db=-20 * math.log10(max(rmse, 1e-15)),
                  missing_mae=float(np.mean(np.abs(residual[missing]))),
                  missing_edge_mae=float(np.mean(np.abs(residual[edge_mask]))),
                  observed_mae=float(np.mean(np.abs(residual[~missing]))))
    return scores


@torch.no_grad()
def trace(p, ref, method, layer, folder, cap, *, split_layer=None, budgets=BUDGETS):
    begin = perf_counter()
    if method == "sr2":
        baseline = SR2(p)
        state = None
    else:
        baseline = None
        solver = layer if method == "learned" else split_layer
        if solver is None:
            solver = OuterLayer(frozen_config()).eval()
        state = initial(p, solver.config)
        ops = ImageOperators(p)
        if method == "learned":
            solver.network_calls = 0
    elapsed = perf_counter()-begin
    rows, snapshots = [], []
    previous = math.inf
    for k in range(cap+1):
        info = {}
        z = p.x0
        if k:
            begin = perf_counter()
            if baseline is None:
                if method == "learned":
                    solver.active = scheduled(k-1, solver.kind, POLICY)
                state, info = solver(ops, state)
                z = state.x.numpy()
            else:
                z = baseline.step()
            elapsed += perf_counter()-begin
        gap = ref.upper(p, z)
        normalized = gap / ref.denominator
        energy = None
        if info:
            assert 0 <= info["ratio"] <= 1
            assert info["tau"] >= info["safe_tau"] > 0
            assert info["Q_over_A"] < 0 < info["K_eff_over_A"]
            log_a, _, _, _, ba, ca = coeff(state.t, p.mu, solver.config["delta"])
            diff, udiff = z-ref.x, state.u.numpy()-ref.x
            v = gap-ref.cert + ba*dot(udiff, udiff) + ca*dot(diff, diff)
            if v > 0:
                energy = log_a + math.log(v)
                assert energy <= previous + .001, (method, k, energy, previous)
                previous = energy
        fallback = info.get("fallback")
        rows.append(dict(k=k, seconds=elapsed, gap_upper=normalized,
                         gap_lower=max(0., normalized-ref.cert/ref.denominator),
                         t=state.t if state else None, tau=info.get("tau"),
                         safe_tau=info.get("safe_tau"), ratio=info.get("ratio"),
                         q=info.get("Q_over_A"), keff=info.get("K_eff_over_A"),
                         log_energy=energy, fallback=fallback,
                         network_calls=solver.network_calls if method == "learned" else 0))
        if k in budgets[1:]:
            frame = p.frame(z)
            error = frame-p.frame(ref.x)
            snapshots.append(dict(k=k, **metrics(frame, p), optimum_rmse=math.sqrt(dot(error,error)/p.N)))
            save_frame(folder/f"{method}_{k:03}.png", frame)
        if k >= max(budgets) and normalized <= 1e-9:
            break
    write_csv(folder/f"{method}_curve.csv", rows)
    write_csv(folder/f"{method}_quality.csv", snapshots)
    persistent = np.maximum.accumulate(np.array([r["gap_upper"] for r in rows])[::-1])[::-1]
    reaches = {}
    for power in THRESHOLDS:
        hits = np.flatnonzero(persistent <= 10.**-power)
        reached = rows[int(hits[0])] if len(hits) else {}
        reaches[str(power)] = dict(k=reached.get("k"), seconds=reached.get("seconds"))
    return dict(method=method, steps=k, seconds=elapsed, final_gap=normalized, hits=reaches,
                fallbacks=sum(r["fallback"] is True for r in rows), network_calls=rows[-1]["network_calls"],
                max_ratio=max(r["ratio"] or 0 for r in rows))


def verify():
    p = Inpainting(np.random.default_rng(SEED).random((64, 64)),
                   sampling_mask((64, 64), "block", SEED+1))
    ref = Reference(p)
    ops = ImageOperators(p)
    rng = np.random.default_rng(SEED+7)
    z = rng.normal(size=p.shape)
    a = torch.from_numpy(z)
    direct = p.grad(z)
    spectral = ops.grad(a).numpy()
    err = np.max(np.abs(direct-spectral))
    assert err < 1e-12
    l1_subgrad = -(p.grad(ref.x))[p.observed]
    assert np.max(np.abs(l1_subgrad)) < OBS_L1
    assert np.max(np.abs(p.grad(ref.x)[~p.observed])) < 1e-9
    # Reconstruct the exact weak-subgradient defect and validate at independent probes.
    layer = OuterLayer(frozen_config()).eval()
    state = initial(p, layer.config)
    with torch.no_grad():
        candidate, qh, weak, epsilon, gamma, _ = layer.split_candidate(ops, state)
    # At initialization the split dual input is zero, so s=z+gamma*q_h.
    s = candidate.numpy() + gamma.item()*qh.numpy()
    d = candidate.numpy()-s
    eps_direct = .5*dot(d, p.hessian(d)-p.mu*d)
    weak_direct = p.grad(s)+p.mu*d+qh.numpy()
    epsilon_parity = abs(eps_direct-epsilon.item())
    weak_parity = float(np.max(np.abs(weak_direct-weak.numpy())))
    assert epsilon_parity < 1e-10 and weak_parity < 1e-12
    target = candidate + torch.randn(candidate.shape, generator=torch.Generator().manual_seed(SEED))
    dz = (target-candidate).numpy()
    change = lambda x: .5*dot(x, p.hessian(x))-dot(x, p.b)+float((p.penalty*np.abs(x)).sum())
    inequality = (change(target.numpy())-change(candidate.numpy())-dot(weak.numpy(), dz)
                  -.5*p.mu*dot(dz,dz)+epsilon.item())
    assert inequality >= -1e-11
    return dict(gradient_parity=float(err), reference_uncertainty=ref.cert/ref.denominator,
                weak_vector_parity=weak_parity, epsilon_parity=epsilon_parity,
                weak_inequality_slack=float(inequality), max_observed_dual=float(np.max(np.abs(l1_subgrad))))


def load_capture(capture, size):
    filename = CAPTURES/capture/"GT_SRGB_010.PNG"
    with Image.open(filename) as source:
        width, height = source.size
        col, row = (width-size)//2, (height-size)//2
        assert min(col, row) >= 0
        box = (col, row, col+size, row+size)
        im = np.asarray(source.crop(box).convert("RGB")) @ Y_WEIGHTS
    return im, dict(source=capture, source_sha256=sha(filename), crop=box, native_shape=(width, height))


def evaluate(args):
    layer = LearnedLayer("residual_inverse").eval()
    if args.smoke:
        size, cap = 256, 40
        root = HERE/"smoke"
    else:
        layer.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
        size, cap = SIZE, CAP
        root = HERE
    for scene, capture in enumerate(IDS, 1):
        if args.scene and scene not in args.scene:
            continue
        clean, metadata = load_capture(capture, size)
        for index, mode in enumerate(MODES):
            if args.mode and mode not in args.mode:
                continue
            tag = f"{scene:02}_{mode}"
            folder = root/"cases"/tag
            folder.mkdir(parents=True, exist_ok=True)
            if (folder/"summary.json").exists():
                continue
            mask_seed = SEED+100*scene+index
            p = Inpainting(clean, sampling_mask(clean.shape, mode, mask_seed))
            start = perf_counter()
            ref = Reference(p)
            print(tag, "reference", ref.iterations, ref.cert/ref.denominator, perf_counter()-start, flush=True)
            save_frame(folder/"clean.png", clean)
            save_frame(folder/"observation.png", p.noisy)
            save_frame(folder/"optimum.png", p.frame(ref.x))
            Image.fromarray(p.observed).save(folder/"mask.png")
            methods = list(METHODS)
            random.Random(mask_seed).shuffle(methods)
            results = []
            for method in methods:
                result = trace(p, ref, method, layer, folder, cap)
                results.append(result)
                print(tag, result, flush=True)
            write_json(folder/"summary.json", dict(case=tag, scene=scene, mode=mode, **metadata,
                mask_seed=mask_seed, observed_fraction=float(p.observed.mean()), observed_mean=p.mean,
                reference_uncertainty=ref.cert/ref.denominator, reference_iterations=ref.iterations,
                initial=metrics(p.noisy,p), optimum=metrics(p.frame(ref.x),p), results=results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "train", "test"))
    parser.add_argument("--scene", type=int, choices=range(1, len(IDS)+1), action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = dict(dataset="SIDD full-resolution clean sRGB", captures=IDS, size=SIZE, border=BORDER,
        seeds=SEED, missing_modes=MODES, pattern_block=BLOCK, fraction_observed=KEEP,
        lambda_observed=OBS_L1, smoothness=SMOOTH, ridge=RIDGE, budgets=BUDGETS, thresholds=THRESHOLDS,
        case_cap=CAP, split=frozen_config(), learned_policy=POLICY,
        train=TRAIN_NAMES, validation=VALIDATION_NAMES, training_updates=UPDATES,
        primary_cases=("01_block", "06_random", "09_block"), primary_budget=5)
    path = HERE/"protocol.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(config))
    else:
        write_json(path, config)
    if args.action == "verify":
        findings = verify()
        write_json(HERE/"implementation_check.json", findings)
        print(findings)
    elif args.action == "train":
        fit()
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

