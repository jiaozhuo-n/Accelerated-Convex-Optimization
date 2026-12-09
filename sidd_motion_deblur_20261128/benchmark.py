"""Fixed-protocol SIDD motion deblurring benchmark. Run from any directory."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image
from scipy.fft import rfft2
from scipy.ndimage import correlate1d
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "iteration_learning_20261125"
CAPTURES = Path(os.environ.get("SIDD_DATA_DIR", HERE.parent / "data")).expanduser()
sys.path.insert(0, str(ARCHIVE))

from experiment import LearnedLayer, initial, scheduled
from unrolled import ImageOperators, OuterLayer, Problem, Reference, SR2, frozen_config
from model import coeff, write_csv, write_json
from db2 import PeriodizedDB2

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

IDS = (
    "0010_001_S6_00800_00350_3200_N", "0035_002_GP_00800_00350_3200_N",
    "0055_003_N6_00800_01000_5500_N", "0075_004_N6_00800_00080_3200_L",
    "0096_005_N6_01600_01000_3200_L", "0120_006_N6_01600_00400_3200_L",
    "0144_007_N6_01600_01600_4400_N", "0169_008_N6_00800_00400_4400_L",
    "0193_009_IP_00800_02000_3200_N", "0199_010_GP_00800_01600_5500_N",
)
KERNELS = {"moderate": (17, 22), "severe": (35, -30)}
SIZE, BORDER = 1536, 32
BUDGETS = (0, 1, 2, 3, 5, 10, 20)
METHODS = ("sr2", "split_aa", "learned")
MAX_STEPS = 180
THRESHOLDS = (2, 4, 6, 8)
STOP = 1e-9
Y_WEIGHTS = np.array([.2126, .7152, .0722]) / 255
GAUSS = np.exp(-.5 * (np.arange(-5, 6) / 1.5)**2)
GAUSS /= GAUSS.sum()
MS_WEIGHTS = np.array([.0448, .2856, .3001, .2363, .1333])


class MotionProblem(Problem):
    def __init__(self, clean, camera, psf, ridge=.003, reg=.0035):
        self.clean = clean
        self.shape = clean.shape
        self.ridge, self.reg = ridge, reg
        self.N = clean.size
        self.transform = PeriodizedDB2(self.shape)
        self.slices = self.transform.slices
        self.analysis, self.synthesis = self.transform.analysis, self.transform.synthesis
        self.transfer = rfft2(psf, workers=1)
        self.power = np.abs(self.transfer)**2
        self.noisy = self.blur(camera)
        self.penalty = np.full(self.shape, reg)
        self.penalty[self.slices[0]] = 0
        self.x0 = self.analysis(self.noisy)
        self.b = self.analysis(self.blur(self.noisy, adjoint=True))
        self.L = float(self.power.max()+ridge)
        self.mu = float(self.power.min()+ridge)


def line_kernel(shape, length, angle):
    # Integrate a straight, uniformly exposed motion path by bilinear deposition.
    r = (length-1)/2
    locations = np.linspace(-r, r, 64*(length-1)+1)
    radians = math.radians(angle)
    x, y = locations * math.cos(radians), locations * math.sin(radians)
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x-xi, y-yi
    weights = np.ones_like(x)
    weights[[0, -1]] = .5
    kernel = np.zeros(shape)
    for dy, wy in ((0, 1-fy), (1, fy)):
        for dx, wx in ((0, 1-fx), (1, fx)):
            np.add.at(kernel, ((yi+dy) % shape[0], (xi+dx) % shape[1]), weights*wy*wx)
    return kernel / kernel.sum()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_pair(capture, size):
    paths = [CAPTURES / capture / f"{tag}_SRGB_010.PNG" for tag in ("GT", "NOISY")]
    frames, dims, boxes = [], [], []
    for path in paths:
        with Image.open(path) as im:
            width, height = im.size
            assert min(im.size) >= size
            x, y = (width-size)//2, (height-size)//2
            box = (x, y, x+size, y+size)
            frames.append(np.asarray(im.crop(box).convert("RGB")) @ Y_WEIGHTS)
            dims.append(im.size)
            boxes.append(box)
    assert dims[0] == dims[1] and boxes[0] == boxes[1]
    return *frames, dict(capture=capture, native_dimensions=dims[0], crop=boxes[0],
                         files=[dict(path=str(p.relative_to(HERE.parent)), sha256=sha(p)) for p in paths])


def quality(image, clean, border):
    def gauss(a):
        return correlate1d(correlate1d(a, GAUSS, axis=1), GAUSS, axis=0)[5:-5, 5:-5]

    def moments(a, b):
        m, n = gauss(a), gauss(b)
        v = np.maximum(gauss(a*a)-m*m, 0)
        w = np.maximum(gauss(b*b)-n*n, 0)
        cs = (2*(gauss(a*b)-m*n)+.03**2)/(v+w+.03**2)
        lum = (2*m*n+.01**2)/(m*m+n*n+.01**2)
        return float((cs*lum).mean()), float(cs.mean())

    def reduce(a):
        h, w = a.shape
        return a.reshape(h//2, 2, w//2, 2).mean(axis=(1, 3))

    def gradient(a):
        a = reduce(a)
        prewitt = np.ones(3)/3
        difference = np.array([-1., 0., 1.])
        dx = correlate1d(correlate1d(a, difference, axis=1), prewitt, axis=0)
        dy = correlate1d(correlate1d(a, difference, axis=0), prewitt, axis=1)
        return np.hypot(dx[1:-1, 1:-1], dy[1:-1, 1:-1])

    crop = (slice(border, -border),) * 2
    a, b = np.clip(image[crop], 0, 1), clean[crop]
    psnr = -10*math.log10(max(float(np.mean((a-b)**2)), 1e-30))
    u, v = gradient(a), gradient(b)
    constant = 170/255**2
    gmsd = float(np.std((2*u*v+constant)/(u*u+v*v+constant)))
    factors = []
    for scale in range(5):
        sim, structure = moments(a, b)
        if scale == 0:
            ssim = sim
        factors.append(sim if scale == 4 else structure)
        if scale < 4:
            a, b = reduce(a), reduce(b)
    return dict(psnr_db=psnr, ssim=ssim, ms_ssim=float(
        np.prod(np.maximum(factors, 0)**MS_WEIGHTS)), gmsd=gmsd)


def save_frame(path, image):
    image = np.rint(65535*np.clip(image, 0, 1)).astype(np.uint16)
    Image.fromarray(image).save(path, compress_level=1)


def frozen_layer():
    layer = LearnedLayer("residual_inverse")
    payload = torch.load(ARCHIVE / "residual_inverse.pt", map_location="cpu", weights_only=True)
    layer.load_state_dict(payload["state_dict"])
    layer.eval()
    return layer


def protocol():
    return dict(size=SIZE, border=BORDER, captures=IDS, kernels=KERNELS, budgets=BUDGETS,
        method_order_seed=20261128, stop=STOP, max_steps=MAX_STEPS, thresholds=THRESHOLDS,
        ridge=.003, regularization=.0035, reference_relative_tolerance=1e-12,
        learned_policy=json.loads((ARCHIVE/"frozen_selection.json").read_text(
            encoding="utf-8"))["selected"]["residual_inverse"],
        checkpoint_sha256=sha(ARCHIVE/"residual_inverse.pt"), split_config=frozen_config(),
        observation="periodic known synthetic motion blur applied to captured SIDD noisy sRGB luminance",
        versions=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                      cpu=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), threads=1),
        figure_cases=("001_moderate", "006_severe", "010_severe"), figure_budget=5)


@torch.no_grad()
def run(p, reference, method, folder, config, policy, layer, border, *, split_layer=None):
    start = perf_counter()
    cumulative_calls = 0
    if method == "sr2":
        baseline = SR2(p)
        clock = None
    else:
        baseline = None
        solver = layer if method == "learned" else split_layer
        if solver is None:
            solver = OuterLayer(config).double().eval()
        ops = ImageOperators(p)
        clock = initial(p, config)
        if method == "learned":
            solver.network_calls = 0
    elapsed = perf_counter()-start
    rows, metrics = [], []
    normalization = reference.denominator
    uncertainty = reference.cert / normalization
    gap, frame = reference.upper(p, p.x0)
    rows.append(dict(k=0, seconds=elapsed, gap_upper=gap/normalization,
                     gap_lower=max(gap/normalization-uncertainty, 0),
                     t=clock.t if clock else None, tau=None, safe_tau=None,
                     ratio=None, fallback=None, q=None, keff=None,
                     log_energy=None, network_calls=0))
    previous_energy = None
    for k in range(1, MAX_STEPS+1):
        start = perf_counter()
        if baseline is not None:
            a = baseline.step()
            info = {}
        else:
            if method == "learned":
                solver.active = scheduled(k-1, solver.kind, policy)
            clock, info = solver(ops, clock)
            a = clock.x.numpy()
        elapsed += perf_counter()-start
        gap, frame = reference.upper(p, a)
        upper = gap/normalization
        lower = max(upper-uncertainty, 0)
        log_energy = None
        if clock is not None:
            ratio, tau = info["ratio"], info["tau"]
            assert 0 <= ratio <= 1, info
            assert tau >= info["safe_tau"] > 0, info
            assert info["Q_over_A"] < 0 < info["K_eff_over_A"], info
            log_a, _, _, _, ba, ca = coeff(clock.t, p.mu, config["delta"])
            dx = a-reference.x
            du = clock.u.numpy()-reference.x
            # With a is the reference, gap(a)-gap(reference) is F(a)-F(reference).
            energy = gap-reference.cert + ba*np.sum(du*du) + ca*np.sum(dx*dx)
            log_energy = log_a + math.log(energy) if energy > 0 else None
            if log_energy is not None and previous_energy is not None:
                assert log_energy <= previous_energy + 1e-3, (
                    method, k, log_energy, previous_energy, uncertainty)
            previous_energy = log_energy
            cumulative_calls = solver.network_calls if method == "learned" else 0
        rows.append(dict(k=k, seconds=elapsed, gap_upper=upper, gap_lower=lower,
                         t=info.get("t"), tau=info.get("tau"), safe_tau=info.get("safe_tau"),
                         ratio=info.get("ratio"), fallback=info.get("fallback"),
                         q=info.get("Q_over_A"), keff=info.get("K_eff_over_A"),
                         log_energy=log_energy, network_calls=cumulative_calls))
        if k in BUDGETS:
            metrics.append(dict(k=k, **quality(frame, p.clean, border)))
            save_frame(folder / f"{method}_{k:03d}.png", frame)
        if k >= max(BUDGETS) and upper <= STOP:
            break
    write_csv(folder/f"{method}_curve.csv", rows)
    write_csv(folder/f"{method}_quality.csv", metrics)
    gaps = np.array([row["gap_upper"] for row in rows])
    persistent = np.maximum.accumulate(gaps[::-1])[::-1]
    summary = dict(method=method, steps=k, final_gap=upper, final_seconds=elapsed,
        network_calls=cumulative_calls, fallbacks=sum(row["fallback"] is True for row in rows),
        max_certificate=max((row["ratio"] or 0 for row in rows), default=0))
    for q in THRESHOLDS:
        hits = np.flatnonzero(persistent <= 10.**-q)
        reached = rows[int(hits[0])] if len(hits) else {}
        summary[f"n{q}"], summary[f"s{q}"] = reached.get("k"), reached.get("seconds")
    return summary


def check_implementation():
    # Recover archived Gaussian trajectories to validate the exact db2 phase,
    # coefficient packing and unchanged SR2 / certified splits before testing.
    old = np.load(ARCHIVE/"camera_512_problem.npz")
    clean = old["clean"]
    coordinates = np.minimum(np.arange(512), 512-np.arange(512))
    psf = np.exp(-(coordinates[:, None]**2+coordinates[None, :]**2)/(2*1.4**2))
    psf /= psf.sum()
    seed = 2026112507+5000+512
    noise = np.random.default_rng(seed).normal(0, .01, clean.shape)
    p = MotionProblem(clean, clean, psf)
    p.noisy += noise
    assert np.max(np.abs(p.noisy-old["observed"])) < 1e-12
    p.x0 = p.analysis(p.noisy)
    p.b = p.analysis(p.blur(p.noisy, adjoint=True))
    round_trip = float(np.max(np.abs(p.synthesis(p.x0)-p.noisy)))
    assert round_trip < 1e-12
    x, y = np.random.default_rng(17).standard_normal((2, *p.shape))
    pywt_adjoint = abs(float(np.vdot(p.analysis(x), y)-np.vdot(x, p.synthesis(y))))/p.N
    assert pywt_adjoint < 1e-13
    sr2 = SR2(p)
    config, layer = frozen_config(), frozen_layer()
    ops, state = ImageOperators(p), initial(p, config)
    control = OuterLayer(config).double().eval()
    control_state = initial(p, config)
    with torch.no_grad():
        for _ in range(10):
            a = sr2.step()
            state, _ = layer(ops, state)
            control_state, _ = control(ops, control_state)
    predicted = dict(sr2=p.synthesis(a), original=p.synthesis(control_state.x.numpy()),
                     residual_inverse=p.synthesis(state.x.numpy()))
    drift = {}
    for method, im in predicted.items():
        with np.load(ARCHIVE/f"camera_512_{method}.npz") as saved:
            drift[method] = float(np.max(np.abs(im-saved["frame_10"])))
        assert drift[method] < 1e-8, drift
    return dict(round_trip_max=round_trip, wavelet_adjoint_residual=pywt_adjoint,
                archived_frame_10_max_abs_diff=drift,
                wavelet_backend=p.transform.backend)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--verify-only", action="store_true")
    args.add_argument("--scene", type=int, choices=range(1, 11), action="append")
    args.add_argument("--regime", choices=tuple(KERNELS), action="append")
    options = args.parse_args()
    check = check_implementation()
    print("Verified", check, flush=True)
    write_json(HERE/"implementation_check.json", check)
    if options.verify_only:
        return
    plan = protocol()
    protocol_path = HERE/"protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8")) == json.loads(json.dumps(plan))
    else:
        write_json(protocol_path, plan)
    config, policy = plan["split_config"], plan["learned_policy"]
    layer = frozen_layer()
    for scene, capture in enumerate(IDS, 1):
        if options.scene and scene not in options.scene:
            continue
        clean, camera, metadata = read_pair(capture, SIZE)
        for regime_index, (regime, (length, angle)) in enumerate(KERNELS.items()):
            if options.regime and regime not in options.regime:
                continue
            folder = HERE/"cases"/f"{scene:03d}_{regime}"
            folder.mkdir(parents=True, exist_ok=True)
            finished = folder/"summary.json"
            if finished.exists():
                continue
            start = perf_counter()
            psf = line_kernel(clean.shape, length, angle)
            p = MotionProblem(clean, camera, psf)
            ref = Reference(p)
            uncertainty = ref.cert/ref.denominator
            adjoint = abs(float(np.vdot(p.blur(clean), camera)
                                -np.vdot(clean, p.blur(camera, adjoint=True))))/p.N
            assert adjoint < 1e-12 and uncertainty < 1e-11 and p.mu >= p.ridge
            print(f"{folder.name} reference n={ref.iterations} gap={uncertainty:.3g} "
                  f"seconds={perf_counter()-start:.1f}", flush=True)
            reference = p.synthesis(ref.x)
            save_frame(folder/"clean.png", clean)
            save_frame(folder/"captured_noisy.png", camera)
            save_frame(folder/"observation.png", p.noisy)
            save_frame(folder/"optimum.png", reference)
            methods = list(METHODS)
            random.Random(20261128+2*scene+regime_index).shuffle(methods)
            results = []
            for method in methods:
                result = run(p, ref, method, folder, config, policy, layer, BORDER)
                results.append(result)
                print(folder.name, result, flush=True)
            write_json(finished, dict(case=folder.name, scene=scene, regime=regime,
                kernel_length=length, kernel_angle=angle, **metadata, adjoint_residual=adjoint,
                condition=p.L/p.mu, mu=p.mu, L=p.L, reference_uncertainty=uncertainty,
                reference_iterations=ref.iterations, reference_objective=p.objective(ref.x),
                normalized_initial_duality_gap=1+uncertainty, normalization=ref.denominator,
                initial_noise_rmse=float(np.sqrt(np.mean((clean-camera)**2))),
                camera_quality=quality(camera, clean, BORDER),
                observation_quality=quality(p.noisy, clean, BORDER),
                reference_quality=quality(reference, clean, BORDER), results=results))


if __name__ == "__main__":
    main()
