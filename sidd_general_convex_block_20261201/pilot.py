"""General-convex block inpainting with the audited no-AA discretization."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sidd_general_convex_superresolution_20261129"))
import run as gc

np, torch = gc.np, gc.torch
BASE = HERE.parent / "sidd_pixel_inpainting_20261129"
MASKS = HERE.parent / "sidd_block_inpainting_quality_20261130" / "block_04_missing_60" / "cases"
METHODS = ("sr2", "split_noaa", "learned_noaa")
PENALTY = 1.1


class Inpainting(gc.SuperResolution):
    def __init__(self, clean, observed):
        super().__init__(clean, 1)
        self.observed = observed
        self.observation = np.where(observed, clean, clean[observed].mean())
        self.b = -self.hessian(self.observation)
        self.penalty = PENALTY * observed

    def prox(self, z, step):
        limit = step * self.penalty
        if isinstance(z, torch.Tensor):
            return z.sign() * (z.abs() - torch.from_numpy(limit)).clamp_min(0)
        return np.sign(z) * np.maximum(np.abs(z) - limit, 0)


class Reference:
    def __init__(self, p):
        missing = ~p.observed

        def matvec(z):
            full = np.zeros(p.shape)
            full[missing] = z
            return p.hessian(full)[missing]

        size = int(missing.sum())
        operator = gc.LinearOperator((size, size), matvec=matvec, dtype=np.float64)
        x, status = gc.cg(operator, p.b[missing], rtol=2e-12, maxiter=400)
        assert status == 0
        self.x = np.zeros(p.shape)
        self.x[missing] = x
        dual = -p.grad(self.x)[p.observed]
        dual -= dual.mean()
        dual[-1] -= dual.sum()
        self.box_max = float(np.max(np.abs(dual)))
        assert self.box_max < PENALTY
        self.dual = np.zeros(p.shape)
        self.dual[p.observed] = dual
        rhs = gc.rfft2(p.b - self.dual)
        rhs[0, 0] = 0
        spectrum = p.spectrum.copy()
        spectrum[0, 0] = 1
        self.center = gc.irfft2(rhs / spectrum, s=p.shape)
        self.cert = self.upper(p, self.x)
        self.denominator = self.upper(p, p.x0) - self.cert
        assert self.denominator > 0 and self.cert / self.denominator < 1e-11

    def upper(self, p, z):
        diff = z - self.center
        return .5 * gc.dot(diff, p.hessian(diff)) + (p.penalty * np.abs(z) - z * self.dual).sum()


def quality(image, p, ref):
    scores = gc.quality(image, p.clean, 32)
    crop = np.s_[32:-32, 32:-32]
    error = np.clip(image[crop], 0, 1) - p.clean[crop]
    mse = np.mean(error[~p.observed[crop]] ** 2)
    return dict(**scores, missing_psnr_db=-10 * np.log10(mse),
                optimum_rmse=float(np.mean((image-p.frame(ref.x))**2))**.5)


class TrainingCase:
    def __init__(self, problem):
        self.problem = problem
        ref = Reference(problem)
        self.center = torch.from_numpy(ref.center)
        self.dual = torch.from_numpy(ref.dual)
        self.penalty = torch.from_numpy(problem.penalty)
        self.normalizer = ref.denominator

    def gap(self, z):
        diff = z - self.center
        quadratic = .5 * gc.SMOOTH * sum((diff - diff.roll(1, axis)).square().sum() for axis in (0, 1))
        return (quadratic + (self.penalty * z.abs() - z * self.dual).sum()) / self.normalizer


def examples(names, rng, train):
    cases = []
    for name in names:
        from unrolled import load_image
        clean = load_image(name, 512)
        for n in ((64, 80, 96) if train else (96, 112)):
            for _ in range(128):
                row, col = (rng.integers(0, d + 1 - n) for d in clean.shape)
                patch = clean[row:row+n, col:col+n]
                blocks = np.zeros((n//4, n//4), bool)
                blocks.flat[rng.choice(blocks.size, round(.4*blocks.size), replace=False)] = True
                observed = blocks.repeat(4, 0).repeat(4, 1)
                if patch[observed].std() > .003:
                    break
            else:
                raise ValueError(f"No textured training patch in {name}")
            cases.append(TrainingCase(Inpainting(patch, observed)))
    return cases


def evaluate(scene):
    folder = HERE / "cases" / f"{scene:02}_block"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").is_file():
        return
    tag = folder.name
    original = json.loads((BASE / "cases" / tag / "summary.json").read_text(encoding="utf-8"))
    clean, crop, dimensions, source_hash = gc.load_photo(original["source"], gc.SIZE)
    assert source_hash == original["source_sha256"] and list(crop) == original["crop"]
    with gc.Image.open(MASKS / tag / "mask.png") as image:
        observed = np.asarray(image, dtype=bool)
    p = Inpainting(clean, observed)
    ref = Reference(p)
    optimum = p.frame(ref.x)
    gc.save_frame(folder / "clean.png", clean)
    gc.save_frame(folder / "observation.png", p.observation)
    gc.save_frame(folder / "optimum.png", optimum)
    gc.Image.fromarray(observed).save(folder / "mask.png")
    print(f"{tag} optimum {quality(optimum, p, ref)}", flush=True)
    layer = gc.Split().eval()
    layer.load_state_dict(torch.load(gc.CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"])
    results = []
    for method in METHODS:
        saved = folder / f"{method}_result.json"
        if saved.exists():
            result = json.loads(saved.read_text(encoding="utf-8"))
        else:
            result = gc.trace(p, ref, method, layer, folder, 140)
            gc.write_json(saved, result)
        results.append(result)
        print(f"{tag} {method} {result['hits']}", flush=True)
    gc.write_json(folder / "summary.json", dict(case=tag, scene=scene, source=original["source"],
                  block=4, missing=60, optimum=quality(optimum, p, ref),
                  reference_uncertainty=float(ref.cert/ref.denominator), results=results,
                  source_sha256=source_hash, crop=crop, dimensions=dimensions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int)
    parser.add_argument("--scene", type=int)
    args = parser.parse_args()
    gc.PENALTY = PENALTY
    gc.CHECKPOINT = HERE / "block_residual.pt"
    gc.HERE = HERE
    gc.examples = examples
    gc.metrics = quality
    gc.BUDGETS = (0, 5, 10, 20, 40)
    if args.train:
        gc.fit(args.train)
    if args.scene:
        evaluate(args.scene)


if __name__ == "__main__":
    main()
