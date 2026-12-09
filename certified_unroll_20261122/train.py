"""Train and evaluate the layerwise parameters of the certified image solver."""
import argparse
import copy
import time

from unrolled import (
    HERE, CertifiedSplit, Problem, Reference, SR2, UnrolledSplit,
    Wavelet, load_image, np, torch,
)
from model import write_csv, write_json

TRAIN = ("brick", "text", "gravel", "grass", "coffee", "chelsea")
VALIDATION = ("coins", "moon")
TEST = ("camera", "astronaut", "retina", "hubble_deep_field")
SIZES = (128, 256)
SEED = 20261122


class Example:
    def __init__(self, p):
        self.problem = p
        self.reference = Reference(p)
        self.center = torch.from_numpy(self.reference.center)
        self.dual = torch.from_numpy(self.reference.dual)
        self.penalty = torch.from_numpy(p.penalty)
        self.spectrum = torch.from_numpy(p.power + p.ridge)
        multiplicity = torch.full((self.spectrum.shape[1],), 2., dtype=torch.double)
        multiplicity[0] = 1.
        multiplicity[-1] = 1.
        self.gap_weights = self.spectrum * multiplicity / (2 * p.N)

    def gap(self, state):
        x = state.x
        spectrum = torch.fft.rfft2(Wavelet.apply(x - self.center, self.problem, False))
        quadratic = (self.gap_weights * spectrum.abs().square()).sum()
        l1_slack = (x.abs() * self.penalty - x * self.dual).sum()
        return (quadratic + l1_slack) / self.reference.denominator


def examples():
    rng = np.random.default_rng(SEED)
    train = []
    for image in TRAIN:
        source = load_image(image, 192)
        for index in range(4):
            y, x = rng.integers(0, 129, size=2)
            blur = (1.4, 2.2)[index % 2]
            patch = source[y:y + 64, x:x + 64]
            p = Problem(patch, blur, .01, int(rng.integers(2**31)))
            train.append(Example(p))
    val = [
        Example(Problem(load_image(image, 96), blur, .01, SEED + i))
        for i, image in enumerate(VALIDATION) for blur in (1.4, 2.2)
    ]
    return train, val


def objective(model, example):
    states, _ = model(example.problem)
    depth = len(model.layers)
    indices = (max(1, depth // 4), max(1, depth // 2), depth)
    weights = (.2, .3, .5)
    return sum(
        weight * example.gap(states[index]).clamp_min(1e-14).log()
        for weight, index in zip(weights, indices)
    )


@torch.no_grad()
def validation(model, data):
    return float(np.mean([objective(model, example).item() for example in data]))


def train(depth, updates):
    train_data, val_data = examples()
    model = UnrolledSplit(depth)
    optimizer = torch.optim.Adam(model.parameters(), lr=.015)
    rng = np.random.default_rng(SEED)
    initial_score = validation(model, val_data)
    best_score = initial_score
    best_at = 0
    best = copy.deepcopy(model.state_dict())
    history = [{"update": 0, "validation_log_loss": best_score, "batch_log_loss": None}]
    seen_gradients = {name: False for name, _ in model.named_parameters()}
    print(f"Train: {len(train_data)} patches, validation: {len(val_data)} cases, initial loss {best_score:.4f}", flush=True)
    for step in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        first, second = rng.choice(len(train_data), size=2, replace=False)
        loss = (objective(model, train_data[first]) + objective(model, train_data[second])) / 2
        loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                seen_gradients[name] |= parameter.grad.abs().item() > 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5., error_if_nonfinite=True)
        optimizer.step()
        if step % 12 == 0 or step == updates:
            score = validation(model, val_data)
            history.append({"update": step, "validation_log_loss": score, "batch_log_loss": loss.item()})
            if score < best_score:
                best_score, best_at = score, step
                best = copy.deepcopy(model.state_dict())
            print(f"Update {step}/{updates}, validation {score:.4f}, best {best_score:.4f}", flush=True)
    assert all(seen_gradients.values()), seen_gradients
    model.load_state_dict(best)
    return model, dict(seed=SEED, depth=depth, updates=updates, best_update=best_at,
                       initial_validation_log_loss=initial_score, best_validation_log_loss=best_score,
                       training_images=TRAIN, validation_images=VALIDATION, test_images=TEST,
                       history=history, learnable_parameters_had_gradient=seen_gradients)


@torch.no_grad()
def evaluate(model):
    init = UnrolledSplit(len(model.layers), model.config)
    rows, certificates = [], {}
    parity_x, parity_u, parity_t = 0., 0., 0.
    parity_fallbacks = 0
    for size in SIZES:
        for i, image in enumerate(TEST):
            p = Problem(load_image(image, size), 2.2, .01, SEED + 30 + i)
            ref = Reference(p)
            baseline = CertifiedSplit(p, model.config)
            sr2 = SR2(p)
            original_states = [p.x0]
            sr2_states = [p.x0]
            start = time.perf_counter()
            initial, init_info = init(p)
            for state, diagnostic in zip(initial[1:], init_info):
                original_states.append(baseline.step())
                sr2_states.append(sr2.step())
                parity_x = max(parity_x, np.max(np.abs(state.x.numpy() - baseline.x)))
                parity_u = max(parity_u, np.max(np.abs(state.u.numpy() - baseline.u)))
                parity_t = max(parity_t, abs(state.t - baseline.t))
                parity_fallbacks += int(diagnostic["fallback"] != baseline.details[-1]["fallback"])
            learned, learned_info = model(p)
            key = f"{image}_{size}"
            certificates[key] = dict(initial=init_info, learned=learned_info)
            for method, states in (
                ("SR2", sr2_states), ("Original", original_states),
                ("Untrained", [s.x.numpy() for s in initial]),
                ("Learned", [s.x.numpy() for s in learned]),
            ):
                for step, x in enumerate(states):
                    gap, reconstruction = ref.upper(p, x)
                    final = step == len(states) - 1
                    psnr, ssim = p.quality(reconstruction) if final else (None, None)
                    rows.append(dict(case=key, image=image, size=size, method=method,
                                     layer=step, relative_gap=gap / ref.denominator,
                                     PSNR=psnr, SSIM=ssim,
                                     reference_uncertainty=ref.cert / ref.denominator))
            base_gap = ref.upper(p, original_states[-1])[0] / ref.denominator
            learned_gap = ref.upper(p, learned[-1].x.numpy())[0] / ref.denominator
            print(f"Test {key}: {base_gap:.3g} -> {learned_gap:.3g} ({time.perf_counter()-start:.1f}s)", flush=True)
    steps = [step for case in certificates.values() for sequence in case.values() for step in sequence]
    assert all(0 <= s["ratio"] <= 1 and s["Q_over_A"] < 0 and s["K_eff_over_A"] > 0
               and s["epsilon"] >= 0 and s["tau"] >= s["safe_tau"] > 0 for s in steps)
    audit = dict(max_x_error=float(parity_x), max_u_error=float(parity_u), max_t_error=float(parity_t),
                 fallback_mismatches=parity_fallbacks, certified_steps=len(steps),
                 largest_acceptance_ratio=max(s["ratio"] for s in steps))
    assert parity_x < 1e-5 and parity_u < 1e-4 and parity_t < 1e-3 and parity_fallbacks == 0, audit
    final = [r for r in rows if r["layer"] == len(model.layers)]
    summary = []
    for size in SIZES:
        pair = []
        for image in TEST:
            group = {r["method"]: r for r in final if r["size"] == size and r["image"] == image}
            pair.append(group["Learned"]["relative_gap"] / group["Original"]["relative_gap"])
        summary.append(dict(size=size, median_gap_ratio=float(np.median(pair)),
                            improved_cases=sum(r < 1 for r in pair), total_cases=len(pair)))
    write_csv(HERE / "test_trajectories.csv", rows)
    write_csv(HERE / "test_final.csv", final)
    write_json(HERE / "certificates.json", certificates)
    write_json(HERE / "audit.json", audit)
    write_json(HERE / "summary.json", summary)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--evaluate-only", action="store_true", help="evaluate the saved checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if args.evaluate_only:
        evaluate(UnrolledSplit.from_checkpoint(HERE / "checkpoint.pt"))
        return
    started = time.perf_counter()
    model, training = train(args.depth, args.updates)
    training["elapsed_seconds"] = time.perf_counter() - started
    write_json(HERE / "training.json", training)
    torch.save(dict(depth=args.depth, config=model.config, state_dict=model.state_dict()), HERE / "checkpoint.pt")
    params = []
    for i, layer in enumerate(model.layers):
        gamma, prediction = layer.scales()
        params.append(dict(layer=i+1, gamma_scale=gamma.item(), prediction_scale=prediction.item(),
                           raw_gamma=layer.raw_gamma.item(), raw_prediction=layer.raw_prediction.item()))
    write_csv(HERE / "learned_parameters.csv", params)
    evaluate(model)


if __name__ == "__main__":
    main()
