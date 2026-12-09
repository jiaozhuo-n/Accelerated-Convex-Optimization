"""Paired Anderson ablation on the original ten native SIDD block masks."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "sidd_pixel_inpainting_20261129"
sys.path.insert(0, str(ORIGINAL))
import run as original
from run import np, torch

METHODS = ("sr2", "split_aa", "learned_aa", "split_noaa", "learned_noaa")


class PlainSplit(original.OuterLayer):
    def extrapolate(self, state, z, q_h):
        return torch.cat((z.flatten(), q_h.flatten())), []


class LearnedSplitNoAA(original.LearnedLayer):
    def extrapolate(self, state, z, q_h):
        output = torch.cat((z.flatten(), q_h.flatten()))
        history = (state.memory + [(output, output - state.split)])[-(self.config["depth"] + 1):]
        if self.active:
            output = self.residual_update(self._ops, state, output, history)
        return output, history


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_prefix(archive, replay):
    with archive.open(newline="", encoding="utf-8-sig") as old_file:
        with replay.open(newline="", encoding="utf-8-sig") as new_file:
            matched = 0
            for old, new in zip(csv.DictReader(old_file), csv.DictReader(new_file)):
                assert {k: v for k, v in old.items() if k != "seconds"} == {
                    k: v for k, v in new.items() if k != "seconds"
                }, (archive, old["k"])
                matched += 1
    assert matched >= 41
    return matched


def evaluate(scene, layers, plan, fixed_budget=None):
    tag = f"{scene:02}_block"
    folder = HERE / (f"budget_{fixed_budget:03}" if fixed_budget else "cases") / tag
    complete = folder / "summary.json"
    if complete.is_file():
        return
    previous_folder = ORIGINAL / "cases" / tag
    previous = read_json(previous_folder / "summary.json")
    clean, metadata = original.load_capture(plan["captures"][scene - 1], plan["size"])
    for key, value in metadata.items():
        assert json.loads(json.dumps(value)) == previous[key], (tag, key)
    seed = plan["seeds"] + 100 * scene + original.MODES.index("block")
    assert seed == previous["mask_seed"]
    mask = original.sampling_mask(clean.shape, "block", seed)
    with original.Image.open(previous_folder / "mask.png") as image:
        assert np.array_equal(mask, np.asarray(image, dtype=bool)), tag
    problem = original.Inpainting(clean, mask)
    reference = original.Reference(problem)
    assert problem.mean == previous["observed_mean"]
    assert reference.iterations == previous["reference_iterations"]
    print(f"{tag}: original source, crop and mask verified", flush=True)
    order = list(METHODS)
    random.Random(seed).shuffle(order)
    results = []
    for name in order:
        out = folder / name
        out.mkdir(parents=True, exist_ok=True)
        run_file = out / "result.json"
        if run_file.is_file():
            result = read_json(run_file)
        else:
            method = {"sr2": "sr2", "split_aa": "split_aa", "learned_aa": "learned",
                      "split_noaa": "split_aa", "learned_noaa": "learned"}[name]
            layer = layers.get(name)
            trace_options = {"split_layer": layer if name.startswith("split_") else None}
            if fixed_budget is not None:
                trace_options["budgets"] = (0, fixed_budget)
            result = original.trace(problem, reference, method, layer, out,
                                    fixed_budget or plan["case_cap"], **trace_options)
            if fixed_budget is not None:
                assert result["steps"] == fixed_budget
                expected = HERE / "cases" / tag / name / f"{method}_curve.csv"
                result["verified_archive_rows"] = verify_prefix(expected, out / expected.name)
            result.update(method=name, trace_prefix=method)
            original.write_json(run_file, result)
        print(f"{tag} {name}: {result['hits']}  total={result['seconds']:.2f}s", flush=True)
        results.append(result)
    original.write_json(complete, dict(case=tag, **metadata, mask_seed=seed,
        reference_uncertainty=reference.cert / reference.denominator, results=results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, nargs="+", choices=range(1, 11), default=range(1, 11))
    parser.add_argument("--fixed-budget", type=int, choices=[50])
    args = parser.parse_args()
    plan = read_json(ORIGINAL / "protocol.json")
    assert original.frozen_config() == plan["split"] and original.POLICY == plan["learned_policy"]
    assert (original.KEEP, original.BLOCK, original.RIDGE, original.SMOOTH, original.OBS_L1) == (
        plan["fraction_observed"], plan["pattern_block"], plan["ridge"], plan["smoothness"],
        plan["lambda_observed"])
    settings = dict(original_protocol=plan, cases=[f"{k:02}_block" for k in range(1, 11)],
                    methods=METHODS, checkpoint_sha256=original.sha(original.CHECKPOINT),
                    cpu_threads=torch.get_num_threads(), timing_repetitions=1)
    if args.fixed_budget is None:
        original.write_json(HERE / "protocol.json", settings)
    else:
        assert settings["checkpoint_sha256"] == read_json(HERE / "protocol.json")["checkpoint_sha256"]
    weights = torch.load(original.CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    learned_aa = original.LearnedLayer("residual_inverse").eval()
    learned_noaa = LearnedSplitNoAA("residual_inverse").eval()
    for layer in (learned_aa, learned_noaa):
        layer.load_state_dict(weights)
    layers = dict(split_aa=original.OuterLayer(plan["split"]).eval(),
                  split_noaa=PlainSplit(plan["split"]).eval(),
                  learned_aa=learned_aa, learned_noaa=learned_noaa)
    for scene in args.scenes:
        evaluate(scene, layers, plan, args.fixed_budget)


if __name__ == "__main__":
    main()
