# Time-scaled inertial splitting for image reconstruction

This repository contains the training, reconstruction, baseline, and plotting code for the two SIDD block-inpainting experiments in the paper. Each regime compares nine methods on four scenes. The repository includes both released checkpoints and the per-scene and aggregate results used in the paper.

## Setup

Use Python 3.12. Install the dependencies with:

```sh
python -m pip install -r requirements.txt
```

Obtain **SIDD Small sRGB** from the [official SIDD page](https://abdokamel.github.io/sidd/). Put the clean PNG files under `data/<capture>/GT_SRGB_010.PNG` or set `SIDD_DATA_DIR` to the directory containing the capture folders. The required folders, image hashes, crops, and mask seeds are listed in `sidd_pixel_inpainting_20261129/cases/*_block/summary.json`. The solver checks the images against those hashes. The SIDD images are supplied separately by the dataset provider.

## Reproduce the experiments

```sh
python reproduce.py --regime strong --scene 2 --smoke
python reproduce.py --regime convex --scene 4 --smoke
python reproduce.py
python make_figures.py --fresh
```

The full run uses 160 outer steps as the initial cap and reruns the methods listed in the paper with a cap of 2,000. It uses S02, S03, S06, and S07 for the strongly convex objective and S04, S05, S08, and S10 for the general convex objective. The fixed reconstruction budgets are 10 and 20 steps, respectively. Completed methods are skipped when the command is resumed. Solver timings vary across machines.

Run `python make_figures.py` to regenerate the convergence curves and PSNR charts from `published_results/` without downloading images. The `--fresh` option summarizes completed full runs and also generates the reconstruction montages. Outputs go to `figures/`.

## Train the residual networks

```sh
python train_models.py strong
python train_models.py convex
```

These commands train for 160 updates in the strongly convex regime and 120 in the general convex regime. They reconstruct the training and validation inputs from scikit-image example photos. On first use, scikit-image may download some of the photos. Training writes fresh checkpoints and logs to `trained_models/`. Benchmark runs use the released checkpoints bundled with the repository.
