# Reproducing TF-OVS

Run the commands from the checkout root. The package name is `tf_ovos`. The CPU examples use the [quick-start environment](../../README.md#quick-start). To use Conda, run `conda env create -f environment.yml` and activate `training-free-open-vocabulary-segmentation`.

## Datasets and evaluation

The download helpers use Bash, `wget` and the system archive utilities. The preparation name selects a dataset in `prepare_manifests.py`. The benchmark key selects its validation split in `run_benchmark`.

| Target | Download helper under `scripts/` | Preparation name | Benchmark key | Classes | Void ID |
| --- | --- | --- | --- | ---: | ---: |
| PASCAL VOC 2012 | `dl_voc20.sh` | `voc20` | `voc20_val` | 20 | 255 |
| PASCAL Context-59 | `dl_context.sh` | `context59` | `context59_val` | 59 | 255 |
| PASCAL Context-459 | `dl_context.sh` | `context459` | `context459_val` | 459 | 65535 |
| ADE20K-150 | `dl_ade20k.sh` | `ade20k150` | `ade20k150_val` | 150 | 255 |
| ADE20K-847 | `dl_ade20k.sh --847 --no-150` | `ade20k847` | `ade20k847_val` | 847 | 65535 |
| COCO-Stuff-171 | `dl_coco_stuff.sh` | `coco_stuff171` | `coco_stuff171_val` | 171 | 255 |

For VOC, this sequence checks the complete evaluation path on the first 20 validation images. The debug adapter copies the ground truth, so its expected mIoU is 1.0. Remove `--limit 20` when evaluating a full split with a model.

```bash
bash scripts/prepare_workspace.sh
bash scripts/dl_voc20.sh
python scripts/prepare_manifests.py --dataset voc20
python -m tf_ovos.run_benchmark --method debug_copy_gt --dataset voc20_val --limit 20 --num-shards 2
```

Raw data goes in `data/raw/`, generated JSONL files in `data/manifests/` and results in `runs/<method>/<benchmark-key>/`. The Context converter reads MATLAB masks with SciPy. To install the data-preparation and table-reporting dependencies, run `python -m pip install -e '.[data,tables]'`. The full ADE20K release is available through the dataset provider's access process. Its 847-class mapping ships with the code. [ADE-847 label mapping](../../configs/label_maps/ade20k847_official_ids.json)

### Run a model

`python -m tf_ovos.run_method --list-methods` lists the built-in adapters and their setup requirements. For example, `sam_amg_clip` needs a compatible PyTorch/torchvision build, OpenCLIP, Segment Anything, OpenCV for region filtering, the SAM ViT-H checkpoint and the CLIP naming weights. With those installed and `weights/sam_vit_h_4b8939.pth` in place, run

```bash
python -m tf_ovos.run_benchmark --method sam_amg_clip --dataset voc20_val
```

Methods that use an upstream implementation run in its own environment. The official-config generators look under `third_party/official_methods/` and the analysis scripts read exported label maps under `runs/artifacts/official_predictions/<method>/<target>/`. The recorded upstream revisions indicate which checkouts also had local changes. The separate FreeDA environment is recorded alongside them. [Native checkouts](../../configs/native_revisions.json) · [FreeDA environment](../../configs/freeda_environment.json)

### Score saved semantic masks

A validation JSONL row contains `image_id`, `image_path` and `mask_path`. A prediction row contains the same `image_id` and a `mask_path` pointing to the predicted class-ID image. Relative paths are resolved against the JSONL file that contains them. Supply zero-based predictions or set `--prediction-label-offset` to convert the producing method's encoding.

```bash
python -m tf_ovos.eval \
  --manifest data/manifests/ade20k847_val.jsonl \
  --predictions runs/my_method/ade847/predictions.jsonl \
  --task semantic --num-classes 847 --void-label 65535 \
  --out runs/my_method/ade847/metrics.json
```

Semantic mIoU averages over classes with nonzero union. Context-459 and ADE-847 use 16-bit masks and class 255 is a valid category. E3 keeps each method's documented native settings across targets. The common-GT diagnostic reports coverage alongside conditional MCMR. Native CLIPtrase requires its 336-pixel center crop and its dataset-specific label offsets. Use `python scripts/rescore_cliptrase_native_crop.py --help` when rescoring those predictions.

## Fixed-GT vocabulary expansion

The seed-0 control keeps compact ground truth and the original class IDs fixed as distractors enter the candidate vocabulary. Predictions of added classes count as errors on valid base-class pixels. Prepare the exact nested Context vocabularies on CPU with

```bash
python -m tf_ovos.candidate_expansion --prepare-only --seed 0 \
  --base-vocab configs/vocab/context_59.txt --distractor-vocab configs/vocab/context_459.txt \
  --sizes 59 150 300 459 --out runs/context-seed0-vocab
```

For ADE, use `ade20k_150.txt`, `ade20k_847.txt` and sizes `150 300 500 847`. To run one of the four SAM proposal configurations, select `--method`, supply `--manifest data/manifests/context59_val.jsonl`, omit `--prepare-only` and choose a fresh output directory. The run writes predictions and metrics for each candidate level.

Table 9 aggregates completed run outputs for all 17 configurations. Given the original experiment directory layout with the proposal summaries, native run plans, per-level metrics and verification files, the following writes `seed0_report/curves.csv` and `endpoints.csv` under the selected run. The CPU timing bundle covers a different experiment and does not contain those per-level outputs.

```bash
python scripts/report_fixed_gt_seed0.py \
  --experiment-root /path/to/experiment --run /path/to/fixed-gt-run
```

## Replay the published statistics

```bash
python scripts/fetch_reproduction_inputs.py
python scripts/verify_expanded_e4_code.py
python scripts/reproduce_published_statistics.py --out runs/published-statistics
```

The first command downloads the measurement records, reference tables and frozen E4 protocols from the [v1.0.0 release](https://github.com/Ricardo-ChenTY/TF-OVS/releases/tag/v1.0.0). It verifies the ZIP's SHA-256 before extracting it to an ignored cache. For an offline machine, copy the release asset `tf-ovs-reproduction-inputs-v1.zip` there and pass its path with `--archive`. The source check compares 36 runtime files against both protocols.

The replay reads 20,000 per-image timings and four CLIPtrase confusion matrices. It checks 25 latency rows, 10 paired DINO overhead rows and four score rows against the published tables at absolute tolerance `1e-12`. It writes three CSVs and `verification.json`. Choose a new output directory on each run. To measure fresh model predictions, follow the [GPU instructions](../e4.md).
