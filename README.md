# A Multifaceted Evaluation Protocol for Training-Free Open-Vocabulary Segmentation

Tianyi Chen\*, Leqian Cheng\*, Jingwen Qian, Hang Zhou and Xiao Luo · *Equal contribution*

Transactions on Machine Learning Research, 2026. [Paper on OpenReview](https://openreview.net/forum?id=6LG7oFBbLH)

TF-OVS evaluates segmentation quality, sensitivity to the candidate vocabulary, performance across datasets, and inference cost. The benchmark includes four compact semantic segmentation targets and two large-vocabulary counterparts. Datasets, model weights and predictions are supplied locally.

## Quick start

From a Python 3.10+ environment, run the harness on synthetic images. The smoke test builds a manifest, runs two shards, merges their predictions and scores the result.

```bash
git clone https://github.com/Ricardo-ChenTY/TF-OVS.git
cd TF-OVS
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/smoke_test.py
```

## Reproduce the benchmark

| Goal | Inputs | Instructions |
| --- | --- | --- |
| Evaluate a method or score saved masks | Validation images, annotations and method-specific weights or predictions | [Datasets and evaluation](docs/reproduction/README.md#datasets-and-evaluation) |
| Expand a vocabulary while keeping ground truth fixed | Class lists for preparation, images and model weights for inference | [Fixed-GT experiment and Table 9](docs/reproduction/README.md#fixed-gt-vocabulary-expansion) |
| Recompute the published latency intervals and CLIPtrase scores on CPU | Archived measurements and confusion matrices, restored on demand | [Statistics replay](docs/reproduction/README.md#replay-the-published-statistics) |
| Rerun the five matched E4 configurations on a GPU | Licensed validation data, pinned models and a compatible Linux/NVIDIA environment | [E4 inference](docs/e4.md) |

The CPU replay downloads a SHA-256-verified measurement bundle from the [camera-ready release](https://github.com/Ricardo-ChenTY/TF-OVS/releases/tag/v1.0.0) and writes its tables to a new directory under `runs/`.

```bash
python scripts/fetch_reproduction_inputs.py
python scripts/reproduce_published_statistics.py --out runs/published-statistics
```

The `src/tf_ovos/` package implements the adapters, evaluation metrics and run pipeline. `configs/` contains the benchmark definitions, class vocabularies, label mappings and model inventories. Generated manifests, caches and experiment outputs are ignored by Git.

## Citation

```bibtex
@article{chen2026multifaceted,
  title   = {A Multifaceted Evaluation Protocol for Training-Free Open-Vocabulary Segmentation},
  author  = {Chen, Tianyi and Cheng, Leqian and Qian, Jingwen and Zhou, Hang and Luo, Xiao},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=6LG7oFBbLH}
}
```
