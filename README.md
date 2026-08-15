# FVAA Programming Assignments

All assignments run through [uv](https://docs.astral.sh/uv/), which creates and
syncs the project virtual environment automatically from `pyproject.toml` and
`uv.lock` — no manual pip/venv management required. A
[Taskfile](https://taskfile.dev) provides one test task per assignment.

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Task](https://taskfile.dev/installation/)

## Running the assignments

```bash
task            # run all assignments (PA1-PA4) against the small dataset
task pa1        # PA1: kNN with leave-one-out validation
task pa2        # PA2: kNN report with per-class metrics, time, and memory
task pa3        # PA3: ensemble of three kNNs with different distance metrics
task pa4        # PA4: GPU kNN vs CPU baseline (CPU fallback without cupy)
```

Parameters can be overridden per invocation:

```bash
task pa1 DATA=learning/resources/data/medium.arff K=5 DISTANCE=3 P=4
```

GPU task (requires CUDA 12 hardware/drivers; installs `cupy` via the
`pa4-gpu` extra):

```bash
task pa4:gpu    # PA4 on GPU
```

Scripts can also be run directly with `uv run`, e.g.:

```bash
cd learning/Ned/PA1
uv run kNN.py ../../resources/data/small.arff --distance 1 --k 3
```

## Assignments

All assignments are stdlib-only except PA4's optional GPU support.

| Assignment | Script | Notes |
| --- | --- | --- |
| PA1 | `learning/Ned/PA1/kNN.py` | three distance metrics, confusion matrix |
| PA2 | `learning/Ned/PA2/kNN_report.py` | per-class metrics, time, memory |
| PA3 | `learning/Ned/PA3/kNN_ensemble.py` | three kNNs, majority vote |
| PA4 | `learning/Ned/PA4/knn_gpu.py` | optional cupy (`--extra pa4-gpu`) |

Data files live in `learning/resources/data/` (`small.arff`, `medium.arff`,
`large.arff`). Drifting stream versions of the same data (`small_stream.arff`,
`medium_stream.arff`) are produced by `learning/resources/generate_stream.py`
(`task generate-stream`).
