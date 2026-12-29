# Robot Task Counter

**Offline multimodal event detection for robotic manipulation.** Identify successful object placements from synchronized RGB and Cartesian pose trajectories, then count completed tasks with temporal event decoding.

This project compares vision-only, robot-state-only, and learned gated-fusion detectors. The focus is on reliable event timing, not just matching the total count.

## Results

Archived internal validation: 5 recordings, 26 confirmed events, 2,010 windows. Models were fitted on a separate 13 recordings (66 events). All variants share the same labels and evaluation protocol.

| Model | Count MAE ↓ | Exact counts ↑ | Precision ↑ | Recall ↑ | Event F1 ↑ |
|---|---:|---:|---:|---:|---:|
| A · Vision | **1.60** | 20% | 33.3% | 23.1% | 27.3% |
| B · State | 2.00 | 20% | 72.2% | **50.0%** | **59.1%** |
| C · Gated fusion | 3.40 | 0% | **77.8%** | 26.9% | 40.0% |

![Archived internal validation benchmark](benchmarks/comparison.png)

**Key finding:** the state-only detector identifies more genuine events; gating improves precision at the cost of recall. Vision has the best aggregate count MAE, yet weak event localization. Equal totals can hide a missed event and a false positive.

These are historical results from the original experiment, not an independent test benchmark or synthetic-demo results. [Benchmark CSV](benchmarks/model_comparison.csv) · [Methodology and limitations](docs/METHODOLOGY.md).

## Architecture

```mermaid
flowchart LR
  R[RGB frames] --> V[Frozen ResNet18]
  P[Cartesian pose] --> M[Motion features]
  V --> A[Vision GRU]
  M --> B[State GRU]
  V --> C[Gated fusion GRU]
  M --> C
  A --> D[Temporal event decoder]
  B --> D
  C --> D
  D --> E[Event times and count]
```

The pipeline pairs messages by timestamps, samples a 10 Hz grid, skips gaps, creates overlapping two-second clips, and converts probabilities into event times using thresholding, peak selection and minimum-gap suppression. Matching is one-to-one within ±0.5 seconds.

## Quick start

Python 3.12 recommended. These commands work from the repository root in PowerShell or Bash.

### 1. Run the lightweight synthetic event demo

```bash
python -m pip install -r requirements-core.txt
python -m examples.event_demo
python -m unittest discover -s tests -v
```

No GPU or model download is needed. The demo deliberately includes a missed event and a false positive despite a correct total count. Tests that require PyTorch are skipped if it is not installed.

### 2. Train and evaluate all three models on toy aligned arrays

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m examples.make_synthetic_data --output demo_data
python -m src.train --manifest demo_data/manifest.json --cache demo_data/aligned --output demo_data/weights --epochs 1
python -m src.predict --recording demo_data/aligned/synthetic_03 --weights demo_data/weights --output demo_data/predictions.json
python -m src.evaluate --manifest demo_data/manifest.json --cache demo_data/aligned --weights demo_data/weights
```

The generated signals are synthetic and the one-epoch run is a pipeline smoke test, not a meaningful benchmark. Output directories must not already exist. CPU-only is sufficient for the demo.

### 3. Use authorized real recordings

Install the full dependencies and follow the [data guide](docs/DATA.md) for the MCAP adapter, aligned array format and local manifest. The same training, prediction and evaluation entry points take local paths. To use separately retained original checkpoints, supply their directory to `--weights`.

## Repository layout

```text
src/
  data/               MCAP message parsing and storage
  preprocessing/      timestamp alignment and RGB decoding
  intake/             validation, feature extraction, cache preparation
  models.py           vision, state and gated temporal models
  dataset.py          manifest and supervised window labels
  train.py            CPU training
  inference.py        checkpoint loading and predictions
  predict.py          single-recording inference CLI
  events.py           window grid and temporal decoding
  scoring.py          one-to-one matching and metrics
  evaluate.py         held-out recording evaluation
examples/             synthetic demonstration and data generator
tests/                deterministic unit and neural smoke tests
benchmarks/           historical aggregate metrics
docs/                 methodology and private-data interface
```

## Scope and reproducibility

This is a research prototype, not a real-time safety or control system. Real recordings, labels, frame images, feature caches and trained weights are intentionally not redistributed in this public package. The aggregate experiment results are retained for context. Synthetic data enables local functional testing, but cannot reproduce the historical benchmark. A real held-out evaluation requires authorized inputs, original checkpoints, split information and compatible dependencies.

The public interfaces were refactored from the original experiment to remove machine-specific data paths. See the methodology for the original hyperparameters and limitations.
