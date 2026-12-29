# Data interface

The public package does not contain source recordings, private labels, frame previews, feature caches, or trained checkpoints. Use only data and weights that you have permission to use.

## Aligned recording

For each recording, create a folder `aligned/<recording_id>/` with:

| File | Shape | Format |
|---|---|---|
| `time.npy` | N | Float64 seconds relative to recording start; ordered 10 Hz grid with missing ticks preserved as gaps |
| `pose.npy` | N × 6 | Float32 XYZ in metres, rotation vector in radians |
| `rgb.npy` | N × 512 | Float32 frozen ResNet18 image embeddings |

Do not interpolate across missing windows or mix samples from different recordings. The code expects a shared time axis. Embeddings are generated from 224×224 JPEG RGB frames using ImageNet ResNet18 V1 preprocessing.

## Manifest

A JSON list of recordings, split at recording level before creating windows:

```json
[
  {"id": "recording_01", "split": "train", "events": [4.45, 11.45], "coverage": [[0, 20]], "uncertain": []},
  {"id": "recording_02", "split": "val", "events": [7.95], "coverage": [[0, 20]], "uncertain": [[14, 16]]}
]
```

Illustrative times only. Events are manually confirmed successful placements in seconds; completion requires the object to be stable in the intended destination. Coverage intervals mark reviewed time; uncertain intervals exclude ambiguous regions. Use distinct recording IDs, and leave the final test split untouched during tuning. Keep the manifest and files outside version control.

## MCAP adapter

The original intake adapter supports JSON MCAP with RGB topic `/head/camera/color/image_raw`, pose topic `/right/robot_arm/cartesian_pose`, and hand topic `/right/hand/state/yinshi`. The hand channel is checked during intake even though the benchmark models only use RGB and Cartesian pose. Other robot schemas need a custom adapter.

Obtain the trusted ResNet18 IMAGENET1K_V1 weights separately (not bundled). The adapter checks the exact SHA-256. Compute the trusted SHA-256 of an authorized source recording before calling:

```bash
python -m src.intake.preparation --source private/recording.mcap --dest aligned/recording_01 --rid recording_01 --weights private/resnet18-f37072fd.pth --sha256 YOUR_TRUSTED_SHA256
```

The adapter produces an aligned cache, quality metadata and local intermediate frames. Allow sufficient disk space. Keep all outputs private unless redistribution is authorized.

Original benchmark metrics were generated before this public-facing manifest/CLI refactor, using the same model architectures and event scoring. Exact end-to-end numerical reproduction requires the original aligned inputs, labels, splits, checkpoint files and software environment.
