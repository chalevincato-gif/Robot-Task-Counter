# Methodology and benchmark notes

## Experimental protocol

The archived experiment uses 18 recordings spanning four manipulation task categories, 13 for fitting and 5 for internal validation, with 92 human-confirmed events (66 train, 26 validation). Windows contain 20 aligned frames at 10 Hz, advance by 5 frames, and use an event within ±0.25 s of the center as the positive target. The archive contains 5,156 training and 2,010 validation windows. All three models use the same evaluation intervals and labels.

* A — frozen ResNet18 RGB embeddings, adjacent and contextual changes, bidirectional GRU.
* B — Cartesian pose represented with a rotation-matrix feature, relative motion, velocity, acceleration and speed, bidirectional GRU.
* C — same vision and pose inputs, separate temporal branches and learned gating between logits.

Training uses seed 42, CPU, AdamW (learning rate 0.002, weight decay 0.01), positive-class weighting, batch size 128, 10 epochs, gradient clipping at 2, and training-only normalization. The original decoding uses a 0.95 probability threshold, consecutive candidate peak selection, and suppression of peaks less than 4 s apart. Evaluation uses ±0.5 s one-to-one matching, maximizing matches and then minimizing absolute timing error.

## Interpreting the results

The aggregate CSV records the original internal validation results, not the performance of synthetic data or this distribution's refactored CLI.

Vision achieved the lowest count MAE but only 27.3% event F1. State-only detection had the strongest event F1 (59.1%) and recall (50.0%). Fusion improved precision relative to state-only (77.8% vs 72.2%) but lowered recall (26.9% vs 50.0%). Fusion is not automatically superior.

Examples from the archived analysis: one successful placement was missed by the state and fusion models because neither crossed the threshold, whereas the vision model detected it within the matching tolerance. In another case, merging consecutive responses reduced duplicate candidates, but still retained a false positive after the last confirmed placement.

## Limitations and next experiments

* Five validation recordings are too few for strong generalization claims; an independent held-out test benchmark is not reported.
* A global threshold and 4-second suppression interval are sensitive to cadence and could merge nearby genuine events.
* Frozen image embeddings do not explicitly track object identity or destination geometry.
* Offline bidirectional temporal windows use future context; this is not a real-time controller.
* Compare calibration, threshold sweeps on development data, cross-recording validation, and object-aware representations before claiming improvements.
