# Table 14: End-to-End Inference Latency

## Results

| Method | Mean ± image-level SD (ms/image) |
|---|---:|
| HED-ODS (τ = 0.55) | 197.565 ± 2.519 |
| HED-Otsu | 200.228 ± 2.320 |
| DQN | 424.841 ± 3.554 |
| PPO | 426.771 ± 3.023 |

Relative to HED-ODS, DQN and PPO require approximately 2.15× and 2.16× the total latency, adding 227.276 and 229.206 ms per image, respectively.

## Measurement protocol

- Measured 200 test images, with five warm-up images per method and five repeated runs.
- Each timed run includes JPEG image loading, HED Caffe inference, score-map conversion to 8-bit confidence, and method-specific processing through the final binary edge map.
- Model loading, output saving, ground-truth evaluation, and offline ODS threshold selection are excluded.
- DQN and PPO use the seed-486 final checkpoints and execute 30 policy steps per image.
- HED-ODS uses threshold 0.55. This threshold is the benchmark reference used for Table 14.
- Standard deviations are population SDs (`ddof=0`) across 200 per-image means, where each image mean is based on five runs.
- Environment: Intel Core i9-14900K CPU, Windows 11, Python 3.14.1, OpenCV 4.13.0 (32 threads), PyTorch 2.11.0+cpu (one intra-op and inter-op thread), Stable-Baselines3 2.8.0.

The HED implementation and model are in the adjacent `HED` project: `HED/src/hed_edge_detection/caffe_backend.py`, `HED/checkpoints/deploy.prototxt`, and `HED/checkpoints/hed_pretrained_bsds.caffemodel`. These external files are not included in this repository. Generated HED maps were within one 8-bit intensity level of the cached maps. The checkpoint SHA-256 is `4b6937684bce9be1ef5163c78ec812dff9a23653bfbb451925210a64ecfaaac7`.

The directly measured end-to-end results supersede estimates formed by adding the separately supplied 370.4 ms padded-HED benchmark to the post-processing-only timings. Those measurements used different inference paths and data; their sum is not a measured Table 14 latency.

## Suggested Table 14 text

> To assess the system-level computational overhead of the proposed framework, we directly measured end-to-end inference latency from reading each input image through HED inference and method-specific processing to the final binary edge map. Across 200 test images, after five warm-up images per method and five repeated runs, the mean latency (± image-level standard deviation) was 197.565 ± 2.519 ms for HED-ODS (τ = 0.55), 200.228 ± 2.320 ms for HED-Otsu, 424.841 ± 3.554 ms for DQN, and 426.771 ± 3.023 ms for PPO. Relative to HED-ODS, DQN and PPO required approximately 2.15× and 2.16× the total latency, adding 227.276 and 229.206 ms per image, respectively. Because image reading and HED inference were included for all methods, the latency differences primarily reflect method-specific processing, including the 30-step policy rollout for the RL methods. Model loading, output saving, ground-truth evaluation, and offline ODS threshold selection were excluded.

**Note:** Latency was measured end to end; image loading is included, while model loading and output saving are excluded.

## Reproducibility

- Benchmark: [`benchmark_end_to_end.py`](../scripts/benchmark_end_to_end.py)
- Raw timings: [`end_to_end_timings.csv`](../runs/inference_timing_seed486/end_to_end_timings.csv)
- Summary: [`end_to_end_summary.json`](../runs/inference_timing_seed486/end_to_end_summary.json)
- Full measurement report: [`cost_report_ko.md`](../runs/inference_timing_seed486/cost_report_ko.md)
