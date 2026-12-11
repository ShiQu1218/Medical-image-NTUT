# Preprocessing study without the presence gate

WeVisOne / nnU-Net: model output as is. YOLO: conf >= 0.25. False-positive rates differ a lot between models, so use this to see whether a model changed, not to rank operating points.

Cells: lesion Dice / miss % / normal-image FPR %.

| Model | Training → test input | busi:test | uclm:all | busuc:all | busbra:test | breast:all |
|---|---|---|---|---|---|---|
| WeVisOne | clean → clean | 0.829 / 1.5 / 46.7 | 0.611 / 16.7 / 21.7 | 0.880 / 0.9 / – | 0.733 / 4.4 / – | 0.701 / 13.2 / 41.7 |
| WeVisOne | clean → CLAHE | 0.772 / 7.6 / 13.3 | 0.570 / 21.4 / 16.2 | 0.845 / 1.7 / – | 0.676 / 5.0 / – | 0.614 / 23.3 / 50.0 |
| WeVisOne | clean → despeckle | 0.824 / 0.0 / 73.3 | 0.636 / 17.7 / 54.0 | 0.877 / 0.8 / – | 0.742 / 2.7 / – | 0.699 / 12.8 / 50.0 |
| YOLO | clean → clean | 0.774 / 7.1 / 16.7 | 0.476 / 40.5 / 44.5 | 0.625 / 19.4 / – | 0.398 / 48.8 / – | 0.443 / 45.2 / 33.3 |
| YOLO | clean → CLAHE | 0.667 / 19.2 / 23.3 | 0.391 / 52.4 / 29.0 | 0.470 / 34.8 / – | 0.325 / 57.2 / – | 0.342 / 54.2 / 25.0 |
| YOLO | clean → despeckle | 0.755 / 5.6 / 23.3 | 0.525 / 31.5 / 60.4 | 0.731 / 7.7 / – | 0.505 / 34.4 / – | 0.537 / 30.3 / 41.7 |
| nnU-Net | clean → clean | 0.823 / 0.0 / 30.0 | 0.493 / 26.2 / 72.3 | 0.819 / 0.9 / – | 0.677 / 11.8 / – | 0.554 / 28.6 / 50.0 |
| nnU-Net | clean → CLAHE | 0.731 / 9.1 / 10.0 | 0.444 / 38.1 / 39.4 | 0.803 / 1.0 / – | 0.565 / 22.2 / – | 0.527 / 27.0 / 50.0 |
| nnU-Net | clean → despeckle | 0.831 / 0.0 / 40.0 | 0.520 / 23.5 / 75.7 | 0.821 / 0.5 / – | 0.685 / 10.4 / – | 0.593 / 24.6 / 75.0 |
| WeVisOne full-ViT | clean → clean | 0.829 / 3.0 / 26.7 | 0.687 / 13.7 / 21.9 | 0.889 / 0.4 / – | 0.812 / 1.4 / – | 0.682 / 18.0 / 50.0 |
| WeVisOne full-ViT | clean → CLAHE | 0.821 / 3.5 / 16.7 | 0.668 / 15.9 / 17.3 | 0.882 / 0.7 / – | 0.790 / 3.6 / – | 0.668 / 20.0 / 50.0 |
| WeVisOne full-ViT | clean → despeckle | 0.829 / 2.5 / 33.3 | 0.720 / 11.7 / 25.1 | 0.894 / 0.3 / – | 0.823 / 1.0 / – | 0.714 / 13.8 / 50.0 |
| WeVisOne | CLAHE → CLAHE | 0.802 / 3.0 / 33.3 | 0.604 / 16.8 / 39.4 | 0.850 / 2.1 / – | 0.667 / 7.6 / – | 0.686 / 13.4 / 58.3 |
| YOLO | CLAHE → CLAHE | 0.795 / 6.1 / 3.3 | 0.528 / 30.9 / 62.8 | 0.558 / 25.9 / – | 0.397 / 48.0 / – | 0.519 / 35.6 / 41.7 |
| nnU-Net | CLAHE → CLAHE | 0.797 / 4.5 / 30.0 | 0.577 / 17.7 / 72.8 | 0.844 / 0.4 / – | 0.693 / 9.4 / – | 0.588 / 20.6 / 75.0 |
| WeVisOne | despeckle → despeckle | 0.804 / 5.1 / 40.0 | 0.637 / 16.8 / 49.2 | 0.871 / 0.9 / – | 0.703 / 4.3 / – | 0.718 / 9.0 / 50.0 |
| YOLO | despeckle → despeckle | 0.778 / 7.1 / 3.3 | 0.455 / 42.4 / 34.4 | 0.636 / 18.8 / – | 0.392 / 47.5 / – | 0.426 / 44.8 / 33.3 |
| nnU-Net | despeckle → despeckle | 0.819 / 1.5 / 30.0 | 0.470 / 33.1 / 58.2 | 0.794 / 3.5 / – | 0.654 / 16.0 / – | 0.546 / 30.2 / 0.0 |

## Non-empty predictions removed by the gate (BUSI-trained, summed over 3 seeds)

| Model | rule | busi:test | uclm:all | busuc:all | busbra:test | breast:all | qamebi:all |
|---|---|---:|---:|---:|---:|---:|---:|
| full-ViT | q90 | 0 / 201 | 0 / 982 | 0 / 2428 | 0 / 1114 | 0 / 639 | 0 / 681 |
| full-ViT | max | 16 / 201 | 268 / 982 | 16 / 2428 | 31 / 1114 | 129 / 639 | 46 / 681 |
| LLM LoRA | q90 | 0 / 212 | 20 / 985 | 1 / 2431 | 0 / 1120 | 2 / 682 | 0 / 688 |
| LLM LoRA | max | 2 / 212 | 44 / 985 | 3 / 2431 | 3 / 1120 | 11 / 682 | 4 / 688 |
