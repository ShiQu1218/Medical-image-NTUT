Input-preprocessing study (preprocess.py, queue_preprocess.ps1) -> runs/comparison/PREPROCESS.md + preprocess.json

A) Test-time only: BUSI-trained baselines (WeVisOne baseline_s42-44 gate, full-ViT vitfull_s42-44 q90 gate, YOLO busi_m_s42-44 cal, nnU-Net busi_s0 gate)
   on preprocessed inputs. Main rule: thresholds frozen on clean busi:val (the deployed model is unchanged).
   Secondary: thresholds re-calibrated on busi:val~X (same preprocessing applied to the val set).
B) Train + test: models retrained on busi:train~X (val busi:val~X), tested on ~X (and noicon-X for UCLM).
Paired patient-cluster bootstrap (analyze.paired_bootstrap, seed-averaged per image), condition minus clean,
Holm over every p-value in the bootstrap table. Cached predictions only, no inference.

Cells: lesion Dice / miss % (zero overlap) / normal-image FPR % (mean over seeds; nnU-Net 1 run). BUS_UC and BUS-BRA test have no normal images. '=' : preprocessing is a no-op on that cohort.

## A. Test-time preprocessing, thresholds frozen on clean busi:val

| Model | Input | busi:test | uclm:all | busuc:all | busbra:test | breast:all |
|---|---|---|---|---|---|---|
| WeVisOne | clean | 0.829 / 1.5 / 40.0 | 0.607 / 17.4 / 18.9 | 0.879 / 1.0 / – | 0.732 / 4.6 / – | 0.694 / 14.4 / 33.3 |
| WeVisOne | noicon | = | 0.622 / 16.0 / 19.2 | = | = | = |
| WeVisOne | CLAHE | 0.745 / 12.1 / 13.3 | 0.561 / 22.8 / 14.0 | 0.844 / 2.4 / – | 0.675 / 5.3 / – | 0.606 / 24.7 / 41.7 |
| WeVisOne | despeckle | 0.822 / 1.0 / 63.3 | 0.628 / 18.8 / 43.8 | 0.877 / 0.9 / – | 0.742 / 2.7 / – | 0.690 / 14.3 / 41.7 |
| WeVisOne | noicon+CLAHE | = | 0.571 / 21.0 / 14.2 | = | = | = |
| WeVisOne | noicon+despeckle | = | 0.668 / 12.8 / 24.9 | = | = | = |
| YOLO | clean | 0.704 / 20.2 / 0.0 | 0.380 / 56.3 / 12.7 | 0.502 / 42.5 / – | 0.291 / 66.2 / – | 0.335 / 61.5 / 16.7 |
| YOLO | noicon | = | 0.381 / 56.3 / 9.5 | = | = | = |
| YOLO | CLAHE | 0.549 / 39.9 / 6.7 | 0.295 / 66.7 / 6.4 | 0.312 / 64.3 / – | 0.202 / 76.8 / – | 0.235 / 71.7 / 16.7 |
| YOLO | despeckle | 0.702 / 19.7 / 0.0 | 0.422 / 50.4 / 21.2 | 0.654 / 24.3 / – | 0.382 / 54.9 / – | 0.421 / 50.4 / 25.0 |
| YOLO | noicon+CLAHE | = | 0.301 / 65.9 / 5.2 | = | = | = |
| YOLO | noicon+despeckle | = | 0.431 / 49.6 / 16.9 | = | = | = |
| YOLO | clean, icon dets dropped post hoc |  | 0.381 / 56.3 / 9.3 |  |  |  |
| nnU-Net | clean | 0.642 / 28.8 / 0.0 | 0.156 / 81.5 / 4.1 | 0.572 / 33.7 / – | 0.284 / 66.3 / – | 0.218 / 73.8 / 0.0 |
| nnU-Net | noicon | = | 0.160 / 81.5 / 2.6 | = | = | = |
| nnU-Net | CLAHE | 0.430 / 51.5 / 0.0 | 0.119 / 86.5 / 0.7 | 0.517 / 40.2 / – | 0.224 / 72.7 / – | 0.143 / 82.1 / 0.0 |
| nnU-Net | despeckle | 0.651 / 27.3 / 0.0 | 0.167 / 78.5 / 6.0 | 0.616 / 28.1 / – | 0.307 / 63.1 / – | 0.251 / 69.8 / 0.0 |
| nnU-Net | noicon+CLAHE | = | 0.119 / 86.5 / 0.7 | = | = | = |
| nnU-Net | noicon+despeckle | = | 0.170 / 78.8 / 5.3 | = | = | = |
| WeVisOne full-ViT q90 | clean | 0.829 / 3.0 / 26.7 | 0.687 / 13.7 / 21.9 | 0.889 / 0.4 / – | 0.812 / 1.4 / – | 0.682 / 18.0 / 50.0 |
| WeVisOne full-ViT q90 | noicon | = | 0.681 / 15.0 / 20.8 | = | = | = |
| WeVisOne full-ViT q90 | CLAHE | 0.821 / 3.5 / 16.7 | 0.668 / 15.9 / 17.3 | 0.882 / 0.7 / – | 0.790 / 3.6 / – | 0.668 / 20.0 / 50.0 |
| WeVisOne full-ViT q90 | despeckle | 0.829 / 2.5 / 33.3 | 0.720 / 11.7 / 25.1 | 0.894 / 0.3 / – | 0.823 / 1.0 / – | 0.714 / 13.8 / 50.0 |
| WeVisOne full-ViT q90 | noicon+CLAHE | = | 0.657 / 17.3 / 16.5 | = | = | = |
| WeVisOne full-ViT q90 | noicon+despeckle | = | 0.714 / 12.6 / 25.5 | = | = | = |

### A. AUROC (image-level presence score, threshold-free)

| Model | Input | busi:test | uclm:all | breast:all |
|---|---|---|---|---|
| WeVisOne | clean | 0.976 | 0.937 | 0.902 |
| WeVisOne | noicon | = | 0.936 | = |
| WeVisOne | CLAHE | 0.977 | 0.921 | 0.821 |
| WeVisOne | despeckle | 0.954 | 0.923 | 0.880 |
| WeVisOne | noicon+CLAHE | = | 0.923 | = |
| WeVisOne | noicon+despeckle | = | 0.936 | = |
| YOLO | clean | 0.960 | 0.731 | 0.614 |
| YOLO | noicon | = | 0.745 | = |
| YOLO | CLAHE | 0.880 | 0.721 | 0.606 |
| YOLO | despeckle | 0.961 | 0.723 | 0.721 |
| YOLO | noicon+CLAHE | = | 0.735 | = |
| YOLO | noicon+despeckle | = | 0.738 | = |
| nnU-Net | clean | 0.992 | 0.681 | 0.702 |
| nnU-Net | noicon | = | 0.713 | = |
| nnU-Net | CLAHE | 0.945 | 0.707 | 0.659 |
| nnU-Net | despeckle | 0.992 | 0.690 | 0.814 |
| nnU-Net | noicon+CLAHE | = | 0.721 | = |
| nnU-Net | noicon+despeckle | = | 0.720 | = |
| WeVisOne full-ViT q90 | clean | 0.981 | 0.931 | 0.810 |
| WeVisOne full-ViT q90 | noicon | = | 0.928 | = |
| WeVisOne full-ViT q90 | CLAHE | 0.987 | 0.926 | 0.770 |
| WeVisOne full-ViT q90 | despeckle | 0.979 | 0.931 | 0.879 |
| WeVisOne full-ViT q90 | noicon+CLAHE | = | 0.923 | = |
| WeVisOne full-ViT q90 | noicon+despeckle | = | 0.925 | = |

## A'. Test-time preprocessing, thresholds re-calibrated on busi:val~X

| Model | Input | busi:test | uclm:all | busuc:all | busbra:test | breast:all |
|---|---|---|---|---|---|---|
| WeVisOne | CLAHE | 0.756 / 10.6 / 13.3 | 0.565 / 22.2 / 15.2 | 0.845 / 2.1 / – | 0.675 / 5.3 / – | 0.612 / 23.7 / 50.0 |
| WeVisOne | despeckle | 0.791 / 6.6 / 26.7 | 0.582 / 25.3 / 9.9 | 0.872 / 1.7 / – | 0.732 / 4.4 / – | 0.626 / 23.3 / 25.0 |
| WeVisOne | noicon+CLAHE | = | 0.581 / 19.9 / 15.0 | = | = | = |
| WeVisOne | noicon+despeckle | = | 0.620 / 20.3 / 10.3 | = | = | = |
| YOLO | CLAHE | 0.516 / 43.9 / 3.3 | 0.254 / 71.9 / 2.0 | 0.225 / 74.8 / – | 0.155 / 82.7 / – | 0.198 / 76.5 / 16.7 |
| YOLO | despeckle | 0.569 / 37.9 / 0.0 | 0.300 / 66.5 / 6.1 | 0.448 / 50.3 / – | 0.236 / 73.0 / – | 0.302 / 65.5 / 8.3 |
| YOLO | noicon+CLAHE | = | 0.257 / 71.7 / 2.1 | = | = | = |
| YOLO | noicon+despeckle | = | 0.302 / 66.3 / 6.3 | = | = | = |
| nnU-Net | CLAHE | 0.458 / 48.5 / 0.0 | 0.170 / 80.8 / 1.4 | 0.557 / 35.5 / – | 0.244 / 70.3 / – | 0.168 / 79.4 / 0.0 |
| nnU-Net | despeckle | 0.509 / 43.9 / 0.0 | 0.105 / 86.5 / 2.6 | 0.488 / 43.0 / – | 0.203 / 75.7 / – | 0.127 / 84.1 / 0.0 |
| nnU-Net | noicon+CLAHE | = | 0.170 / 80.8 / 1.4 | = | = | = |
| nnU-Net | noicon+despeckle | = | 0.104 / 86.9 / 2.1 | = | = | = |
| WeVisOne full-ViT q90 | CLAHE | 0.805 / 6.1 / 10.0 | 0.647 / 18.8 / 14.7 | 0.879 / 1.1 / – | 0.788 / 3.9 / – | 0.625 / 25.1 / 50.0 |
| WeVisOne full-ViT q90 | despeckle | 0.824 / 3.5 / 26.7 | 0.706 / 13.8 / 22.2 | 0.894 / 0.3 / – | 0.823 / 1.0 / – | 0.698 / 16.0 / 33.3 |
| WeVisOne full-ViT q90 | noicon+CLAHE | = | 0.633 / 21.0 / 13.4 | = | = | = |
| WeVisOne full-ViT q90 | noicon+despeckle | = | 0.696 / 15.4 / 23.1 | = | = | = |

## B. Trained and tested with the same preprocessing (thresholds on busi:val~X)

| Model | Training input → test input | busi:test | uclm:all | busuc:all | busbra:test | breast:all |
|---|---|---|---|---|---|---|
| WeVisOne | CLAHE → CLAHE | 0.789 / 6.1 / 16.7 | 0.590 / 20.0 / 24.6 | 0.849 / 2.5 / – | 0.667 / 7.9 / – | 0.667 / 17.1 / 50.0 |
| WeVisOne | CLAHE → noicon+CLAHE | = | 0.603 / 17.7 / 19.6 | = | = | = |
| YOLO | CLAHE → CLAHE | 0.645 / 29.3 / 0.0 | 0.388 / 56.2 / 8.4 | 0.271 / 70.4 / – | 0.200 / 77.2 / – | 0.348 / 59.7 / 33.3 |
| YOLO | CLAHE → noicon+CLAHE | = | 0.392 / 55.9 / 5.0 | = | = | = |
| nnU-Net | CLAHE → CLAHE | 0.626 / 28.8 / 0.0 | 0.172 / 78.5 / 4.1 | 0.688 / 20.0 / – | 0.439 / 46.3 / – | 0.272 / 67.5 / 25.0 |
| nnU-Net | CLAHE → noicon+CLAHE | = | 0.190 / 77.3 / 2.9 | = | = | = |
| WeVisOne | despeckle → despeckle | 0.622 / 29.8 / 0.0 | 0.376 / 53.5 / 3.5 | 0.854 / 3.5 / – | 0.668 / 12.5 / – | 0.531 / 36.2 / 8.3 |
| WeVisOne | despeckle → noicon+despeckle | = | 0.390 / 52.1 / 2.4 | = | = | = |
| YOLO | despeckle → despeckle | 0.714 / 16.2 / 0.0 | 0.387 / 54.4 / 17.4 | 0.540 / 36.2 / – | 0.307 / 62.4 / – | 0.351 / 57.9 / 33.3 |
| YOLO | despeckle → noicon+despeckle | = | 0.387 / 54.7 / 10.6 | = | = | = |
| nnU-Net | despeckle → despeckle | 0.533 / 40.9 / 0.0 | 0.059 / 93.1 / 0.5 | 0.130 / 85.0 / – | 0.114 / 86.1 / – | 0.120 / 85.7 / 0.0 |
| nnU-Net | despeckle → noicon+despeckle | = | 0.059 / 93.1 / 0.2 | = | = | = |

## Paired bootstrap vs clean (condition − clean; patient-cluster resamples; Holm over this table)

| Comparison | images / patients | Δ FPR pp [95% CI] | Holm p | Δ lesion Dice [95% CI] | Holm p |
|---|---|---:|---:|---:|---:|
| A / WeVisOne / uclm:all / noicon − clean | 679 / 38 | +0.3 [-1.1, +1.7] | 1 | +0.015 [+0.001, +0.031] | 1 |
| A / WeVisOne / busi:test / CLAHE − clean | 76 / 76 | -26.7 [-50.0, -6.7] | 1 | -0.085 [-0.135, -0.040] | 0.03 |
| A / WeVisOne / uclm:all / CLAHE − clean | 679 / 38 | -4.9 [-7.8, -2.3] | 0.03 | -0.046 [-0.067, -0.023] | 0.03 |
| A / WeVisOne / busuc:all / CLAHE − clean | 811 / 811 | – | – | -0.035 [-0.046, -0.025] | 0.03 |
| A / WeVisOne / busbra:test / CLAHE − clean | 374 / 212 | – | – | -0.057 [-0.080, -0.034] | 0.03 |
| A / WeVisOne / breast:all / CLAHE − clean | 256 / 256 | +8.3 [+0.0, +33.3] | 1 | -0.087 [-0.121, -0.056] | 0.03 |
| A / WeVisOne / busi:test / despeckle − clean | 76 / 76 | +23.3 [+0.0, +45.5] | 1 | -0.008 [-0.037, +0.020] | 1 |
| A / WeVisOne / uclm:all / despeckle − clean | 679 / 38 | +24.9 [+21.3, +28.9] | 0.03 | +0.021 [-0.005, +0.053] | 1 |
| A / WeVisOne / busuc:all / despeckle − clean | 811 / 811 | – | – | -0.002 [-0.009, +0.006] | 1 |
| A / WeVisOne / busbra:test / despeckle − clean | 374 / 212 | – | – | +0.009 [-0.009, +0.027] | 1 |
| A / WeVisOne / breast:all / despeckle − clean | 256 / 256 | +8.3 [+0.0, +33.3] | 1 | -0.004 [-0.029, +0.022] | 1 |
| A / WeVisOne / uclm:all / noicon+CLAHE − clean | 679 / 38 | -4.7 [-7.5, -2.3] | 0.03 | -0.036 [-0.059, -0.012] | 0.33 |
| A / WeVisOne / uclm:all / noicon+despeckle − clean | 679 / 38 | +6.0 [+3.5, +8.6] | 0.03 | +0.062 [+0.033, +0.099] | 0.03 |
| A / YOLO / uclm:all / noicon − clean | 679 / 38 | -3.2 [-4.5, -1.9] | 0.03 | +0.002 [-0.004, +0.009] | 1 |
| A / YOLO / busi:test / CLAHE − clean | 76 / 76 | +6.7 [+0.0, +16.7] | 1 | -0.156 [-0.220, -0.098] | 0.03 |
| A / YOLO / uclm:all / CLAHE − clean | 679 / 38 | -6.4 [-8.4, -4.2] | 0.03 | -0.085 [-0.125, -0.048] | 0.03 |
| A / YOLO / busuc:all / CLAHE − clean | 811 / 811 | – | – | -0.190 [-0.208, -0.172] | 0.03 |
| A / YOLO / busbra:test / CLAHE − clean | 374 / 212 | – | – | -0.088 [-0.113, -0.064] | 0.03 |
| A / YOLO / breast:all / CLAHE − clean | 256 / 256 | +0.0 [+0.0, +0.0] | 1 | -0.099 [-0.126, -0.073] | 0.03 |
| A / YOLO / busi:test / despeckle − clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | -0.002 [-0.030, +0.025] | 1 |
| A / YOLO / uclm:all / despeckle − clean | 679 / 38 | +8.5 [+6.3, +10.7] | 0.03 | +0.042 [+0.018, +0.074] | 0.035 |
| A / YOLO / busuc:all / despeckle − clean | 811 / 811 | – | – | +0.152 [+0.133, +0.171] | 0.03 |
| A / YOLO / busbra:test / despeckle − clean | 374 / 212 | – | – | +0.091 [+0.067, +0.117] | 0.03 |
| A / YOLO / breast:all / despeckle − clean | 256 / 256 | +8.3 [+0.0, +33.3] | 1 | +0.087 [+0.061, +0.115] | 0.03 |
| A / YOLO / uclm:all / noicon+CLAHE − clean | 679 / 38 | -7.6 [-9.7, -5.3] | 0.03 | -0.079 [-0.118, -0.044] | 0.03 |
| A / YOLO / uclm:all / noicon+despeckle − clean | 679 / 38 | +4.2 [+2.1, +6.1] | 0.03 | +0.051 [+0.026, +0.084] | 0.03 |
| A / nnU-Net / uclm:all / noicon − clean | 679 / 38 | -1.4 [-3.4, +0.0] | 1 | +0.004 [-0.006, +0.015] | 1 |
| A / nnU-Net / busi:test / CLAHE − clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | -0.212 [-0.305, -0.126] | 0.03 |
| A / nnU-Net / uclm:all / CLAHE − clean | 679 / 38 | -3.3 [-5.8, -1.3] | 0.069 | -0.037 [-0.084, +0.012] | 1 |
| A / nnU-Net / busuc:all / CLAHE − clean | 811 / 811 | – | – | -0.055 [-0.080, -0.029] | 0.03 |
| A / nnU-Net / busbra:test / CLAHE − clean | 374 / 212 | – | – | -0.060 [-0.100, -0.021] | 0.27 |
| A / nnU-Net / breast:all / CLAHE − clean | 256 / 256 | +0.0 [+0.0, +0.0] | 1 | -0.075 [-0.112, -0.039] | 0.03 |
| A / nnU-Net / busi:test / despeckle − clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | +0.009 [-0.000, +0.024] | 1 |
| A / nnU-Net / uclm:all / despeckle − clean | 679 / 38 | +1.9 [+0.7, +3.1] | 0.44 | +0.011 [+0.003, +0.021] | 0.13 |
| A / nnU-Net / busuc:all / despeckle − clean | 811 / 811 | – | – | +0.044 [+0.028, +0.061] | 0.03 |
| A / nnU-Net / busbra:test / despeckle − clean | 374 / 212 | – | – | +0.023 [+0.006, +0.041] | 0.81 |
| A / nnU-Net / breast:all / despeckle − clean | 256 / 256 | +0.0 [+0.0, +0.0] | 1 | +0.032 [+0.011, +0.056] | 0.13 |
| A / nnU-Net / uclm:all / noicon+CLAHE − clean | 679 / 38 | -3.3 [-5.8, -1.3] | 0.069 | -0.037 [-0.084, +0.012] | 1 |
| A / nnU-Net / uclm:all / noicon+despeckle − clean | 679 / 38 | +1.2 [-0.7, +3.0] | 1 | +0.014 [-0.000, +0.031] | 1 |
| A / WeVisOne full-ViT q90 / uclm:all / noicon − clean | 679 / 38 | -1.1 [-2.2, -0.2] | 1 | -0.006 [-0.015, +0.002] | 1 |
| A / WeVisOne full-ViT q90 / busi:test / CLAHE − clean | 76 / 76 | -10.0 [-23.8, +4.8] | 1 | -0.008 [-0.028, +0.011] | 1 |
| A / WeVisOne full-ViT q90 / uclm:all / CLAHE − clean | 679 / 38 | -4.6 [-6.3, -3.0] | 0.03 | -0.020 [-0.040, -0.002] | 1 |
| A / WeVisOne full-ViT q90 / busuc:all / CLAHE − clean | 811 / 811 | – | – | -0.007 [-0.013, -0.003] | 0.22 |
| A / WeVisOne full-ViT q90 / busbra:test / CLAHE − clean | 374 / 212 | – | – | -0.022 [-0.037, -0.008] | 0.22 |
| A / WeVisOne full-ViT q90 / breast:all / CLAHE − clean | 256 / 256 | +0.0 [+0.0, +0.0] | 1 | -0.014 [-0.034, +0.006] | 1 |
| A / WeVisOne full-ViT q90 / busi:test / despeckle − clean | 76 / 76 | +6.7 [-8.3, +25.0] | 1 | +0.000 [-0.011, +0.013] | 1 |
| A / WeVisOne full-ViT q90 / uclm:all / despeckle − clean | 679 / 38 | +3.3 [+1.9, +4.7] | 0.03 | +0.033 [+0.017, +0.050] | 0.03 |
| A / WeVisOne full-ViT q90 / busuc:all / despeckle − clean | 811 / 811 | – | – | +0.004 [-0.000, +0.009] | 1 |
| A / WeVisOne full-ViT q90 / busbra:test / despeckle − clean | 374 / 212 | – | – | +0.011 [+0.003, +0.020] | 0.58 |
| A / WeVisOne full-ViT q90 / breast:all / despeckle − clean | 256 / 256 | +0.0 [+0.0, +0.0] | 1 | +0.032 [+0.018, +0.047] | 0.03 |
| A / WeVisOne full-ViT q90 / uclm:all / noicon+CLAHE − clean | 679 / 38 | -5.3 [-7.4, -3.3] | 0.03 | -0.030 [-0.051, -0.012] | 0.13 |
| A / WeVisOne full-ViT q90 / uclm:all / noicon+despeckle − clean | 679 / 38 | +3.6 [+2.0, +5.2] | 0.03 | +0.026 [+0.013, +0.040] | 0.03 |
| B / WeVisOne / busi:test / CLAHE → CLAHE − clean → clean | 76 / 76 | -23.3 [-44.4, -4.8] | 1 | -0.041 [-0.069, -0.017] | 0.03 |
| B / WeVisOne / uclm:all / CLAHE → CLAHE − clean → clean | 679 / 38 | +5.7 [+3.1, +8.2] | 0.03 | -0.017 [-0.042, +0.010] | 1 |
| B / WeVisOne / busuc:all / CLAHE → CLAHE − clean → clean | 811 / 811 | – | – | -0.030 [-0.039, -0.020] | 0.03 |
| B / WeVisOne / busbra:test / CLAHE → CLAHE − clean → clean | 374 / 212 | – | – | -0.065 [-0.091, -0.040] | 0.03 |
| B / WeVisOne / breast:all / CLAHE → CLAHE − clean → clean | 256 / 256 | +16.7 [-33.3, +66.7] | 1 | -0.027 [-0.055, -0.000] | 1 |
| B / WeVisOne / uclm:all / CLAHE → noicon+CLAHE − clean → clean | 679 / 38 | +0.8 [-1.4, +2.9] | 1 | -0.004 [-0.025, +0.020] | 1 |
| B / YOLO / busi:test / CLAHE → CLAHE − clean → clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | -0.060 [-0.102, -0.022] | 0.13 |
| B / YOLO / uclm:all / CLAHE → CLAHE − clean → clean | 679 / 38 | -4.4 [-7.7, -1.2] | 0.3 | +0.008 [-0.022, +0.039] | 1 |
| B / YOLO / busuc:all / CLAHE → CLAHE − clean → clean | 811 / 811 | – | – | -0.230 [-0.251, -0.210] | 0.03 |
| B / YOLO / busbra:test / CLAHE → CLAHE − clean → clean | 374 / 212 | – | – | -0.090 [-0.120, -0.063] | 0.03 |
| B / YOLO / breast:all / CLAHE → CLAHE − clean → clean | 256 / 256 | +16.7 [+0.0, +33.3] | 1 | +0.013 [-0.012, +0.038] | 1 |
| B / YOLO / uclm:all / CLAHE → noicon+CLAHE − clean → clean | 679 / 38 | -7.7 [-11.0, -4.5] | 0.03 | +0.012 [-0.019, +0.043] | 1 |
| B / nnU-Net / busi:test / CLAHE → CLAHE − clean → clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | -0.016 [-0.096, +0.061] | 1 |
| B / nnU-Net / uclm:all / CLAHE → CLAHE − clean → clean | 679 / 38 | +0.0 [-3.1, +3.1] | 1 | +0.016 [-0.021, +0.059] | 1 |
| B / nnU-Net / busuc:all / CLAHE → CLAHE − clean → clean | 811 / 811 | – | – | +0.116 [+0.087, +0.145] | 0.03 |
| B / nnU-Net / busbra:test / CLAHE → CLAHE − clean → clean | 374 / 212 | – | – | +0.155 [+0.108, +0.206] | 0.03 |
| B / nnU-Net / breast:all / CLAHE → CLAHE − clean → clean | 256 / 256 | +25.0 [+0.0, +100.0] | 1 | +0.054 [+0.006, +0.102] | 1 |
| B / nnU-Net / uclm:all / CLAHE → noicon+CLAHE − clean → clean | 679 / 38 | -1.2 [-4.2, +1.5] | 1 | +0.034 [-0.003, +0.074] | 1 |
| B / WeVisOne / busi:test / despeckle → despeckle − clean → clean | 76 / 76 | -40.0 [-66.7, -13.3] | 0.77 | -0.208 [-0.286, -0.135] | 0.03 |
| B / WeVisOne / uclm:all / despeckle → despeckle − clean → clean | 679 / 38 | -15.4 [-19.6, -11.5] | 0.03 | -0.231 [-0.282, -0.184] | 0.03 |
| B / WeVisOne / busuc:all / despeckle → despeckle − clean → clean | 811 / 811 | – | – | -0.025 [-0.035, -0.016] | 0.03 |
| B / WeVisOne / busbra:test / despeckle → despeckle − clean → clean | 374 / 212 | – | – | -0.064 [-0.092, -0.037] | 0.03 |
| B / WeVisOne / breast:all / despeckle → despeckle − clean → clean | 256 / 256 | -25.0 [-66.7, +0.0] | 1 | -0.163 [-0.201, -0.127] | 0.03 |
| B / WeVisOne / uclm:all / despeckle → noicon+despeckle − clean → clean | 679 / 38 | -16.5 [-20.6, -12.7] | 0.03 | -0.217 [-0.265, -0.169] | 0.03 |
| B / YOLO / busi:test / despeckle → despeckle − clean → clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | +0.010 [-0.026, +0.045] | 1 |
| B / YOLO / uclm:all / despeckle → despeckle − clean → clean | 679 / 38 | +4.7 [+2.1, +7.4] | 0.069 | +0.007 [-0.017, +0.033] | 1 |
| B / YOLO / busuc:all / despeckle → despeckle − clean → clean | 811 / 811 | – | – | +0.038 [+0.023, +0.053] | 0.03 |
| B / YOLO / busbra:test / despeckle → despeckle − clean → clean | 374 / 212 | – | – | +0.016 [-0.010, +0.044] | 1 |
| B / YOLO / breast:all / despeckle → despeckle − clean → clean | 256 / 256 | +16.7 [+0.0, +33.3] | 1 | +0.016 [-0.009, +0.044] | 1 |
| B / YOLO / uclm:all / despeckle → noicon+despeckle − clean → clean | 679 / 38 | -2.1 [-4.4, -0.0] | 1 | +0.007 [-0.018, +0.034] | 1 |
| B / nnU-Net / busi:test / despeckle → despeckle − clean → clean | 76 / 76 | +0.0 [+0.0, +0.0] | 1 | -0.109 [-0.190, -0.036] | 0.19 |
| B / nnU-Net / uclm:all / despeckle → despeckle − clean → clean | 679 / 38 | -3.6 [-6.0, -1.6] | 0.03 | -0.097 [-0.153, -0.037] | 0.03 |
| B / nnU-Net / busuc:all / despeckle → despeckle − clean → clean | 811 / 811 | – | – | -0.442 [-0.471, -0.413] | 0.03 |
| B / nnU-Net / busbra:test / despeckle → despeckle − clean → clean | 374 / 212 | – | – | -0.170 [-0.212, -0.129] | 0.03 |
| B / nnU-Net / breast:all / despeckle → despeckle − clean → clean | 256 / 256 | +0.0 [+0.0, +0.0] | 1 | -0.099 [-0.139, -0.062] | 0.03 |
| B / nnU-Net / uclm:all / despeckle → noicon+despeckle − clean → clean | 679 / 38 | -3.8 [-6.5, -1.7] | 0.03 | -0.097 [-0.153, -0.036] | 0.03 |