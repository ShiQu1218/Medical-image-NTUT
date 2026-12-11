Root-cause checks for the anomalies listed in the README. Cached predictions only, no inference.

## 1. presence score > 0 vs non-empty output (all cohorts incl. busi:val, 3 seeds)

| Model | score>0 & mask | score≤0 & empty | score>0 & empty | score≤0 & mask | smallest score with a mask |
|---|---:|---:|---:|---:|---:|
| full-ViT | 5578 | 1265 | 0 | 0 | +0.125 |
| LLM LoRA | 5643 | 1199 | 1 | 0 | +0.125 |
| LLM LoRA, CLAHE retrain | 5882 | 959 | 2 | 0 | +0.125 |
| LLM LoRA, despeckle retrain | 6062 | 779 | 2 | 0 | +0.125 |

Gate thresholds per seed (busi:val normals): 
- full-ViT: s42 q90 +0.000 / max +3.875; s43 q90 -0.675 / max +0.625; s44 q90 +0.075 / max +4.000
- LLM LoRA: s42 q90 +0.600 / max +1.125; s43 q90 -1.250 / max -0.750; s44 q90 +0.000 / max +0.125

## 2. Top-scoring busi:val normals (they set the max gate)

| Model | seed | top 3 normals (score) | lesions at or below max normal | val AUROC |
|---|---|---|---:|---:|
| LLM LoRA | 42 | normal (22).png (+1.12), normal (4).png (+0.88), normal (31).png (-0.50) | 3/72 | 0.989 |
| LLM LoRA | 43 | normal (84).png (-0.75), normal (31).png (-1.25), normal (22).png (-1.25) | 1/72 | 0.994 |
| LLM LoRA | 44 | normal (84).png (+0.12), normal (4).png (+0.00), normal (22).png (+0.00) | 2/72 | 0.988 |
| LLM LoRA, CLAHE retrain | 42 | normal (66).png (+2.38), normal (87).png (-1.00), normal (84).png (-1.12) | 8/72 | 0.991 |
| LLM LoRA, CLAHE retrain | 43 | normal (4).png (+0.75), normal (22).png (+0.75), normal (31).png (+0.50) | 3/72 | 0.990 |
| LLM LoRA, CLAHE retrain | 44 | normal (25).png (+0.38), normal (31).png (-0.25), normal (84).png (-0.50) | 3/72 | 0.984 |
| LLM LoRA, despeckle retrain | 42 | normal (31).png (+7.12), normal (22).png (+5.62), normal (25).png (+1.00) | 20/72 | 0.960 |
| LLM LoRA, despeckle retrain | 43 | normal (22).png (+3.25), normal (31).png (+2.25), normal (25).png (-0.38) | 14/72 | 0.975 |
| LLM LoRA, despeckle retrain | 44 | normal (31).png (+4.25), normal (25).png (+2.50), normal (4).png (+0.12) | 21/72 | 0.960 |

Mask on `normal (31).png` (busi:val):

| Model | seed | score | mask pixels (of 65,536) | bbox y0–y1, x0–x1 |
|---|---|---:|---:|---|
| LLM LoRA | 42 | -0.500 | 0 | – |
| LLM LoRA | 43 | -1.250 | 0 | – |
| LLM LoRA | 44 | -0.250 | 0 | – |
| LLM LoRA (despeckle at test only) | 42 | +1.500 | 22423 | 28–130, 1–254 |
| LLM LoRA (despeckle at test only) | 43 | +2.625 | 4678 | 48–99, 62–206 |
| LLM LoRA (despeckle at test only) | 44 | +2.375 | 23141 | 23–130, 1–254 |
| LLM LoRA, despeckle retrain | 42 | +7.125 | 921 | 133–149, 62–131 |
| LLM LoRA, despeckle retrain | 43 | +2.250 | 20016 | 28–129, 1–241 |
| LLM LoRA, despeckle retrain | 44 | +4.250 | 21778 | 28–129, 1–253 |

## 3. nnU-Net normals with max foreground probability > 0.99

| Run | set | normals > 0.99 | their predicted area, median px | lesion predicted area, median px |
|---|---|---:|---:|---:|
| busi_s0 | busi:val | 5/13 | 1492 | 4656 |
| busi_s0 | uclm:all | 212/419 | 4678 | 2984 |
| busi_clahe_s0 | busi:val | 4/13 | 2150 | 4662 |
| busi_clahe_s0 | uclm:all | 223/419 | 5956 | 4057 |
| busi_despk_s0 | busi:val | 3/13 | 1536 | 4468 |
| busi_despk_s0 | uclm:all | 145/419 | 4820 | 3063 |

## 4. UCLM normal-image false positives (ungated, 3 seeds × 419 normals)

| Model | input | FP images | mask only in icon corner | mask touches icon corner |
|---|---|---:|---:|---:|
| LLM LoRA | clean | 273 (21.7%) | 39 | 69 |
| LLM LoRA | noicon | 261 (20.8%) | 1 | 23 |
| LLM LoRA | despeckle | 679 (54.0%) | 405 | 446 |
| LLM LoRA | noicon+despeckle | 347 (27.6%) | 3 | 47 |
| full-ViT | clean | 275 (21.9%) | 0 | 4 |
| full-ViT | noicon | 261 (20.8%) | 0 | 4 |
| full-ViT | despeckle | 316 (25.1%) | 0 | 7 |
| full-ViT | noicon+despeckle | 320 (25.5%) | 0 | 6 |

![busi:val normals, despeckle-retrained seed 42](anomaly_val_normals.png)
