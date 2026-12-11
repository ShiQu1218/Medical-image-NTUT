"""Root-cause checks for the anomalies listed in the README. Cached predictions only, no inference.

-> runs/comparison/ANOMALIES.md + anomaly_val_normals.png
1) WeVisOne: is "output non-empty" the same event as presence_score > 0? (then any gate threshold < 0.125 is a no-op)
2) Despeckle retrain: which BUSI val normals set the max gate, and what the model segments there.
3) nnU-Net: are the max-prob ~1 scores on normals tiny specks or confident large blobs?
4) WeVisOne on despeckled UCLM: are the extra false positives on the body-mark pictogram?
"""
from __future__ import annotations

import json
from collections import Counter

import cv2
import numpy as np

import analyze as A
import preproc_table as P
import sources

W = A.WEVIS_DIR
FAMS = {"vitfull": "", "baseline": "", "pre_clahe": "~clahe1", "pre_despk": "~despk1"}
NAME = {"vitfull": "full-ViT", "baseline": "LLM LoRA", "pre_clahe": "LLM LoRA, CLAHE retrain",
        "pre_despk": "LLM LoRA, despeckle retrain"}


def raw_masks(run, spec):
    f = sorted(run.glob(f"**/{A.key(spec)}_generate.jsonl"))[0]
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[r["id"]] = (r, np.unpackbits(np.frombuffer(bytes.fromhex(r["pred_bits"]), np.uint8))[:65536]
                        .reshape(256, 256).astype(bool))
    return out


def main():
    md = [__doc__.split("\n")[0], ""]

    md += ["## 1. presence score > 0 vs non-empty output (all cohorts incl. busi:val, 3 seeds)", "",
           "| Model | score>0 & mask | score≤0 & empty | score>0 & empty | score≤0 & mask | smallest score with a mask |",
           "|---|---:|---:|---:|---:|---:|"]
    for fam, x in FAMS.items():
        cm, lo = Counter(), []
        for s in A.SEEDS:
            for c in ["busi:val"] + P.COHORTS:
                for r in A.wevis_records(W / f"{fam}_s{s}", c + x):
                    cm[(r["presence_score"] > 0, r["pred_pixels"] > 0)] += 1
                    if r["pred_pixels"] > 0:
                        lo.append(r["presence_score"])
        md.append(f"| {NAME[fam]} | {cm[(True, True)]} | {cm[(False, False)]} | {cm[(True, False)]} | "
                  f"{cm[(False, True)]} | {min(lo):+.3f} |")
    md += ["", "Gate thresholds per seed (busi:val normals): "]
    for fam in ("vitfull", "baseline"):
        th = []
        for s in A.SEEDS:
            neg = [r["presence_score"] for r in A.wevis_records(W / f"{fam}_s{s}", "busi:val") if r["category"] == "normal"]
            th.append(f"s{s} q90 {np.quantile(neg, 0.9):+.3f} / max {max(neg):+.3f}")
        md.append(f"- {NAME[fam]}: " + "; ".join(th))

    md += ["", "## 2. Top-scoring busi:val normals (they set the max gate)", "",
           "| Model | seed | top 3 normals (score) | lesions at or below max normal | val AUROC |", "|---|---|---|---:|---:|"]
    for fam in ("baseline", "pre_clahe", "pre_despk"):
        for s in A.SEEDS:
            v = A.wevis_records(W / f"{fam}_s{s}", "busi:val" + FAMS[fam])
            n = sorted(((r["presence_score"], r["id"].split("/")[-1]) for r in v if r["category"] == "normal"), reverse=True)
            les = [r["presence_score"] for r in v if r["category"] != "normal"]
            md.append(f"| {NAME[fam]} | {s} | " + ", ".join(f"{i} ({sc:+.2f})" for sc, i in n[:3]) +
                      f" | {sum(x <= n[0][0] for x in les)}/{len(les)} | {A.auroc(v):.3f} |")
    md += ["", "Mask on `normal (31).png` (busi:val):", "", "| Model | seed | score | mask pixels (of 65,536) | bbox y0–y1, x0–x1 |",
           "|---|---|---:|---:|---|"]
    for fam, x in (("baseline", ""), ("baseline", "~despk1"), ("pre_despk", "~despk1")):
        for s in A.SEEDS:
            r, m = next(v for k, v in raw_masks(W / f"{fam}_s{s}", "busi:val" + x).items() if k.endswith("normal (31).png"))
            ys, xs = np.nonzero(m)
            box = f"{ys.min()}–{ys.max()}, {xs.min()}–{xs.max()}" if len(ys) else "–"
            md.append(f"| {NAME[fam]}{' (despeckle at test only)' if fam == 'baseline' and x else ''} | {s} | "
                      f"{r['presence_score']:+.3f} | {int(m.sum())} | {box} |")

    md += ["", "## 3. nnU-Net normals with max foreground probability > 0.99", "",
           "| Run | set | normals > 0.99 | their predicted area, median px | lesion predicted area, median px |",
           "|---|---|---:|---:|---:|"]
    for run, x in (("busi_s0", ""), ("busi_clahe_s0", "~clahe1"), ("busi_despk_s0", "~despk1")):
        for c in ("busi:val", "uclm:all"):
            R = A.wevis_records(A.RUNS / "nnunet" / run, c + x)
            nh = [r["pred_pixels"] for r in R if r["category"] == "normal" and r["presence_score"] > 0.99]
            la = [r["pred_pixels"] for r in R if r["category"] != "normal" and r["pred_pixels"] > 0]
            md.append(f"| {run} | {c} | {len(nh)}/{sum(r['category'] == 'normal' for r in R)} | "
                      f"{np.median(nh) if nh else 0:.0f} | {np.median(la):.0f} |")

    md += ["", "## 4. UCLM normal-image false positives (ungated, 3 seeds × 419 normals)", "",
           "| Model | input | FP images | mask only in icon corner | mask touches icon corner |", "|---|---|---:|---:|---:|"]
    for fam in ("baseline", "vitfull"):
        for x in ("", "~noicon1", "~despk1", "~noicon-despk1"):
            fp = only = touch = n = 0
            for s in A.SEEDS:
                for r, m in raw_masks(W / f"{fam}_s{s}", "uclm:all" + x).values():
                    if r["category"] != "normal":
                        continue
                    n += 1
                    if r["pred_pixels"]:
                        fp += 1
                        corner = m[int(0.8 * 256):, int(0.85 * 256):].any()
                        touch += corner
                        only += corner and not m[:int(0.8 * 256)].any() and not m[:, :int(0.85 * 256)].any()
            md.append(f"| {NAME[fam]} | {P.NAMES[x]} | {fp} ({100 * fp / n:.1f}%) | {only} | {touch} |")

    # figure: the three top-scoring val normals, clean vs despeckled + despeckle-retrained seed-42 mask
    want = ["normal (22).png", "normal (31).png", "normal (25).png"]
    pred = {k.split("/")[-1]: v for k, v in raw_masks(W / "pre_despk_s42", "busi:val~despk1").items()}
    rows = []
    for x in ("", "~despk1"):
        its = {it["id"].split("/")[-1]: it for it in sources.items("busi:val" + x) if it["id"].split("/")[-1] in want}
        tiles = []
        for w in want:
            im = cv2.cvtColor(cv2.resize(np.asarray(its[w]["image"].convert("L")), (256, 256)), cv2.COLOR_GRAY2BGR)
            if x:
                r, m = pred[w]
                cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(im, cs, -1, (0, 0, 255), 2)
                cv2.putText(im, f"{r['presence_score']:+.2f}", (5, 20), 0, 0.6, (0, 255, 255), 2)
            cv2.putText(im, w[:-4] + (" despeckle" if x else " original"), (5, 250), 0, 0.45, (0, 255, 0), 1)
            tiles.append(im)
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(A.OUT / "anomaly_val_normals.png"), np.vstack(rows))
    md += ["", "![busi:val normals, despeckle-retrained seed 42](anomaly_val_normals.png)", ""]
    (A.OUT / "ANOMALIES.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
