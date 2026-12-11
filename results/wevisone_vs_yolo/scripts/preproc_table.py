"""Input-preprocessing study (preprocess.py, queue_preprocess.ps1) -> runs/comparison/PREPROCESS.md + preprocess.json

A) Test-time only: BUSI-trained baselines (WeVisOne baseline_s42-44 gate, full-ViT vitfull_s42-44 q90 gate, YOLO busi_m_s42-44 cal, nnU-Net busi_s0 gate)
   on preprocessed inputs. Main rule: thresholds frozen on clean busi:val (the deployed model is unchanged).
   Secondary: thresholds re-calibrated on busi:val~X (same preprocessing applied to the val set).
B) Train + test: models retrained on busi:train~X (val busi:val~X), tested on ~X (and noicon-X for UCLM).
Paired patient-cluster bootstrap (analyze.paired_bootstrap, seed-averaged per image), condition minus clean,
Holm over every p-value in the bootstrap table. Cached predictions only, no inference.
"""
from __future__ import annotations

import json

import numpy as np

import analyze as A
from presence_experiment import gated
from yolo_eval import dets_to_records

COHORTS = ["busi:test", "uclm:all", "busuc:all", "busbra:test", "breast:all"]
TT = ["", "~noicon1", "~clahe1", "~despk1", "~noicon-clahe1", "~noicon-despk1"]
NAMES = {"": "clean", "~noicon1": "noicon", "~clahe1": "CLAHE", "~despk1": "despeckle",
         "~noicon-clahe1": "noicon+CLAHE", "~noicon-despk1": "noicon+despeckle"}
BASE = {"WeVisOne": ("wevis", [A.WEVIS_DIR / f"baseline_s{s}" for s in A.SEEDS]),
        "YOLO": ("yolo", [A.YOLO_DIR / f"busi_m_s{s}" for s in A.SEEDS]),
        "nnU-Net": ("wevis", [A.RUNS / "nnunet" / "busi_s0"]),
        # full-ViT candidate main method (trained + evaluated on Colab, wevis_preproc_vitfull_colab.ipynb); q90 gate
        "WeVisOne full-ViT q90": ("wevis_q90", [A.WEVIS_DIR / f"vitfull_s{s}" for s in A.SEEDS])}
TRAINED = {"clahe": {"WeVisOne": ("wevis", [A.WEVIS_DIR / f"pre_clahe_s{s}" for s in A.SEEDS]),
                     "YOLO": ("yolo", [A.YOLO_DIR / f"busi_clahe_s{s}" for s in A.SEEDS]),
                     "nnU-Net": ("wevis", [A.RUNS / "nnunet" / "busi_clahe_s0"])},
           "despk": {"WeVisOne": ("wevis", [A.WEVIS_DIR / f"pre_despk_s{s}" for s in A.SEEDS]),
                     "YOLO": ("yolo", [A.YOLO_DIR / f"busi_despk_s{s}" for s in A.SEEDS]),
                     "nnU-Net": ("wevis", [A.RUNS / "nnunet" / "busi_despk_s0"])}}


def applies(cohort, suffix):
    """noicon changes only BUS-UCLM (0 pictograms detected on BUSI / BUS-BRA / BUS_UC / BrEaST)."""
    return "noicon" not in suffix or cohort.startswith("uclm")


def records(kind, run, spec, val_spec=None):
    """Operating-point records (WeVisOne / nnU-Net: gate; YOLO: cal) with the threshold from val_spec
    (default: the run's own calibration split). None when predictions are missing."""
    if not run.exists():
        return None
    if kind.startswith("wevis"):  # WeVisOne / nnU-Net records; wevis_q90 = 90th pct of val-normal scores
        recs = A.wevis_records(run, spec)
        val = A.wevis_records(run, val_spec or A.wevis_val_spec(run))
        if recs is None or val is None:
            return None
        neg = [r["presence_score"] for r in val if r["category"] == "normal"]
        return gated(recs, float(np.quantile(neg, 0.9)) if kind == "wevis_q90" else max(neg))
    if not (run / "eval" / "report.json").exists():
        return None
    got = A.yolo_dets(run, spec)
    vgot = A.yolo_dets(run, val_spec or A.yolo_val_spec(run))
    if got is None or vgot is None:
        return None
    thr = max([r["presence_score"] for r in dets_to_records(*vgot, 1.0) if r["category"] == "normal"], default=0.0)
    return dets_to_records(*got, thr)


def arm(kind, runs, spec, val_spec=None):
    out = [records(kind, r, spec, val_spec) for r in runs]
    return out if out and all(x is not None for x in out) else None


def describe(seeds):
    ms = [A.summarize(r) for r in seeds]
    d = {m: A.mean_sd([x[m] for x in ms]) for m in ("lesion_dice", "zero_overlap", "fpr")}
    d["auroc"] = A.mean_sd([A.auroc(r) for r in seeds])
    return d


def cell(d):
    if d is None:
        return "–"
    f = lambda v, pct=False: "–" if v is None else (f"{100 * v[0]:.1f}" if pct else f"{v[0]:.3f}")  # noqa: E731
    return f"{f(d['lesion_dice'])} / {f(d['zero_overlap'], True)} / {f(d['fpr'], True)}"


def main():
    rep, boot, md = {"A": {}, "A_recal": {}, "B": {}}, {}, []
    md += [__doc__.split("\n", 1)[0], "", __doc__.split("\n", 1)[1].strip(), "",
           "Cells: lesion Dice / miss % (zero overlap) / normal-image FPR % (mean over seeds; nnU-Net 1 run). "
           "BUS_UC and BUS-BRA test have no normal images. '=' : preprocessing is a no-op on that cohort.", ""]

    # ---- A) test-time only, frozen thresholds ----
    clean = {}
    md += ["## A. Test-time preprocessing, thresholds frozen on clean busi:val", "",
           "| Model | Input | " + " | ".join(COHORTS) + " |", "|---|---|" + "---|" * len(COHORTS)]
    for model, (kind, runs) in BASE.items():
        for suf in TT:
            cells = []
            for c in COHORTS:
                if not applies(c, suf):
                    cells.append("=")
                    continue
                seeds = arm(kind, runs, c + suf, "busi:val")
                if seeds is None:
                    cells.append("–")
                    continue
                d = describe(seeds)
                rep["A"].setdefault(model, {}).setdefault(NAMES[suf], {})[c] = d
                cells.append(cell(d))
                if suf == "":
                    clean[(model, c)] = seeds
                elif (model, c) in clean:
                    boot[f"A | {model} | {c} | {NAMES[suf]} − clean"] = A.paired_bootstrap(seeds, clean[(model, c)])
            md.append(f"| {model} | {NAMES[suf]} | " + " | ".join(cells) + " |")
        if model == "YOLO":  # reference: the existing post-hoc fix (drop detections confined to the icon corner)
            seeds = [A.op_records("yolo", r, "uclm:all", "cal_noicon") for r in runs]
            if all(s is not None for s in seeds):
                d = describe(seeds)
                rep["A"]["YOLO"]["clean, icon dets dropped (post-hoc)"] = {"uclm:all": d}
                md.append("| YOLO | clean, icon dets dropped post hoc | " + " | ".join(
                    cell(d) if c == "uclm:all" else "" for c in COHORTS) + " |")
    md.append("")

    # AUROC (threshold-free) for cohorts with normals
    md += ["### A. AUROC (image-level presence score, threshold-free)", "",
           "| Model | Input | busi:test | uclm:all | breast:all |", "|---|---|---|---|---|"]
    for model in BASE:
        for suf in TT:
            row = rep["A"].get(model, {}).get(NAMES[suf], {})
            vals = [("=" if not applies(c, suf) else
                     (f"{row[c]['auroc'][0]:.3f}" if c in row and row[c]["auroc"] else "–"))
                    for c in ("busi:test", "uclm:all", "breast:all")]
            md.append(f"| {model} | {NAMES[suf]} | " + " | ".join(vals) + " |")
    md.append("")

    # ---- A') thresholds re-calibrated on preprocessed val ----
    md += ["## A'. Test-time preprocessing, thresholds re-calibrated on busi:val~X", "",
           "| Model | Input | " + " | ".join(COHORTS) + " |", "|---|---|" + "---|" * len(COHORTS)]
    for model, (kind, runs) in BASE.items():
        for suf in ("~clahe1", "~despk1", "~noicon-clahe1", "~noicon-despk1"):
            vspec = "busi:val" + suf.replace("noicon-", "")
            cells = []
            for c in COHORTS:
                if not applies(c, suf):
                    cells.append("=")
                    continue
                seeds = arm(kind, runs, c + suf, vspec)
                d = describe(seeds) if seeds else None
                if d:
                    rep["A_recal"].setdefault(model, {}).setdefault(NAMES[suf], {})[c] = d
                cells.append(cell(d))
            md.append(f"| {model} | {NAMES[suf]} | " + " | ".join(cells) + " |")
    md.append("")

    # ---- B) train + test ----
    md += ["## B. Trained and tested with the same preprocessing (thresholds on busi:val~X)", "",
           "| Model | Training input → test input | " + " | ".join(COHORTS) + " |", "|---|---|" + "---|" * len(COHORTS)]
    for tag, models in TRAINED.items():
        x = f"~{tag}1"
        for model, (kind, runs) in models.items():
            for suf, label in ((x, f"{NAMES[x]} → {NAMES[x]}"), (f"~noicon-{tag}1", f"{NAMES[x]} → noicon+{NAMES[x]}")):
                cells = []
                for c in COHORTS:
                    if not applies(c, suf):
                        cells.append("=")
                        continue
                    seeds = arm(kind, runs, c + suf)
                    if seeds is None:
                        cells.append("–")
                        continue
                    d = describe(seeds)
                    rep["B"].setdefault(model, {}).setdefault(label, {})[c] = d
                    cells.append(cell(d))
                    if (model, c) in clean and len(seeds) == len(clean[(model, c)]):
                        boot[f"B | {model} | {c} | {label} − clean → clean"] = A.paired_bootstrap(seeds, clean[(model, c)])
                md.append(f"| {model} | {label} | " + " | ".join(cells) + " |")
    md.append("")

    # ---- paired bootstrap ----
    ps = {(k, m): v[f"{m}_p"] for k, v in boot.items() for m in ("fpr", "lesion_dice") if v[f"{m}_p"] == v[f"{m}_p"]}
    adj = A.holm(ps)
    md += ["## Paired bootstrap vs clean (condition − clean; patient-cluster resamples; Holm over this table)", "",
           "| Comparison | images / patients | Δ FPR pp [95% CI] | Holm p | Δ lesion Dice [95% CI] | Holm p |",
           "|---|---|---:|---:|---:|---:|"]
    for k, v in boot.items():
        v["fpr_p_holm"] = adj.get((k, "fpr"), float("nan"))
        v["lesion_dice_p_holm"] = adj.get((k, "lesion_dice"), float("nan"))
        f = (f"{100 * v['fpr_diff']:+.1f} [{100 * v['fpr_diff_ci'][0]:+.1f}, {100 * v['fpr_diff_ci'][1]:+.1f}] | "
             f"{v['fpr_p_holm']:.2g}") if v["fpr_diff"] == v["fpr_diff"] else "– | –"
        md.append(f"| {k.replace('|', '/')} | {v['n_images']} / {v['n_patients']} | {f} | {v['lesion_dice_diff']:+.3f} "
                  f"[{v['lesion_dice_diff_ci'][0]:+.3f}, {v['lesion_dice_diff_ci'][1]:+.3f}] | {v['lesion_dice_p_holm']:.2g} |")
    rep["bootstrap"] = boot
    (A.OUT / "preprocess.json").write_text(json.dumps(rep, indent=2, default=float))
    (A.OUT / "PREPROCESS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
