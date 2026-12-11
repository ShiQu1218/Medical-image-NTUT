"""Companion to preproc_table.py: separate model effects from gate effects. Cached predictions only.

-> runs/comparison/PREPROCESS_RAW.md
1) Preprocessing arms without the presence gate (WeVisOne / nnU-Net: model output; YOLO: conf >= 0.25).
2) How many non-empty predictions the q90 / max gates actually remove.
"""
from __future__ import annotations

import json

import numpy as np

import analyze as A
import preproc_table as P
from presence_experiment import keep
from yolo_eval import dets_to_records


def raw(kind, runs, spec):
    if kind == "yolo":
        return [dets_to_records(*A.yolo_dets(r, spec), 0.25, strict=False) for r in runs]
    return [A.wevis_records(r, spec) for r in runs]


def main():
    head = "| Model | Training → test input | " + " | ".join(P.COHORTS) + " |"
    md = ["# Preprocessing study without the presence gate", "",
          "WeVisOne / nnU-Net: model output as is. YOLO: conf >= 0.25. False-positive rates differ a lot between models, "
          "so use this to see whether a model changed, not to rank operating points.", "",
          "Cells: lesion Dice / miss % / normal-image FPR %.", "", head, "|---|---|" + "---|" * len(P.COHORTS)]
    arms = [(m, f"clean → {P.NAMES[x]}", k, runs, x) for m, (k, runs) in P.BASE.items()
            for x in ("", "~clahe1", "~despk1")]
    arms += [(m, f"{P.NAMES[f'~{t}1']} → {P.NAMES[f'~{t}1']}", k, runs, f"~{t}1")
             for t, models in P.TRAINED.items() for m, (k, runs) in models.items()]
    for model, label, kind, runs, x in arms:
        name = model.replace(" q90", "")
        md.append(f"| {name} | {label} | " + " | ".join(
            P.cell(P.describe(raw(kind, runs, c + x))) for c in P.COHORTS) + " |")

    frozen = json.loads((A.OUT / "holdout_frozen_thresholds.json").read_text())
    sets = ["busi:test", "uclm:all", "busuc:all", "busbra:test", "breast:all", "qamebi:all"]
    md += ["", "## Non-empty predictions removed by the gate (BUSI-trained, summed over 3 seeds)", "",
           "| Model | rule | " + " | ".join(sets) + " |", "|---|---|" + "---:|" * len(sets)]
    for model, fam in (("full-ViT", "vitfull"), ("LLM LoRA", "baseline")):
        for rule in ("q90", "max"):
            cells = []
            for spec in sets:
                removed = total = 0
                for s in A.SEEDS:
                    run = A.WEVIS_DIR / f"{fam}_s{s}"
                    neg = [r["presence_score"] for r in A.wevis_records(run, "busi:val") if r["category"] == "normal"]
                    thr = float(np.quantile(neg, 0.9)) if rule == "q90" else max(neg)
                    assert abs(thr - frozen[f"{fam}_s{s}"][rule]) < 1e-6  # same thresholds as the registered file
                    found = [r for r in A.wevis_records(run, spec) if r["pred_pixels"] > 0]
                    total += len(found)
                    removed += sum(not keep(r["presence_score"], thr) for r in found)
                cells.append(f"{removed} / {total}")
            md.append(f"| {model} | {rule} | " + " | ".join(cells) + " |")
    (A.OUT / "PREPROCESS_RAW.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
