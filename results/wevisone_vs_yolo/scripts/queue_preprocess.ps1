# Input-preprocessing study (preprocess.py). Serial GPU queue, every step skip-if-done, rerunnable.
#  A) test-time only: BUSI-trained baseline models (WeVisOne baseline_s42-44, YOLO busi_m_s42-44, nnU-Net 501 fold 0)
#     evaluated on preprocessed inputs; thresholds stay calibrated on clean busi:val (busi:val~X also evaluated).
#  B) train + test: same configs retrained with busi:train~X / busi:val~X (X = clahe1, despk1) and tested on ~X.
#     noicon is a no-op on BUSI (0/529 images have the pictogram), so noicon-X at test time needs no extra training.
param([switch]$SkipWevis)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = "C:/Users/luis/miniconda3/envs/wevisone/python.exe"
$env:PYTHONIOENCODING = "utf-8"
function Log($m) { "$(Get-Date -Format s) $m" | Tee-Object -Append ../runs/queue_preprocess.status }

function Marker($run, $sets, $modes) {
    $h = [BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes("$modes|$sets"))).Replace("-", "").Substring(0, 12)
    return "$run/eval/DONE_$h"
}
function Eval-Wevis($run, $sets) {
    $m = Marker $run $sets "generate"
    if (Test-Path $m) { return }
    Log "wevis eval $run"
    & $py wevis_eval.py --lora "$run/best_lora" --decoder "$run/best_decoder.pt" --out "$run/eval" --sets $sets --modes generate
    if ($LASTEXITCODE) { throw "wevis eval $run" }
    "generate | $sets" | Out-File $m
}
function Run-Wevis($name, $sets, [string[]]$trainArgs) {
    $run = "../runs/wevis/$name"
    if (-not (Test-Path "$run/best_decoder.pt") -or -not (Test-Path "$run/TRAIN_DONE")) {
        Log "wevis train $name"
        & $py train.py --out $run @trainArgs
        if ($LASTEXITCODE) { throw "wevis train $name" }
        "" | Out-File "$run/TRAIN_DONE"
    }
    Eval-Wevis $run $sets
}
function Run-Yolo($name, $train, $val, $sets, $seed) {
    $data = "../data_yolo/$name"; $run = "../runs/yolo/${name}_s$seed"
    if (Test-Path "$run/eval/report.json") { return }
    Log "yolo $name s$seed"
    & $py yolo_data.py --out $data --train $train --val $val | Out-Null
    if ($LASTEXITCODE) { throw "export $name" }
    if (-not (Test-Path "$run/weights/best.pt")) {
        & $py yolo_train.py --data "$data/data.yaml" --out $run --seed $seed
        if ($LASTEXITCODE) { throw "train $name $seed" }
    }
    & $py yolo_eval.py --weights "$run/weights/best.pt" --out "$run/eval" --sets $sets
    if ($LASTEXITCODE) { throw "eval $name $seed" }
}

$env:nnUNet_raw = (Resolve-Path ../nnunet/raw).Path; $env:nnUNet_preprocessed = (Resolve-Path ../nnunet/preprocessed).Path
$env:nnUNet_results = (Join-Path (Resolve-Path ..).Path "nnunet/results")
$nnbin = "C:/Users/luis/miniconda3/envs/wevisone/Scripts"
function Run-NnUnet($did, $dname, $val, [string[]]$tests, $run) {
    $model = "$env:nnUNet_results/Dataset${did}_$dname/nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0/checkpoint_final.pth"
    if (-not (Test-Path $model)) {
        Log "nnunet train $did"
        & "$nnbin/nnUNetv2_train.exe" $did 2d 0 -tr nnUNetTrainer_250epochs --npz
        if ($LASTEXITCODE) { throw "nnunet train $did" }
    }
    foreach ($t in $tests) {
        $key = $t -replace ':', '_' -replace '\+', '-'
        $jsonl = "../runs/nnunet/$run/$($t -replace ':', '_')_generate.jsonl"
        if (Test-Path $jsonl) { continue }
        Log "nnunet predict $did $t"
        $pred = "../nnunet/pred/$run/$key"
        & "$nnbin/nnUNetv2_predict.exe" -i "../nnunet/raw/Dataset${did}_$dname/imagesTs_$key" -o $pred -d $did -c 2d -f 0 -tr nnUNetTrainer_250epochs --save_probabilities
        if ($LASTEXITCODE) { throw "nnunet predict $t" }
        & $py nnunet_eval.py --pred $pred --images "../nnunet/raw/Dataset${did}_$dname/imagesTs_$key" --out "../runs/nnunet/$run" --val_spec $val --delete_probs
        if ($LASTEXITCODE) { throw "nnunet eval $t" }
    }
}

Log "PREPROCESS QUEUE START"
# ---------------- A) test-time preprocessing on the clean-trained baselines ----------------
$TT = @("uclm:all~noicon1", "uclm:all~noicon-clahe1", "uclm:all~noicon-despk1")
foreach ($x in "clahe1", "despk1") { $TT += @("busi:val~$x", "busi:test~$x", "uclm:all~$x", "busuc:all~$x", "busbra:test~$x", "breast:all~$x") }
$TTs = $TT -join ","
foreach ($s in 42, 43, 44) {
    $run = "../runs/yolo/busi_m_s$s"
    if (-not (Test-Path "$run/eval_pre/report.json")) {
        Log "yolo test-time preprocessing s$s"
        & $py yolo_eval.py --weights "$run/weights/best.pt" --out "$run/eval_pre" --sets "busi:val,$TTs"
        if ($LASTEXITCODE) { throw "yolo eval_pre $s" }
    }
}
& $py nnunet_prep.py --ids 501 --extra_tests $TTs
if ($LASTEXITCODE) { throw "nnunet 501 prep" }
Run-NnUnet 501 "BUSIclean" "busi:val" $TT "busi_s0"
foreach ($s in 42, 43, 44) { Eval-Wevis "../runs/wevis/baseline_s$s" $TTs }
Log "PART A DONE"

# ---------------- B) train + test with the same preprocessing ----------------
$ids = @{ "clahe1" = 503; "despk1" = 504 }
$names = @{ "clahe1" = "BUSIclahe"; "despk1" = "BUSIdespk" }
foreach ($x in "clahe1", "despk1") {
    $tag = $x.TrimEnd("1")
    $sets = "busi:val~$x,busi:test~$x,uclm:all~$x,uclm:all~noicon-$x,busuc:all~$x,busbra:test~$x,breast:all~$x"
    if (-not $SkipWevis) {
        foreach ($s in 42, 43, 44) {
            Run-Wevis "pre_${tag}_s$s" $sets @("--seed", "$s", "--train_spec", "busi:train~$x", "--val_spec", "busi:val~$x")
        }
    }
    foreach ($s in 42, 43, 44) { Run-Yolo "busi_$tag" "busi:train~$x" "busi:val~$x" $sets $s }
    $did = $ids[$x]; $dname = $names[$x]
    $splits = "../nnunet/preprocessed/Dataset${did}_$dname/splits_final.json"
    if (-not (Test-Path "../nnunet/preprocessed/Dataset${did}_$dname/nnUNetPlans_2d")) {
        Log "nnunet prep+plan $did"
        & $py nnunet_prep.py --ids $did
        if ($LASTEXITCODE) { throw "nnunet prep $did" }
        & "$nnbin/nnUNetv2_plan_and_preprocess.exe" -d $did -c 2d -np 4 --verify_dataset_integrity
        if ($LASTEXITCODE) { throw "nnunet plan $did" }
    }
    if (-not (Test-Path $splits)) { & $py nnunet_prep.py --ids $did; if ($LASTEXITCODE) { throw "nnunet splits $did" } }
    Run-NnUnet $did $dname "busi:val~$x" ($sets -split ",") "busi_${tag}_s0"
    Log "PART B $x DONE"
}

if ($SkipWevis) {
    Log "LOCAL YOLO+NNUNET DONE"
} else {
    & $py preproc_table.py
    if ($LASTEXITCODE) { throw "preproc_table" }
    Log "ALL DONE"
    "DONE" | Out-File ../runs/queue_preprocess.done
}
