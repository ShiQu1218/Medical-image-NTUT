# WeVisOne-VL-4B 與 YOLO、nnU-Net、MedSAM 的乳房超音波病灶分割比較

> 狀態：2026-11-16 統計與定位指標修訂；少量資料完整 run 9/9。完成狀態見 [low_data_status.json](low_data_status.json)。 2026-11-19 補充公平性與訓練設定實驗（第 17b 節）。2026-11-20 新增 ViT LoRA／ViT 全量 fine-tune、門檻規則敏感度與 WeVisOne 框 + MedSAM（第 17c 節）；摘要 PDF 見 [WeVisOne_實驗報告.pdf](WeVisOne_實驗報告.pdf)。

## 結論

**2026-11-20 更新（第 17c 節）**：LLM LoRA + ViT 全量 fine-tune、門檻改用 13 張 val 正常影像分數的第 90 百分位（q90）後，與原主方法（LLM LoRA、max 門檻）相比，UCLM test 病灶 Dice 0.777 vs 0.708（配對 bootstrap +0.069 [+0.029, +0.104]，Holm p = 0.02），UCLM all +0.081、BUS-BRA test +0.080、BUS_UC +0.010（皆 Holm p < 0.05），正常影像 FPR 沒有顯著差異；BUSI test 打平。q90 是在看到 max 規則讓 ViT 全量 fine-tune 3 個 seed 中 2 個漏判約 30% 之後才採用，屬事後選擇，所以四種門檻規則全部列出（[GATE_RULES.md](GATE_RULES.md)）。2026-12-11 事後檢查：全量 ViT 的 q90 低於模型輸出病灶所需的最低分數，沒有濾掉任何預測，實際等同不套門檻（[ANOMALIES.md](ANOMALIES.md)）。以下原有結論均指原主方法。

主要外部評估使用 UCLM patient-held-out test（331 張／18 位病人）；UCLM all 含這些影像，兩者不可當作獨立重複驗證。

**正常影像 FPR 的樣本量限制**：BUSI test 只有 10 張正常影像（1 張 = 10 個百分點；例如 4/10 的 95% Wilson 區間約 17%–69%），BUSI val 也只有 13 張，因此 BUSI test 的 FPR 差異不可解讀為模型差異，val 校準門檻本身亦不穩定（max over 13 normals）。FPR 結論應以 UCLM（test 188／all 419 張正常影像）與 BUSI 5-fold OOF（72 張）為主。

- **固定門檻 bootstrap，uclm:test**：WeVisOne gate − YOLO val-cal，病灶 Dice 差 +0.202（95% CI +0.116 至 +0.313）；正常影像 FPR 差 +5.7 個百分點（95% CI -0.3 至 +12.5），區間跨過 0，無法判定正常影像 FPR 有差異。這是各自驗證集校準後的固定操作點比較，並非相同 FPR 的比較。
- **固定門檻 bootstrap，uclm:all**：WeVisOne gate − YOLO val-cal，病灶 Dice 差 +0.227（95% CI +0.169 至 +0.295）；正常影像 FPR 差 +6.1 個百分點（95% CI +1.3 至 +11.1），WeVisOne 的正常影像 FPR 較高。這是各自驗證集校準後的固定操作點比較，並非相同 FPR 的比較。
- **多來源訓練（BUSI+BRA+UCLM train 病人），uclm:test，各來源自身 val 校準**：WeVisOne − YOLO 病灶 Dice 差 -0.093（95% CI -0.145 至 -0.033，YOLO 較高）；FPR 差 -2.0 個百分點（95% CI -5.5 至 +1.3；Dice Holm p = 0.0532，校正後略高於 0.05）。目標站點資料納入訓練後，WeVisOne 在 BUSI-only 設定下的外部優勢反轉為 YOLO 較佳；原本的合併 val 門檻（max over 73 normals）被單一 BUSI 正常影像決定，使 UCLM 病灶 miss 達 65%，屬校準失敗而非模型失敗（見第 5 節）。
- **YOLO 調參對等性，uclm:test，YOLO26m 加上與 WeVisOne 相同的超音波強增強**：WeVisOne − YOLO 病灶 Dice 差 +0.106（95% CI +0.025 至 +0.201，Holm p = 0.18）；FPR 差 +4.3 個百分點（95% CI -0.8 至 +10.2）。此 YOLO 變體下 Dice 的點估計與未校正 95% CI 仍偏向 WeVisOne，但 Holm 校正後不顯著。
- **YOLO 調參對等性，uclm:test，最大尺寸 YOLO26x-seg**：WeVisOne − YOLO 病灶 Dice 差 +0.186（95% CI +0.098 至 +0.300，Holm p = 0.0078）；FPR 差 +1.1 個百分點（95% CI -4.2 至 +7.3）。BUSI-only 的外部優勢在此 YOLO 變體下仍成立。
- **計算成本**：WeVisOne 4.8B 參數、每張 729 ms、峰值 VRAM 11.1 GB；YOLO26m 27M 參數、每張 10 ms、0.25 GB（RTX 4090, batch 1）。WeVisOne 慢約 76 倍，準確度優勢須與此成本一併評估（見 5e）。

bootstrap 先對每張影像跨訓練 seed 取平均，再以病人為單位做 5,000 次成對重抽樣；每次都保留原模型與門檻。CI 僅反映這些固定模型／門檻下的病人抽樣不確定性，未涵蓋重訓與重新校準。95% CI 未作多重比較調整；第 6 節另列 Holm-Bonferroni 校正後的 p 值（對全表所有比較）。

- **測試集操作曲線，uclm:test，FPR ≤ 10%**：病灶 Dice 為 WeVisOne 0.698 ± 0.022、YOLO 0.504 ± 0.026（跨 seed mean ± SD）。各模型實際 FPR 為 9.6 ± 0.0%／9.4 ± 0.3%；這是相同 FPR 上限下的比較，實際 FPR 不必相等。
- **測試集操作曲線，uclm:all，FPR ≤ 10%**：病灶 Dice 為 WeVisOne 0.582 ± 0.006、YOLO 0.363 ± 0.004（跨 seed mean ± SD）。各模型實際 FPR 為 9.6 ± 0.3%／9.8 ± 0.0%；這是相同 FPR 上限下的比較，實際 FPR 不必相等。

操作曲線在測試集用正常標籤限制 FPR，再用測試病灶 Dice 選出最佳門檻；因此屬探索性、可能樂觀的包絡線。可說 WeVisOne 在這些測試集的相同 FPR 上限下呈現較高 Dice；不可引用固定門檻的 bootstrap CI 宣稱 matched-FPR 優勢達統計顯著，也不可將這些測試集門檻當作已驗證的部署規則。

定位補充見 [嚴格 F1](STRICT_F1.md)（union-mask IoU ≥ 0.25／0.50）及 [共同命中分析](COMMON_HITS.md)。共同命中的 Dice 受模型依賴的樣本選擇影響，需連同兩模型各自命中／漏失數與全病灶 Dice 解讀；這是影像級評估，並非病灶實例一對一匹配。

少量資料 WeVisOne：已通過完整性檢查 9/9 個 fraction × seed 組合；只有訓練與三個 split 評估皆完整的 run 會納入報告。目標為每個 10%／25%／50% 子集各有 seed 42、43、44；未完成前不可宣稱三 seed 結果已齊全。

**嚴格定位補充**：UCLM held-out test、固定 gate/cal、union-mask IoU ≥ 0.50 的合併 F1 為 WeVisOne 0.703、YOLO 0.626；相同 seed 共同命中影像上的配對 Dice 差為 0.012 ± 0.006（mean ± SD）。此條件式差距與全病灶 Dice 差不能直接相減來估計定位的因果貢獻。

其他結果：BUSI 內部差距較小；框提示與混合實驗見第 6–7 節；強增強的取捨見第 10 節；多來源加入 UCLM 訓練病人後，YOLO 與 WeVisOne 的差距縮小，且 WeVisOne 閘門可能刪掉大量病灶（第 16 節）。預訓練曝光仍無法排除（第 19 節）。

## 1. 資料與切分

| 資料集 | 用途 | 影像數 | 正常 / 病灶 | 切分方式 |
|---|---|---:|---|---|
| BUSI（清理版） | 訓練 / 驗證 / 測試 | 368 / 85 / 76 | 測試 10 / 66 | 沿用本 repo 的清理與切分：依勘誤表與像素重複群組分組，同組不跨分區 |
| BUS-UCLM v3 | 外部測試 | 679（38 位病人） | 419 / 260 | `uclm:all` 為全部；`uclm:test` 為固定的 18 位病人（331 張：188 / 143），保留給多來源實驗 |
| BUS-BRA（Zenodo 8231412） | 外部測試；多來源訓練 | 測試 374 | 0 / 374 | 依病例 70/10/20 切分，只評估測試的 20% |
| BUS_UC（Mendeley 3ksd7w7jkx） | 外部測試 | 811 | 0 / 811 | 全部；任何實驗都沒有用來訓練 |
| BrEaST（TCIA） | 外部測試 | 256 | 4 / 252 | 全部；GT 只取 `*_tumor.png` |

- 近似重複篩查：以 32×32 縮圖的餘弦相似度比對 BUS_UC、BUS-BRA、BrEaST 與 BUSI、UCLM、BUS-BRA，沒有相似度 > 0.95 的配對。
- BUS_UC 有 2 張影像與遮罩尺寸不一致：`benign/0319` 為 256×256 vs 256×257，`malignant/0049` 為 250×256 vs 200×205。所有模型都把預測與 GT 各自縮放到 256×256 再評分，影響 2/811 張，對各模型相同。

## 2. 指標定義

所有指標都在 256×256 計算：機率圖以雙線性縮放後取 > 0.5。

| 指標 | 定義 |
|---|---|
| 正常影像誤報率（FPR） | 正常影像中，預測出任何前景像素的比例；一律附 k/N |
| 病灶 Dice | 只對病灶影像逐張計算後取平均（per-image mean），空預測記為 0。像素層級的 F1 就等於 Dice |
| 零重疊率（zero-overlap） | 病灶影像中，預測與 GT 完全沒有交集的比例（含空預測）；一律附 k/N |
| AUROC | 用影像層級分數區分正常與病灶影像。WeVisOne：第一個病灶 token 與 `None` 的 logit 差；YOLO：最高偵測信心；nnU-Net：最大前景機率 |
| 影像層級 F1 | 見下方說明 |

影像層級 F1 的計數方式：

- TP：病灶影像，且預測與 GT 有重疊。
- FN：病灶影像，但預測與 GT 零重疊（沒有預測或框錯位置）。
- FP：正常影像有任何預測，或病灶影像的預測完全不在 GT 上。
- F1 = 2PR / (P + R)，3 個 seed 的計數加總後計算。

舊版報告中的「0% miss」指的是「病灶影像都有輸出遮罩」，不代表都有打中；同一模型的零重疊率是 1/66。本報告把空預測與零重疊分開報告。附錄英文表格中的 `miss %` 欄就是零重疊率。

## 3. 模型與閾值

| 模型 | 訓練設定 | 影像層級閾值（只用 BUSI 驗證集） |
|---|---|---|
| WeVisOne-VL-4B | 語言模型的注意力與 MLP 層加 LoRA（r=16、alpha 32、dropout 0.05），pixel decoder 全部參數微調，ViT 凍結；lr 1e-4，230 steps，seeds 42/43/44 | raw：直接使用模型輸出；gate：presence score 必須嚴格大於驗證集正常影像的最大分數 |
| YOLO26m-seg（ultralytics 8.4.212） | 150 epochs，patience 40，imgsz 640，batch 16，deterministic，seeds 42/43/44 | 0.25：Ultralytics 預設；cal：嚴格大於驗證集正常影像的最大信心 |
| nnU-Net v2 2d | `nnUNetTrainer_250epochs`，fold 0 即我們的 train/val（`splits_final.json`），1 次訓練 | raw；gate：最大前景機率嚴格大於驗證集正常影像的最大值 |
| MedSAM（`wanglab/medsam-vit-base`） | 零樣本，不微調 | 只當作框提示 decoder 使用 |

所有 WeVisOne 微調實驗（基線、強增強、少量資料、交叉驗證、多來源）都使用同一套 LoRA + 完整 decoder 微調。

MedSAM 的前處理在驗證集上比較後決定，決定只看驗證集：官方 [0,1] 輸入的 GT 框 Dice 為 0.705，ImageNet 正規化為 0.906，因此採用後者。

## 4. 主要結果：只用 BUSI 訓練

WeVisOne 與 YOLO 為 3 seeds 的平均 ± SD，k/N 為 3 seeds 加總；nnU-Net 只有 1 次訓練。

| 模型 | BUSI 測試 FPR | BUSI 病灶 Dice | UCLM 全部 FPR | UCLM 病灶 Dice | UCLM 零重疊 | UCLM AUROC |
|---|---:|---:|---:|---:|---:|---:|
| WeVisOne raw | 46.7% (14/30) | 0.829 ± 0.010 | 21.7% (273/1257) | 0.611 ± 0.017 | 16.7% (130/780) | 0.937 ± 0.007 |
| WeVisOne + gate | 40.0% (12/30) | 0.829 ± 0.010 | 18.9% (237/1257) | 0.607 ± 0.023 | 17.4% (136/780) | 0.937 ± 0.007 |
| YOLO conf 0.25 | 16.7% (5/30) | 0.774 ± 0.005 | 44.5% (559/1257) | 0.476 ± 0.070 | 40.5% (316/780) | 0.731 ± 0.015 |
| YOLO 驗證校準 | 0.0% (0/30) | 0.704 ± 0.045 | 12.7% (160/1257) | 0.380 ± 0.005 | 56.3% (439/780) | 0.731 ± 0.015 |
| nnU-Net raw | 30.0% (3/10) | 0.823 | 72.3% (303/419) | 0.493 | 26.2% (68/260) | 0.681 |
| nnU-Net + gate | 0.0% (0/10) | 0.642 | 4.1% (17/419) | 0.156 | 81.5% (212/260) | 0.681 |

只有病灶影像的外部資料集（raw 輸出；BrEaST 另有 4 張正常影像）：

| 模型 | BUS_UC 病灶 Dice | BUS_UC 零重疊 | BUS-BRA 病灶 Dice | BUS-BRA 零重疊 | BrEaST 病灶 Dice | BrEaST 零重疊 | BrEaST 正常誤報 |
|---|---:|---:|---:|---:|---:|---:|---:|
| WeVisOne | 0.880 ± 0.001 | 0.9% (22/2433) | 0.733 ± 0.009 | 4.4% (49/1122) | 0.701 ± 0.011 | 13.2% (100/756) | 5/12 |
| YOLO 0.25 | 0.625 ± 0.021 | 19.4% (473/2433) | 0.398 ± 0.089 | 48.8% (547/1122) | 0.443 ± 0.076 | 45.2% (342/756) | 4/12 |
| nnU-Net | 0.819 | 0.9% (7/811) | 0.677 | 11.8% (44/374) | 0.554 | 28.6% (72/252) | 2/4 |

UCLM 測試病人子集（`uclm:test`，331 張）的結論相同：WeVisOne raw 病灶 Dice 0.716，YOLO 0.583，nnU-Net 0.584。完整欄位見[附錄 REPORT.md](REPORT.md)。

nnU-Net 在 BUSI 內部與 WeVisOne 幾乎相同，但外部正常影像誤報率達 69–72%。用驗證集校準的閘門壓低誤報後，病灶也大量消失。可能原因之一是最大前景機率並不是為「有無病灶」設計的分數，詳見第 18 節。

## 5. 在相同誤報率下比較病灶表現

這一節包含兩種不同的分析；固定操作點的 CI 不適用於測試集選出的 matched-FPR 包絡線。

### 測試集選門檻的操作曲線

逐模型、逐 seed、逐測試集掃分數門檻，在測試 FPR ≤ 5%／10%／15% 的限制下，取測試病灶 Dice 最高的點。選擇同時使用測試正常標籤及病灶 GT，因此可能偏樂觀，只作描述性分析。相同的是 FPR 上限，各模型實際 FPR 未必相等。mean ± SD 是訓練 seed 間的變異，不是信賴區間；本分析沒有 matched-FPR 優勢的顯著性檢定。

| 資料集 | 模型 | FPR ≤ 5%：Dice / 零重疊 % | FPR ≤ 10% | FPR ≤ 15% |
|---|---|---|---|---|
| uclm:all | WeVisOne (presence gate) | 0.527 ± 0.014 / 29.9 ± 2.8 | 0.582 ± 0.006 / 20.9 ± 2.1 | 0.603 ± 0.011 / 17.9 ± 1.2 |
| uclm:all | YOLO (conf threshold) | 0.324 ± 0.002 / 64.2 ± 0.7 | 0.363 ± 0.004 / 58.8 ± 1.2 | 0.405 ± 0.017 / 53.1 ± 1.7 |
| uclm:all | nnU-Net (max-prob gate) | 0.173 ± 0.015 / 78.8 ± 2.3 | 0.250 ± 0.008 / 69.1 ± 0.8 | 0.300 ± 0.022 / 61.7 ± 3.6 |
| uclm:test | WeVisOne (presence gate) | 0.658 ± 0.010 / 18.4 ± 1.6 | 0.698 ± 0.022 / 12.8 ± 2.5 | 0.710 ± 0.019 / 10.7 ± 2.1 |
| uclm:test | YOLO (conf threshold) | 0.476 ± 0.023 / 47.6 ± 3.5 | 0.504 ± 0.026 / 44.1 ± 3.5 | 0.540 ± 0.036 / 38.9 ± 4.0 |
| uclm:test | nnU-Net (max-prob gate) | 0.300 ± 0.015 / 64.3 ± 0.7 | 0.373 ± 0.014 / 55.0 ± 1.1 | 0.420 ± 0.032 / 47.8 ± 4.9 |

各點實際 FPR 與所選門檻見 [report.json](report.json) 的 `matched_fpr` 欄位。

![測試集操作曲線](fig_operating_uclm.png)

### 固定操作點的病人配對 bootstrap

比較驗證集校準／預設門檻的固定預測；先對每張影像跨 seed 平均，再以病人為單位配對重抽 5,000 次。不在重抽樣內重新訓練或校準門檻。95% percentile CI 未作多重比較校正，只涵蓋固定模型與門檻下的病人抽樣不確定性。UCLM 使用病人 ID；BUSI 與 BUS_UC 沒有病人 ID，以既有影像／去重群組作抽樣單位，不能將群組數當成已知病人數。ΔFPR > 0 對 WeVisOne 不利，ΔDice > 0 有利。

| 比較 | 影像 / 病人或群組 | ΔFPR 百分點 [95% CI] | Δ病灶 Dice [95% CI] |
|---|---:|---:|---:|
| uclm:all / WeVisOne gate vs YOLO cal | 679 / 38 | +6.1 [+1.3, +11.1] | +0.227 [+0.169, +0.295] |
| uclm:all / WeVisOne raw vs YOLO 0.25 | 679 / 38 | -22.8 [-27.9, -17.3] | +0.135 [+0.080, +0.198] |
| uclm:all / WeVisOne aug gate vs YOLO cal | 679 / 38 | -0.9 [-5.0, +3.5] | +0.192 [+0.133, +0.259] |
| uclm:all / WeVisOne aug gate vs YOLO26m+US-aug cal | 679 / 38 | +4.1 [+0.1, +8.6] | +0.118 [+0.063, +0.177] |
| uclm:all / WeVisOne gate vs YOLO26x cal | 679 / 38 | -0.8 [-6.1, +5.4] | +0.206 [+0.142, +0.277] |
| uclm:all / WeVisOne 460 upd gate vs 230 upd gate | 679 / 38 | -0.4 [-2.1, +1.2] | +0.007 [-0.019, +0.032] |
| uclm:all / WeVisOne 690 upd gate vs 230 upd gate | 679 / 38 | -4.1 [-6.0, -2.4] | +0.003 [-0.022, +0.031] |
| uclm:all / WeVisOne LoKr gate vs LoRA gate | 679 / 38 | +6.8 [+4.2, +9.6] | -0.022 [-0.041, -0.004] |
| uclm:test / WeVisOne gate vs YOLO cal | 331 / 18 | +5.7 [-0.3, +12.5] | +0.202 [+0.116, +0.313] |
| uclm:test / WeVisOne raw vs YOLO 0.25 | 331 / 18 | -22.5 [-29.3, -15.6] | +0.133 [+0.050, +0.238] |
| uclm:test / WeVisOne aug gate vs YOLO cal | 331 / 18 | -0.4 [-5.4, +6.1] | +0.184 [+0.096, +0.300] |
| uclm:test / WeVisOne aug gate vs YOLO26m+US-aug cal | 331 / 18 | +4.3 [-0.8, +10.2] | +0.106 [+0.025, +0.201] |
| uclm:test / WeVisOne gate vs YOLO26x cal | 331 / 18 | +1.1 [-4.2, +7.3] | +0.186 [+0.098, +0.300] |
| uclm:test / WeVisOne 460 upd gate vs 230 upd gate | 331 / 18 | -0.7 [-3.6, +2.4] | +0.006 [-0.033, +0.040] |
| uclm:test / WeVisOne 690 upd gate vs 230 upd gate | 331 / 18 | -3.7 [-7.1, -1.0] | +0.004 [-0.020, +0.029] |
| uclm:test / WeVisOne LoKr gate vs LoRA gate | 331 / 18 | +9.0 [+5.2, +13.4] | -0.018 [-0.042, -0.002] |
| busuc:all / WeVisOne gate vs YOLO cal | 811 / 811 | – | +0.378 [+0.352, +0.403] |
| busuc:all / WeVisOne raw vs YOLO 0.25 | 811 / 811 | – | +0.254 [+0.234, +0.275] |
| busuc:all / WeVisOne aug gate vs YOLO cal | 811 / 811 | – | +0.321 [+0.296, +0.345] |
| busuc:all / WeVisOne aug gate vs YOLO26m+US-aug cal | 811 / 811 | – | +0.314 [+0.292, +0.336] |
| busuc:all / WeVisOne gate vs YOLO26x cal | 811 / 811 | – | +0.294 [+0.273, +0.316] |
| busuc:all / WeVisOne 460 upd gate vs 230 upd gate | 811 / 811 | – | -0.004 [-0.008, +0.001] |
| busuc:all / WeVisOne 690 upd gate vs 230 upd gate | 811 / 811 | – | -0.022 [-0.027, -0.016] |
| busuc:all / WeVisOne LoKr gate vs LoRA gate | 811 / 811 | – | -0.008 [-0.014, -0.003] |
| uclm:test / BUSI+BRA+UCLMtrain WeVisOne per-source gate vs YOLO per-source cal | 331 / 18 | -2.0 [-5.5, +1.3] | -0.093 [-0.145, -0.033] |
| BUSI OOF / WeVisOne gate vs YOLO cal | 529 / 529 | +6.9 [-2.7, +16.9] | +0.061 [+0.030, +0.090] |
| BUSI OOF / WeVisOne raw vs YOLO 0.25 | 529 / 529 | +8.3 [-5.4, +21.7] | +0.069 [+0.044, +0.095] |

UCLM held-out test 的 gate/cal FPR 差 CI 跨 0，無法判定 FPR 有差異；UCLM all 的 FPR 差 CI 全為正，WeVisOne FPR 較高。強增強版的 FPR 差 CI 跨 0 也不能解讀成兩模型等效。UCLM test 是 all 的子集，兩列不是獨立驗證。

## 6. 端到端失敗分解

把每張病灶影像依輸出分類。WeVisOne 從回應文字解析 `<box>` 座標，YOLO 使用偵測框。分類依據是與 GT 框的最大 IoU：

- none：沒有輸出
- malformed：格式無法解析
- off：IoU < 0.1
- partial：介於 off 與 hit 之間
- hit：IoU ≥ 0.5

括號內為該類的平均 Dice。

| 資料集 | 模型 | none | malformed | off | partial | hit | 框 recall@0.5 |
|---|---|---:|---:|---:|---:|---:|---:|
| BUSI 測試（66） | WeVisOne s42 | 0 | 0 | 3 (0.03) | 4 (0.48) | 59 (0.90) | 0.894 |
| BUSI 測試 | YOLO s42 校準 | 9 | 0 | 2 (0.02) | 1 (0.53) | 54 (0.90) | 0.818 |
| UCLM 全部（260） | WeVisOne s42 / s43 / s44 | 31 / 15 / 22 | 0 / 0 / 0 | 38 / 45 / 43 | 31 / 30 / 27 | 160 / 170 / 168 | 0.58–0.61 |
| UCLM 全部 | YOLO s42 / s43 / s44 校準 | 128 / 146 / 141 | 0 | 16 / 4 / 6 | 7 / 2 / 8 | 109 / 108 / 105 | 0.39–0.40 |
| BUS-BRA（374） | WeVisOne s42 | 0 | 0 | 37 (0.05) | 64 (0.56) | 273 (0.88) | 0.730 |
| BUS-BRA | YOLO s42 校準 | 251 | 0 | 2 | 9 | 112 (0.88) | 0.299 |
| BrEaST（252） | WeVisOne s42 | 24 | 0 | 14 | 31 | 183 (0.88) | 0.726 |
| BrEaST | YOLO s42 校準 | 149 | 0 | 3 | 9 | 91 (0.89) | 0.361 |

- 各模型自行命中的影像 Dice 約 0.88–0.91，但這兩群影像不一定相同；不能據此判定 mask 品質相同。配對共同命中比較見第 12 節。
- 外部資料上，YOLO 的損失幾乎都來自「沒有偵測」。WeVisOne 的損失分散在「框錯位置」與「判為無病灶」兩類。
- 完整表格見 [FAILURES.md](FAILURES.md)，包含 conf 0.25、所有 seed 與資料集、計數錯誤率，以及各類別佔的 Dice 損失。

## 7. 框與 decoder 的貢獻：同一組框，不同 decoder

| 資料集 | MedSAM + GT 框 | WeVisOne decoder + GT 框 | MedSAM + YOLO 校準框 | WeVisOne decoder + YOLO 校準框（3 seeds） | WeVisOne 端到端 | YOLO 校準端到端 |
|---|---:|---:|---:|---:|---:|---:|
| BUSI 測試 | 0.872 | 0.919 | 0.681 | 0.707 ± 0.045 | 0.833 | 0.704 |
| UCLM 全部 | 0.784 | 0.908 | 0.355 | 0.384 ± 0.005 | 0.592 | 0.380 |
| UCLM 測試病人 | 0.805 | 0.924 | 0.473 | 0.513 ± 0.010 | 0.693 | 0.506 |
| BUS_UC | 0.899 | – | – | – | 0.880 | 0.502 |
| BUS-BRA | 0.845 | – | – | – | 0.733 | 0.291 |

WeVisOne 端到端在 BUSI 與 UCLM 三列為 seed 42，其餘為 3 seeds 平均。「–」表示該組合沒有執行。

- **給相同的 GT 框**，經 BUSI 微調的 WeVisOne decoder 比零樣本 MedSAM 高 0.05–0.12。MedSAM 沒有在 BUSI 上微調，所以這一欄比較的是「微調過的 decoder」與「通用 decoder」，不是架構優劣。
- **給相同的 YOLO 框**，兩種 decoder 與 YOLO 自己的結果相差都在 ±0.04 以內。
  - 完整的混合結果見附錄 REPORT.md 第 1 節：YOLO 0.25 框 → WeVisOne decoder 在 UCLM 全部為 0.483，YOLO 0.25 自己為 0.476。
  - 混合模型的誤報率與 YOLO 完全相同，因為有無病灶仍由 YOLO 決定。
- **結論**：把「判斷有無病灶與定位」交給 YOLO、只用 WeVisOne 畫 mask，結果與 YOLO 本身相同。框與 `None` 判斷是外部差距的重要來源；共同命中的條件式 Dice 仍有差異，不能推論 decoder 完全沒有貢獻（第 12 節）。

## 8. 零樣本與微調、預訓練曝光

WeVisOne 的 repo 沒有公開預訓練資料清單，**無法排除它看過 BUSI 或其他公開乳房超音波資料**。我們能做的是比較零樣本與微調後的表現（第 13 節另有記憶測試）。

| 資料集 | 零樣本 病灶 Dice | 微調後（3 seeds） | 零樣本 零重疊 | 微調後 零重疊 | 零樣本 正常誤報 |
|---|---:|---:|---:|---:|---:|
| BUSI 測試 | 0.700 | 0.829 ± 0.010 | 2/66 | 3/198 | 10/10 |
| UCLM 全部 | 0.554 | 0.611 ± 0.017 | 13/260 | 130/780 | 419/419 |
| BUS_UC | **0.880** | 0.880 ± 0.001 | 2/811 | 22/2433 | – |
| BUS-BRA | 0.545 | 0.733 ± 0.009 | 11/374 | 49/1122 | – |
| BrEaST | 0.618 | 0.701 ± 0.011 | 6/252 | 100/756 | 4/4 |

- 零樣本模型對**每一張**正常影像都會輸出病灶，必須經過微調才學會回答 `None`。
- 微調提高了所有資料集的 Dice，但也讓零重疊增加，因為部分真病灶被判成 `None`。BrEaST 由 6/252 增至每個 seed 31–37/252。
- **BUS_UC 零樣本就有 0.880，微調後完全不變。** 有兩種可能：
  - BUS_UC 本身較容易：256×256 裁切、病灶置中。nnU-Net 從零訓練也有 0.819，MedSAM 用 GT 框有 0.899，支持這個解釋。
  - 預訓練見過 BUS_UC。第 13 節的記憶測試沒有找到這方面的證據。
- 完整表格（含閘門）見 [PROMPT_ZEROSHOT.md](PROMPT_ZEROSHOT.md)。

## 9. 提示詞「+None」：3 個 seed 的結果

提示詞：`Locate the instances that match the following description and provide the alpha mattes: breast lesion.\nIf no breast lesion is visible, return None.`

| 資料集 | 原提示 raw FPR | +None raw FPR | 原提示 病灶 Dice | +None 病灶 Dice | 原提示 零重疊 | +None 零重疊 |
|---|---:|---:|---:|---:|---:|---:|
| BUSI 測試 | 14/30 | 12/30 | 0.829 ± 0.010 | 0.825 ± 0.002 | 3/198 | 3/198 |
| UCLM 全部 | 273/1257 | **325/1257** | 0.611 ± 0.017 | 0.623 ± 0.015 | 130/780 | 122/780 |
| UCLM 測試病人 | 100/564 | 131/564 | 0.716 ± 0.022 | 0.729 ± 0.024 | 42/429 | 36/429 |
| BUS-BRA | – | – | 0.733 ± 0.009 | 0.712 ± 0.011 | 49/1122 | 79/1122 |
| BrEaST | 5/12 | 5/12 | 0.701 ± 0.011 | 0.676 ± 0.029 | 100/756 | 131/756 |

- **seed 42 單獨看是改善**：UCLM 誤報由 65/419 降到 53/419，配對分析修好 22 張正常影像、新增 10 張誤報。
- **3 個 seed 合計反而變差**：未加閘門的誤報由 273 增加到 325/1257；加上閘門後兩者相同（237 vs 236/1257）。
- BUS-BRA 與 BrEaST 的病灶 Dice 下降，零重疊增加。
- 這個提示詞是看過驗證集與 UCLM 的個案後才提出的，屬於探索性結果，而且沒有通過多 seed 驗證。

## 10. 強資料增強（3 seeds）

強增強版 WeVisOne 與基線使用相同的 LoRA + decoder 微調與相同步數，只多了以下隨機增強：

| 機率 | 增強 |
|---:|---|
| 70% | 仿射：縮放 0.8–1.2、旋轉 ±10°、平移 ±10%，邊緣補黑 |
| 80% | gamma 0.6–1.6、對比、亮度 |
| 30% | 斑點雜訊 |
| 25% | 模糊 |
| 20% | 解析度下降 |

| 資料集 | 基線 raw FPR | 強增強 raw FPR | 基線 病灶 Dice | 強增強 病灶 Dice | 基線 AUROC | 強增強 AUROC | 基線 F1 | 強增強 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BUSI 測試 | 46.7% (14/30) | 36.7% (11/30) | 0.829 ± 0.010 | 0.808 ± 0.007 | 0.976 | 0.977 | 0.951 | 0.955 |
| UCLM 全部 | 21.7% (273/1257) | **13.2% (166/1257)** | **0.611 ± 0.017** | 0.577 ± 0.008 | 0.937 | 0.935 | 0.737 | **0.781** |
| UCLM 測試病人 | 17.7% (100/564) | 10.6% (60/564) | 0.716 ± 0.022 | 0.691 ± 0.002 | 0.954 | 0.955 | 0.838 | 0.876 |
| BUS_UC | – | – | **0.880 ± 0.001** | 0.823 ± 0.017 | – | – | 0.991 | 0.991 |
| BUS-BRA | – | – | **0.733 ± 0.009** | 0.642 ± 0.014 | – | – | 0.957 | 0.964 |
| BrEaST | 5/12 | 5/12 | **0.701 ± 0.011** | 0.647 ± 0.025 | 0.902 | 0.878 | 0.912 | 0.918 |

- **誤報率下降、Dice 下降、AUROC 不變**：模型區分正常與病灶的能力沒有變，只是更傾向回答 `None`，而且分出的 mask 變粗糙。這是操作點的移動，不是泛化能力的提升。
- 影像層級 F1 在 UCLM 上升（0.737 → 0.781），是因為誤報減少，計數上的病灶命中率幾乎不變。
- 結論：強增強在「誤報很貴」的場景可以考慮，但**不能**說它改善了跨資料集泛化。

## 11. 合成干擾壓力測試（seed 42）

8 類干擾 × 2 個強度，參數事先固定，每張影像的干擾都是確定性的；幾何干擾會同步轉換 GT。閾值一律沿用 BUSI 驗證集。格內數字依序為：BUSI 病灶 Dice / UCLM 測試病人病灶 Dice / UCLM 正常誤報率 %。

| 干擾 | WeVisOne gate | WeVisOne 強增強 gate | YOLO 校準 | nnU-Net gate |
|---|---|---|---|---|
| 無 | 0.833 / 0.674 / 8.0 | 0.815 / 0.692 / 9.0 | 0.748 / 0.498 / 12.2 | 0.642 / 0.249 / 3.2 |
| 增益 1* | 0.804 / 0.672 / 7.4 | 0.797 / 0.686 / 9.0 | 0.698 / 0.475 / 5.3 | 0.565 / 0.219 / 3.2 |
| 增益 2* | 0.818 / 0.633 / 5.9 | 0.785 / 0.629 / 6.4 | 0.670 / 0.391 / 3.2 | 0.596 / 0.197 / 2.7 |
| 斑點 1* | 0.797 / 0.667 / 11.2 | 0.754 / 0.668 / 11.2 | 0.170 / 0.159 / **93.6** | 0.545 / 0.248 / 3.2 |
| 斑點 2* | 0.779 / 0.693 / 11.7 | 0.748 / 0.668 / 12.2 | 0.174 / 0.164 / **98.4** | 0.491 / 0.294 / 3.2 |
| 模糊 1* | 0.812 / 0.646 / 3.7 | 0.795 / 0.680 / 10.6 | 0.692 / 0.518 / 6.4 | 0.599 / 0.261 / 5.3 |
| 模糊 2* | 0.785 / 0.697 / 8.5 | 0.770 / 0.727 / 13.3 | 0.619 / 0.490 / 10.6 | 0.645 / 0.267 / 6.4 |
| TGC 1 | 0.832 / 0.659 / 6.9 | 0.821 / 0.660 / 8.0 | 0.751 / 0.473 / 10.1 | 0.619 / 0.246 / 3.7 |
| TGC 2 | 0.841 / 0.636 / 7.4 | 0.803 / 0.659 / 8.5 | 0.746 / 0.487 / 9.6 | 0.556 / 0.203 / 3.2 |
| JPEG 1 | 0.823 / 0.690 / 7.4 | 0.799 / 0.710 / 11.7 | 0.755 / 0.508 / 32.4 | 0.642 / 0.243 / 3.2 |
| JPEG 2 | 0.802 / 0.714 / 21.8 | 0.755 / 0.713 / 15.4 | 0.714 / 0.454 / 44.1 | 0.614 / 0.239 / 3.7 |
| 身體標記圖示 1 | 0.826 / 0.707 / 8.5 | 0.779 / 0.686 / 11.7 | 0.717 / 0.465 / 36.7 | 0.615 / 0.245 / 3.2 |
| 身體標記圖示 2 | 0.821 / 0.695 / 29.8 | 0.775 / 0.665 / 26.6 | 0.636 / 0.447 / 42.6 | 0.548 / 0.183 / 11.7 |
| 扇形探頭 1† | 0.821 / 0.692 / 14.9 | 0.805 / 0.684 / 9.6 | 0.485 / 0.415 / 44.1 | 0.501 / 0.229 / 5.3 |
| 扇形探頭 2† | 0.794 / 0.643 / 23.0 | 0.795 / 0.649 / 8.9 | 0.578 / 0.283 / **86.4** | 0.351 / 0.237 / 2.6 |
| 視野縮小 1† | 0.826 / 0.716 / 20.2 | 0.830 / 0.702 / 10.6 | 0.795 / 0.527 / 3.2 | 0.577 / 0.259 / 1.6 |
| 視野縮小 2† | 0.807 / 0.656 / **94.1** | 0.780 / 0.665 / 21.3 | 0.711 / 0.481 / 1.6 | 0.619 / 0.313 / 2.1 |

\* 與強增強的訓練內容直接重疊（增益、斑點、模糊）。
† 與強增強部分重疊：縮放 0.8 加黑邊類似視野縮小，旋轉與平移產生的黑邊類似扇形邊界。

- **YOLO 的弱點是斑點雜訊。** 雜訊稍強，UCLM 正常影像幾乎全部誤報，病灶 Dice 掉到 0.16。JPEG、身體標記圖示、扇形探頭也讓誤報升到 32–86%。
- **WeVisOne 基線的弱點是視野縮小。** 影像縮成 55% 放在黑框中，誤報升到 94%，但病灶 Dice 幾乎不變。顯示它判斷「有無病灶」時受畫面版面影響。
- **強增強把視野縮小 2 的誤報由 94% 降到 21%**，扇形探頭 2 由 23% 降到 9%。但這兩類與強增強的訓練內容部分重疊，**不能**當作「對沒見過的變化更穩健」的證據。真正沒在訓練中出現過的只有 TGC、JPEG、身體標記圖示三類，強增強在這三類沒有一致的改善。
- **nnU-Net 閘門的誤報一直很低**，但這是因為閘門本來就壓掉了大部分病灶（無干擾時 UCLM Dice 只有 0.249）。
- 合成干擾只能說明模型對**特定、人為設計的影像變化**是否穩健，不能取代真實外部資料，也無法排除預訓練曝光。

## 12. 影像層級 F1

保留任意 GT 像素重疊的寬鬆 F1，新增 **union-mask IoU ≥ 0.25／0.50** 的嚴格定位 F1（256×256）。TP 為命中病灶影像；未命中病灶計 FN；有非空但未命中的病灶預測另計 FP；正常影像有任一前景像素也計 FP。門檻等號包含在命中條件內。這是影像級 union-mask 指標，並非病灶實例的一對一匹配 F1；同一張影像額外預測的區域會降低 union IoU，但不逐實例加計 FP。

以下採各自驗證集固定門檻（WeVisOne gate／YOLO cal）；F1 為三 seed 計數合併值，括號為 TP／FP／FN。三 seed 反覆使用相同測試影像，不能當成三倍獨立樣本。

| 資料集 | 命中條件 | WeVisOne gate F1 (TP/FP/FN) | YOLO cal F1 (TP/FP/FN) |
|---|---|---:|---:|
| busi:test | any_overlap | 0.956 (195/15/3) | 0.885 (158/1/40) |
| busi:test | iou_0.25 | 0.907 (185/25/13) | 0.857 (153/6/45) |
| busi:test | iou_0.50 | 0.868 (177/33/21) | 0.846 (151/8/47) |
| uclm:test | any_overlap | 0.844 (382/94/47) | 0.652 (243/73/186) |
| uclm:test | iou_0.25 | 0.738 (334/142/95) | 0.642 (239/77/190) |
| uclm:test | iou_0.50 | 0.703 (318/158/111) | 0.626 (233/83/196) |
| uclm:all | any_overlap | 0.748 (644/297/136) | 0.523 (341/184/439) |
| uclm:all | iou_0.25 | 0.623 (536/405/244) | 0.507 (331/194/449) |
| uclm:all | iou_0.50 | 0.562 (484/457/296) | 0.486 (317/208/463) |
| busuc:all | any_overlap | 0.991 (2408/20/25) | 0.726 (1399/22/1034) |
| busuc:all | iou_0.25 | 0.972 (2362/66/71) | 0.717 (1381/40/1052) |
| busuc:all | iou_0.50 | 0.943 (2293/135/140) | 0.699 (1347/74/1086) |
| busbra:test | any_overlap | 0.956 (1070/47/52) | 0.501 (379/11/743) |
| busbra:test | iou_0.25 | 0.872 (976/141/146) | 0.500 (378/12/744) |
| busbra:test | iou_0.50 | 0.741 (829/288/293) | 0.464 (351/39/771) |
| breast:all | any_overlap | 0.907 (647/24/109) | 0.552 (291/7/465) |
| breast:all | iou_0.25 | 0.831 (593/78/163) | 0.539 (284/14/472) |
| breast:all | iou_0.50 | 0.772 (551/120/205) | 0.510 (269/29/487) |

完整模型、raw／校準操作點、precision／recall 與跨 seed F1 的 mean ± SD 見 [STRICT_F1.md](STRICT_F1.md)；舊指標見 [F1.md](F1.md)。

### 相同 seed 共同命中的病灶影像

A = WeVisOne gate，B = YOLO cal。同 seed 按影像 ID 配對，僅對雙方共同命中的影像比較 Dice。下列計數為 seed 合併，Dice 先逐 seed 在共同命中影像上平均，再跨 seed 平均。不同 seed／命中條件的共同子集會改變；這是模型依賴的條件式比較，不能單獨證明無條件的分割優勢或 decoder 因果貢獻。

| 資料集 | 命中條件 | 共同 / 僅 A / 僅 B / 皆未 | A Dice | B Dice | 配對 ΔDice mean ± SD |
|---|---|---|---:|---:|---:|
| busi:test | any_overlap | 158 / 37 / 0 / 3 | 0.877 ± 0.004 | 0.883 ± 0.003 | -0.006 ± 0.002 |
| busi:test | iou_0.25 | 153 / 32 / 0 / 13 | 0.901 ± 0.008 | 0.910 ± 0.012 | -0.009 ± 0.005 |
| busi:test | iou_0.50 | 147 / 30 / 4 / 17 | 0.911 ± 0.003 | 0.916 ± 0.006 | -0.005 ± 0.003 |
| uclm:test | any_overlap | 231 / 151 / 12 / 35 | 0.881 ± 0.026 | 0.896 ± 0.024 | -0.014 ± 0.014 |
| uclm:test | iou_0.25 | 215 / 119 / 24 / 71 | 0.927 ± 0.005 | 0.912 ± 0.010 | 0.014 ± 0.005 |
| uclm:test | iou_0.50 | 212 / 106 / 21 / 90 | 0.929 ± 0.005 | 0.916 ± 0.010 | 0.012 ± 0.006 |
| uclm:all | any_overlap | 324 / 320 / 17 / 119 | 0.829 ± 0.029 | 0.872 ± 0.022 | -0.042 ± 0.012 |
| uclm:all | iou_0.25 | 289 / 247 / 42 / 202 | 0.902 ± 0.009 | 0.897 ± 0.016 | 0.005 ± 0.008 |
| uclm:all | iou_0.50 | 275 / 209 / 42 / 254 | 0.914 ± 0.005 | 0.908 ± 0.010 | 0.006 ± 0.005 |

所有測試集與 raw/0.25 配對另見 [COMMON_HITS.md](COMMON_HITS.md)；每個 seed 的四組影像 ID 與 Dice 保存在 [common_hits.json](common_hits.json)。

## 13. 記憶測試：輕微幾何變換後表現是否下降

**想法**：如果 WeVisOne 在預訓練時背下了某個資料集，例如 BUS_UC，那麼把影像稍微翻轉或移動後，它在該資料集的表現應該比其他資料集掉得更多。

**設定**

- 4 種保留標註的輕微變換：水平翻轉、旋轉 ±8°、中心放大 1.15 倍、平移 8%。GT 同步轉換。
- 對 5 個資料集都測試，比較零樣本 WeVisOne、BUSI 微調 WeVisOne（seed 42）與 nnU-Net。nnU-Net 從零訓練，不可能看過外部資料，作為參考。
- 下降百分比 = 100 × (原始 − 變換後) / 原始。正值代表變差。

下表為 4 種變換的平均下降百分比，格式為病灶 Dice / 影像層級 F1：

| 資料集 | 零樣本 WeVisOne | 微調 WeVisOne | nnU-Net（參考） |
|---|---|---|---|
| BUSI 測試 | +3.0% / −0.4% | +2.3% / −0.5% | +1.3% / +2.5% |
| UCLM 全部 | −2.8% / −0.4% | −2.7% / +2.6% | −2.0% / −4.4% |
| **BUS_UC** | **−0.1% / +0.2%** | **+0.5% / +0.2%** | **+0.5% / −0.3%** |
| BUS-BRA | +3.4% / +0.6% | +8.2% / −0.2% | +4.4% / +3.7% |
| BrEaST | −2.9% / −0.3% | −1.4% / −1.2% | +1.7% / +2.0% |

- **BUS_UC 在變換後幾乎沒有下降**：零樣本 −0.1%，比其他資料集都穩定，也與 nnU-Net 相同。沒有看到「看過所以背下來」的跡象。
- 下降最多的是 BUS-BRA 上的旋轉 8°：三個模型都掉 14–19%，nnU-Net 也一樣，因此是資料本身的性質，不是記憶。
- 原始零樣本 Dice 0.880 較合理的解釋是 BUS_UC 本身容易：nnU-Net 0.819，MedSAM 用 GT 框 0.899。
- **這個測試的檢定力有限**：如果預訓練本身就用過翻轉、旋轉等增強，背下來的模型對這些變換同樣會穩定。所以它只能說「沒有找到記憶的證據」，不能證明「沒有看過」。
- 完整的逐變換表格見 [MEMO.md](MEMO.md)。

## 14. 分組 5 折交叉驗證（BUSI 全部 529 張，72 張正常）

依重複群組分組做 5 折，每張影像都恰好當一次測試（out-of-fold），正常影像由 10 張增加到 72 張。WeVisOne 與 YOLO 每折都只訓練 1 次（seed 42）。

| 模型 | 操作點 | FPR | 病灶 Dice | 零重疊 | AUROC | 誤報 10% 時的靈敏度 |
|---|---|---:|---:|---:|---:|---:|
| WeVisOne | raw | 26.4% (19/72) | **0.807** | 5.3% | **0.975** | **0.934** |
| WeVisOne | gate | 13.9% (10/72) | 0.760 | 11.2% | 0.975 | 0.934 |
| YOLO | 0.25 | 18.1% (13/72) | 0.738 | 10.9% | 0.944 | 0.869 |
| YOLO | 校準 | **6.9% (5/72)** | 0.699 | 18.2% | 0.944 | 0.869 |

- WeVisOne 在 BUSI 內部的 Dice 與 AUROC 都比 YOLO 好，Dice 差值 +0.061 [+0.030, +0.090] 顯著。
- 誤報率 WeVisOne 較高（+6.9 百分點），但信賴區間 [−2.7, +16.9] 包含 0。
- 期中版寫「正常影像從 10 張增加到 133 張」有誤：清理後的 BUSI 共 72 張正常影像。

## 15. 少量資料（BUSI 訓練集的 10% / 25% / 50%）

每個比例使用相對應的子集 seed 與訓練 seed 42／43／44；同一 seed 的較小子集包含在較大子集中。WeVisOne 維持 230 次更新、5 次驗證，並以 BUSI 驗證集選 checkpoint 與 gate；YOLO 使用原有訓練設定。mean ± sample SD 同時包含子集抽樣與訓練 seed 的變異，未將兩者分離。以下都是固定操作點的全病灶影像平均 Dice。

| 訓練比例 | WeVisOne runs | YOLO runs | WeVisOne BUSI Dice | YOLO BUSI Dice | WeVisOne UCLM Dice | YOLO UCLM Dice | WeVisOne UCLM AUROC | YOLO UCLM AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 3 | 3 | 0.416 ± 0.102 | 0.069 ± 0.035 | 0.301 ± 0.079 | 0.032 ± 0.035 | 0.872 ± 0.028 | 0.601 ± 0.033 |
| 25% | 3 | 3 | 0.740 ± 0.107 | 0.650 ± 0.051 | 0.534 ± 0.112 | 0.391 ± 0.021 | 0.935 ± 0.014 | 0.729 ± 0.008 |
| 50% | 3 | 3 | 0.807 ± 0.021 | 0.706 ± 0.013 | 0.600 ± 0.056 | 0.434 ± 0.063 | 0.929 ± 0.008 | 0.773 ± 0.030 |
| 100% | 3 | 3 | 0.829 ± 0.010 | 0.704 ± 0.045 | 0.607 ± 0.023 | 0.380 ± 0.005 | 0.937 ± 0.007 | 0.731 ± 0.015 |

少量資料完整 run：9/9；只有 230 步、5 次驗證、checkpoint 與所有驗證／測試影像 ID 均完整的 run 才列入。逐 run 檢查見 [low_data_status.json](low_data_status.json)。預訓練曝光未知，少資料優勢不能單獨歸因於架構或訓練方法。

## 16. 多來源訓練

加入其他資料集一起訓練，評估 UCLM 測試病人（18 位，任何實驗都沒用過）與 BUS_UC（從未用於訓練）。

- WeVisOne 多來源版使用強增強，訓練 690 steps（3 倍資料量配 3 倍步數）。
- WeVisOne 與 YOLO 都是 3 個 seeds（42/43/44）。
- 閘門閾值由合併後的驗證集決定。表中 FPR 與零重疊為 3 seeds 加總，Dice 與 AUROC 為平均 ± SD。

| 訓練資料 | 模型 | UCLM 測試 FPR | UCLM 測試 病灶 Dice | UCLM 測試 零重疊 | UCLM 測試 AUROC | BUS_UC 病灶 Dice | BUS-BRA 病灶 Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| BUSI | WeVisOne 強增強 gate | 9.4% (53/564) | 0.690 ± 0.004 | 11.9% | 0.955 | 0.822 | 0.641 |
| BUSI | YOLO 校準 | 9.8% (55/564) | 0.506 ± 0.011 | 43.4% | 0.820 | 0.502 | 0.291 |
| BUSI + BUS-BRA | WeVisOne raw | 8.5% (48/564) | **0.734 ± 0.026** | 13.3% (56/429) | **0.969** | – | – |
| BUSI + BUS-BRA | WeVisOne gate | 7.1% (40/564) | 0.712 ± 0.026 | 16.6% (71/429) | 0.969 | **0.876** | 0.867 |
| BUSI + BUS-BRA | YOLO 0.25 | 25.4% (143/564) | 0.746 ± 0.006 | 11.0% (47/429) | 0.927 | – | – |
| BUSI + BUS-BRA | YOLO 校準 | 5.1% (29/564) | 0.654 ± 0.030 | 26.3% (113/429) | 0.927 | 0.750 | 0.863 |
| + UCLM 訓練病人 | WeVisOne raw | 4.4% (25/564) | 0.685 ± 0.045 | 21.4% (93/429) | **0.967** | – | – |
| + UCLM 訓練病人 | WeVisOne gate | 1.1% (6/564) | 0.312 ± 0.276 | 65.3% (280/429) | 0.967 | **0.872** | 0.864 |
| + UCLM 訓練病人 | YOLO 0.25 | 8.9% (50/564) | **0.768 ± 0.025** | 11.7% (50/429) | 0.954 | – | – |
| + UCLM 訓練病人 | YOLO 校準 | **2.3% (13/564)** | 0.688 ± 0.030 | 23.5% (101/429) | 0.954 | 0.790 | 0.869 |

每個 seed 的 WeVisOne 閘門結果（加入 UCLM 訓練病人，UCLM 測試病人）：

| seed | raw FPR / Dice / 零重疊 | gate FPR / Dice / 零重疊 |
|---:|---|---|
| 42 | 15/188 / 0.734 / 21/143 | 5/188 / 0.558 / 54/143 |
| 43 | 6/188 / 0.675 / 34/143 | 0/188 / **0.013 / 141/143** |
| 44 | 4/188 / 0.645 / 38/143 | 1/188 / 0.364 / 85/143 |

- **只加入 BUS-BRA 時，WeVisOne 仍然領先。** 誤報率相近時（WeVisOne raw 8.5% vs YOLO 校準 5.1%），Dice 為 0.734 vs 0.654，AUROC 0.969 vs 0.927。YOLO 的進步幅度比較大：UCLM 測試 Dice 由 0.506 升到 0.654，BUS_UC 由 0.502 升到 0.750。
- **加入 UCLM 訓練病人後，YOLO 追平甚至超過 WeVisOne。**
  - 比較 YOLO 校準與 WeVisOne raw：FPR 2.3% vs 4.4%，Dice 0.688 vs 0.685。YOLO 誤報較少，Dice 相同。
  - YOLO 0.25 的 Dice 0.768 是所有設定中最高，FPR 8.9%。
  - 所以 WeVisOne 的優勢主要在**沒有目標醫院資料**的跨資料集情境。
- **WeVisOne 的閘門在這個設定下失效。** 它的 AUROC 仍是最高（0.967），raw 輸出也正常，但閘門把大部分病灶刪掉，seed 43 甚至 141/143 張全部刪掉。
  - 原因：閘門取驗證集正常影像的**最高分**當門檻。合併後的驗證集多了 UCLM 驗證病人的大量正常影像，只要其中一張分數特別高，門檻就被推到病灶也過不了的位置。
  - 期中版（只有 seed 42）把這個現象解讀成「模型過度保守」，現在 3 個 seed 看來主要是閘門的問題。raw 的零重疊也從 13.3% 增加到 21.4%，所以模型本身也確實變得較保守，只是程度小很多。
  - 這也說明「驗證集正常影像最高分」這種閘門規則不穩定，正常影像越多越容易被單一離群值主導。
- **從未用於訓練的 BUS_UC**：兩種多來源設定下，WeVisOne 都比 YOLO 校準高 0.08–0.13（0.876 vs 0.750、0.872 vs 0.790）。

## 17. nnU-Net：只用 BUS-BRA 訓練（CMT-BUSNet 的設定）

依 CMT-BUSNet 的跨資料集設定，nnU-Net v2 2d 只用 BUS-BRA 訓練（Dataset502，raw 輸出）。BUS-BRA 沒有正常影像，所以無法校準閘門。

| 測試資料 | 影像數 | 正常 | FPR | 病灶 Dice | 零重疊 | 影像層級 F1 |
|---|---:|---:|---:|---:|---:|---:|
| BUS-BRA 驗證（內部） | 195 | 0 | – | 0.912 | 0.0% | 1.000 |
| BUS-BRA 測試（內部） | 374 | 0 | – | 0.892 | 0.5% | 0.996 |
| BUSI 未清理病灶 647 張（外部） | 647 | 0 | – | **0.635** | 7.0% | 0.941 |
| UCLM 全部（外部） | 679 | 419 | **99.8%** | 0.534 | 3.1% | 0.537 |

- BUSI 外部 Dice 0.635，高於 CMT-BUSNet 報告的 nnU-Net 0.558，量級相近。差異可能來自前處理、評分方式（per-image vs pooled）或 BUSI 版本。
- 只用沒有正常影像的資料訓練，nnU-Net 幾乎對每張 UCLM 正常影像都會輸出前景（418/419）。如果只報告病灶 Dice，這個問題完全看不到。
- 在 BUS-BRA 測試上，它的 Dice 0.892 高於 BUSI + BUS-BRA 多來源的 WeVisOne（0.867）與 YOLO（0.863）。

## 17b. 2026-11-19 補充實驗（公平性與訓練設定）

完整數字見 [REPORT.md](REPORT.md)（第 1、5b、5e、6 節）。配對 bootstrap 為病人群集、5,000 次，p 值經 Holm 校正。

**YOLO 調參對等性**（uclm:test，WeVisOne gate − YOLO val-cal 的病灶 Dice）
- 對 YOLO26x-seg：+0.186 [+0.098, +0.300]，Holm p = 0.0078。
- 對 YOLO26m + 超音波強增強（gamma／斑點雜訊／模糊／解析度下降，`us_aug.py`）：+0.106 [+0.025, +0.201]，Holm p = 0.18（校正後不顯著）；uclm:all 為 +0.118，Holm p = 0.0078。
- 增強讓 YOLO 進步，BUSI-only 的外部優勢點估計仍在（uclm:test 校正後不顯著）；YOLO26x 沒有比 26m 好。

**nnU-Net 補到 3 seeds**：raw 的 UCLM test FPR 約 74%，val 校準 gate 後漏判約 85%，結論不變。

**MedSAM 微調 mask decoder**（4.1M 參數，同 368 張 BUSI train）：GT 框下與 WeVisOne decoder 相當（uclm:all 0.917 vs 0.908；busi:test 0.925 vs 0.919），YOLO 框下也相當（uclm:test 0.505 vs 0.513）。WeVisOne 的優勢在偵測，不在給定框後的 mask 品質。

**較長訓練**（LoRA + AdamW，cosine 依總步數拉長；與 230 步比）
- 460 步：FPR 與 Dice 皆無顯著差異。
- 690 步：uclm:test FPR −3.7pp（Holm p = 0.045），Dice 無差異；BUS_UC Dice −0.022（Holm p = 0.0078）。
- loss 仍在下降，但病灶 Dice 沒有提升；230 步大致足夠。

**LoKr（PEFT LoKr r16，1.2M 參數，約 LoRA 的 1/28）+ AdamW**：起始 LR 只用 BUSI val 從 1e-4／3e-4／1e-3 選出 1e-3。與 LoRA 比，uclm:test Dice −0.018（Holm 後不顯著）、FPR +9.0pp（Holm p = 0.0054），且 seed 間 FPR 變異大。

**LoKr + Automagic3 + constant（起始 LR 1e-4）**：Dice 與 LoRA 相當（uclm:test 0.711），但 FPR 大幅升高：uclm:test +18.3pp [+15.1, +21.6]、uclm:all +15.7pp（皆 Holm p = 0.0054），seed 間 33.7 ± 27.9%；BUS_UC Dice −0.011（Holm p = 0.0078）。Automagic3 取自 ostris/ai-toolkit（commit `cfdc903`，MIT），未修改，放在 `scripts/third_party/`。

**其他新增**
- 依良惡性與病灶大小分層：[STRATIFIED.md](STRATIFIED.md)。
- WeVisOne 定位 → YOLO 畫 mask 的混合：[HYBRID_WLOC_YSEG.md](HYBRID_WLOC_YSEG.md)。比 YOLO 單獨好（uclm:test +0.190），但不如 WeVisOne 單獨。
- 規則挑選的定性比較圖：[uclm:test](fig_vlm_vs_yolo_uclm_test.png)、[busi:test](fig_vlm_vs_yolo_busi_test.png)。
- 訓練 loss 與 LR 曲線：[baseline](fig_training_lr_baseline.png)、[strong-aug](fig_training_lr_aug.png)、[多來源](fig_training_lr_ms_bra_uclm.png)。
- 推論成本：`cost_*.json`。WeVisOne 延遲是在 GPU 有其他工作時量的，偏保守，之後重測。

## 17c. 2026-11-20 補充：ViT 微調、門檻規則與 WeVisOne 框 + MedSAM

**ViT 微調**（其餘設定同原主方法：LLM LoRA r16、decoder 全部、AdamW、230 步、3 seeds）
- `--vit_lora`：ViT 每個 block 的 attn qkv/proj 與 MLP 也加 LoRA，分割 loss 不再 detach。uclm:test FPR −8.3pp [−12.8, −4.5]（Holm p = 0.0054），但漏判 17.2%（原 11.0%），Dice −0.018（不顯著），BrEaST Dice 0.621。整體變保守，AUROC 不變。
- `--vit_full`：整個 ViT（0.415B）全量訓練，lr 1e-5，以 fp32 master 權重更新；峰值 VRAM 29.2 GB，RTX 4090 放不下，在 Colab G4（RTX PRO 6000 96 GB）訓練，notebook 見 `scripts/colab/`。

**門檻規則**（[GATE_RULES.md](GATE_RULES.md)；只用快取分數，不重新推論）：max、q90、q80、Youden，全部只用各 run 自己的 BUSI val 擬合。
- 原主方法對規則不敏感（uclm:test Dice 0.708–0.716）；YOLO 很敏感（0.506–0.568，FPR 10–44%）。
- ViT 全量 fine-tune 的 s42、s44 各有一張 val 正常影像分數極高（3.9、4.0），max 規則使 uclm:test 漏判 27–30%、Dice 0.61–0.63；q90 下三個 seed 為 0.769 / 0.824 / 0.738，漏判 5.6–12.6%。

**q90 下的配對 bootstrap**（[GATE_Q90_BOOTSTRAP.md](GATE_Q90_BOOTSTRAP.md)；Holm 對表中 30 個 p 值）

| 比較（A − B） | 資料集 | Δ 病灶 Dice [95% CI] | Holm p | ΔFPR pp [95% CI] |
|---|---|---:|---:|---:|
| 全量 ViT q90 − LLM LoRA q90 | uclm:test | +0.065 [+0.025, +0.100] | 0.029 | −0.5 [−5.6, +4.1] |
| | uclm:all | +0.078 [+0.051, +0.107] | 0.006 | +1.5 [−1.9, +4.8] |
| | busuc:all | +0.010 [+0.003, +0.017] | 0.042 | – |
| | busbra:test | +0.079 [+0.059, +0.100] | 0.006 | – |
| | breast:all | −0.017 [−0.041, +0.004] | 1 | +8.3 [0.0, +33.3] |
| 全量 ViT q90 − LLM LoRA max（原主方法） | uclm:test | +0.069 [+0.029, +0.104] | 0.020 | +0.9 [−4.1, +5.7] |
| | uclm:all | +0.081 [+0.053, +0.110] | 0.006 | +3.0 [−0.2, +6.2] |
| BUSI+BRA 全量 ViT q90 − BUSI+BRA LLM LoRA q90 | uclm:all | +0.065 [+0.033, +0.091] | 0.029 | +2.7 [−0.2, +5.3] |
| | busuc:all | +0.029 [+0.020, +0.038] | 0.006 | – |
| | busbra:test | +0.019 [+0.007, +0.031] | 0.035 | – |

BUSI+BRA + 全量 ViT（q90）：uclm:test FPR 9.9%、Dice 0.771、BUS_UC 0.905（目前所有設定最高）、BUS-BRA test 0.886。

**WeVisOne 框 + 門檻 → 微調 MedSAM 畫 mask**（[WEVIS_MEDSAM.md](WEVIS_MEDSAM.md)；原主方法 3 seeds）：五個外部資料集都比 WeVisOne 自己的 decoder 低 0.008–0.024（Holm p ≤ 0.0024），BUSI test 打平；仍比 YOLO 高 0.12–0.42。外部優勢來自偵測，不需要外接 MedSAM。

**圖**（`scripts/fig_report.py`）：[主要結果](fig_report_main.png)、[配對比較](fig_report_forest.png)、[門檻規則](fig_report_gate.png)、[誤報 vs 漏判](fig_report_tradeoff.png)、[訓練變體](fig_report_variants.png)、[decoder](fig_report_decoder.png)。

## 18. 對審稿意見的逐點回覆

**意見 1：語言介面的貢獻不清楚，需要在相同框上比較其他框提示模型，並用不同來源的框跑同一個 decoder。**

- 已完成（第 7 節）：
  - 在相同 GT 框上比較 MedSAM 與 WeVisOne decoder。
  - 在相同的 YOLO 框上跑 MedSAM 與 WeVisOne decoder（後者 3 seeds、2 個操作點）。
- 結果：只要框來自 YOLO，兩種 decoder 的結果都與 YOLO 本身差不多（UCLM 0.355 / 0.384 vs 0.380）。框與有無病灶判斷是外部差距的重要來源；混合與 oracle 實驗不足以證明 decoder 完全沒有貢獻，共同命中的配對比較見第 12 節。

**意見 2：拆解端到端失敗（框偏移／沒有框／格式錯誤），報告框的 IoU 以及使用真實偵測器框的結果。**

- 已完成（第 6、7 節）：所有資料集與 seed 的格式錯誤都是 0。
- 外部失敗主要是 off 與 none 兩類；hit 類的 Dice 為 0.88–0.91。
- 已報告框的 recall/precision@0.5、實例數錯誤率，以及用真實 YOLO 框驅動 WeVisOne decoder 的結果。

**意見 3：多 seed 的外部比較、相同切分的 nnU-Net，以及在相同誤報率下的病灶表現。**

- 已完成：WeVisOne 與 YOLO 各 3 seeds；nnU-Net v2 使用同一份 `splits_final.json`。
- 已完成：FPR ≤ 5/10/15% 下的病灶 Dice 與零重疊、完整操作曲線、病人層級配對 bootstrap（第 4–5 節）。
- 新增：
  - BUSI 分組 5 折交叉驗證，正常影像 72 張（第 14 節）。
  - 影像層級 F1（第 12 節）。
  - 只用 BUS-BRA 訓練的 nnU-Net（第 17 節）。
  - 多來源訓練，WeVisOne 與 YOLO 各 3 seeds（第 16 節）。
- nnU-Net 仍只有 1 次訓練，這點列為限制。

**意見 4：明確說明資料獨立性與閾值選擇；看過 UCLM 才決定的提示詞或閾值屬於探索性結果，需要用未見過的世代確認。**

- 所有閘門閾值只由驗證集的正常影像決定。第 5 節的 matched-FPR 閾值是在測試集上掃出的，已標示為分析用途。
- 「+None」提示詞已標為探索性。我們在未參與提示詞設計的 BUS-BRA、BrEaST 與 seeds 43/44 上檢查，結果**沒有重現**（第 9 節）。
- 強增強與合成干擾的參數都在看到結果前固定。與訓練增強重疊的干擾類別已分開標示（第 10–11 節）。
- 資料獨立性：已做近似重複篩查（第 1 節）。UCLM 測試病人與 BUS_UC 在任何訓練或選模型過程中都沒有使用，包括多來源實驗。

**意見 5：不要寫「0% miss」；統一指標，報告病灶 Dice、零重疊率、正常誤報率，並附 k/N。**

- 已修正（第 2 節）。所有表格都附 k/N，空預測與零重疊分開報告。

**預訓練曝光（上游重疊搜尋、多世代重現、時間證據）**

- 多世代重現：已在 UCLM、BUS-BRA、BrEaST 與 BUS_UC 比較零樣本 WeVisOne、BUSI 微調 WeVisOne 與 nnU-Net（第 4、8 節）。
- 新增記憶測試（第 13 節）：輕微幾何變換後，BUS_UC 的下降不比其他資料集大，沒有記憶的跡象；但檢定力有限。
- 上游重疊搜尋：WeVisOne 沒有公開訓練資料清單，無法執行。
- 時間證據：沒有取得在模型發布日期之後才公開的乳房超音波資料，無法執行。
- 上游重疊搜尋與時間證據兩點仍列為主要限制。

## 19. 限制

- **預訓練曝光未知**：無法排除 WeVisOne 與 MedSAM 在預訓練時看過 BUSI 等公開資料。記憶測試沒有找到證據，但不能證明沒有看過。MedSAM 的訓練資料涵蓋公開超音波資料，很可能包含 BUSI，因此它在 BUSI 上的 GT 框結果偏樂觀。
- **BUSI 沒有病人 ID**：只能用勘誤表與像素重複群組分組，可能仍有同一病人的影像跨分區。
- **正常影像很少**：
  - BUSI 測試只有 10 張正常影像，BrEaST 只有 4 張，這兩個資料集的誤報率只能參考。
  - 5 折交叉驗證把 BUSI 正常影像增加到 72 張，但信賴區間仍寬。
  - UCLM 的 419 張是主要證據。
- **閘門規則不穩定**：閘門取驗證集正常影像的最高分。
  - BUSI 驗證集只有 13 張正常影像，閾值跳動大（少量資料實驗）。
  - 多來源合併驗證集的正常影像多，單一離群值就能把閾值推到刪掉幾乎所有病灶（第 16 節）。
  - 分位數規則較穩定（第 17c 節），但 q90 是在看到 max 規則讓 ViT 全量 fine-tune 失敗後才採用，屬事後選擇；原主方法的所有結論仍使用 max，q90 結果以敏感度分析並列，需在獨立資料上確認。全量 ViT 的 q90 實際等同不套門檻，所以它看起來「穩定」是因為沒有濾掉任何預測。
- **誤報率是影像層級**：只要正常影像有任一前景像素就算誤報，沒有考慮面積或信心。
- **seed 數不一致**：
  - 少量資料目標為每個比例 3 seeds，目前通過完整檢查 9/9；多來源已有 3 seeds；交叉驗證每折仍只有 1 個 seed。
  - nnU-Net 只有 1 次訓練。
- **nnU-Net 沒有專門的「有無病灶」分數**：閘門使用最大前景機率，可能低估 nnU-Net 在相同誤報率下的表現。
- **YOLO 圖示捷徑**：UCLM 影像右下角有掃描儀身體標記。我們報告了移除圖示區域偵測後的數字，但沒有遮蔽輸入影像重新評估。
- **合成干擾不等於真實外部資料**，且視野縮小與扇形探頭兩類與強增強部分重疊（第 11 節）。
- **BUS_UC** 有 2 張影像與遮罩尺寸不符（第 1 節）。它的難度明顯較低，不應當作外部驗證的主要證據。

## 20. 檔案

| 檔案 | 內容 |
|---|---|
| [REPORT.md](REPORT.md) / [report.json](report.json) | 自動產生的完整數據表：所有模型、資料集與操作點，含強增強、混合、交叉驗證、少量資料、多來源、Yu 2026 重現、壓力測試、bootstrap |
| [SUMMARY.md](SUMMARY.md) | 區分固定門檻推論與測試集操作曲線的主要統計結論 |
| [STRICT_F1.md](STRICT_F1.md) / [strict_f1.json](strict_f1.json) | IoU 0.25／0.50 的嚴格影像級定位 F1 |
| [COMMON_HITS.md](COMMON_HITS.md) / [common_hits.json](common_hits.json) | 同 seed 共同命中配對 Dice 與四組影像 ID |
| [low_data_status.json](low_data_status.json) | 9 個少量資料 run 的完整性檢查 |
| [F1.md](F1.md) / [f1.json](f1.json) | 影像層級 F1，含每個 seed 的 TP/FP/FN |
| [MEMO.md](MEMO.md) / [memo.json](memo.json) | 記憶測試的逐變換結果 |
| [NNUNET502.md](NNUNET502.md) / [nnunet502.json](nnunet502.json) | 只用 BUS-BRA 訓練的 nnU-Net |
| [FAILURES.md](FAILURES.md) / [failures.json](failures.json) | 失敗分解完整表與逐張分類 |
| [PROMPT_ZEROSHOT.md](PROMPT_ZEROSHOT.md) / [prompt_zeroshot.json](prompt_zeroshot.json) | 零樣本、原提示與 +None 提示的 3-seed 比較 |
| [prompt_none_s42_COMPARE.md](prompt_none_s42_COMPARE.md) | seed 42 的逐張配對翻轉分析 |
| [fig_operating_uclm.png](fig_operating_uclm.png) | UCLM 操作曲線 |
| [GATE_RULES.md](GATE_RULES.md) / [gate_rules.json](gate_rules.json) | 四種門檻規則 × 各組別 × 每個 seed |
| [GATE_Q90_BOOTSTRAP.md](GATE_Q90_BOOTSTRAP.md) / [gate_q90_bootstrap.json](gate_q90_bootstrap.json) | q90 門檻下全量 ViT 的配對 bootstrap |
| [WEVIS_MEDSAM.md](WEVIS_MEDSAM.md) / [wevis_medsam.json](wevis_medsam.json) | WeVisOne 框 + 門檻 → 微調 MedSAM |
| [fig_report.json](fig_report.json) / `fig_report_*.png` | 摘要 PDF 的圖與所有繪圖數字 |
| [WeVisOne_實驗報告.pdf](WeVisOne_實驗報告.pdf) | 8 頁圖表摘要 |
| [scripts/](scripts/) | 所有資料載入、訓練、評估與分析程式 |

重現環境：Windows、RTX 4090、Python 3.10、torch 2.11、transformers 5.12、ultralytics 8.4.212、nnunetv2。

```
python scripts/download_extra.py        # BUS-BRA、BUS_UC（含 md5/sha256 檢查）；BUS-UCLM 用 download_uclm.py；BrEaST 需自 TCIA 下載
python scripts/nnunet_prep.py --ids 501 # nnU-Net 原始資料與 splits_final.json
powershell -File scripts/queue_master.ps1  # 依序執行全部訓練與評估（可中斷重跑，已完成的步驟會跳過）
python scripts/analyze.py && python scripts/failure_analysis.py && python scripts/prompt_zeroshot_table.py && python scripts/fig_operating.py
python scripts/f1_table.py && python scripts/memo_probe.py && python scripts/nnunet502_table.py
```

影像、模型權重、機率圖與逐張預測遮罩都沒有上傳。資料請自行從原始來源下載。

少量資料補跑與完整性檢查：`powershell -File scripts/queue_master.ps1 -LowDataOnly`；`python scripts/low_data_status.py`。

`scripts/` 是原始訓練工作區的程式快照。重現時使用 `<workspace>/scripts/`，並將本 repo 放在 `<workspace>/Medical-image-NTUT/`、模型程式放在 `<workspace>/WeVisOne-VL/`；資料、runs 與外部資料路徑沿用程式設定。不要直接在本報告子目錄執行訓練指令。
