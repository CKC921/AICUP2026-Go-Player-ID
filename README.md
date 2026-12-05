# AI CUP 2026 圍棋棋力與風格預測競賽：競賽一（從圍棋棋譜集辨識玩家）

TEAM_12188（陳喬鍇）的參賽程式碼。最終提交檔 `submission_player_TD_C28.csv`：Public 0.8755（第 19 名）、Private 0.8910901（第 17 名）。

方法、消融與分析請看競賽報告；完整的實驗紀錄（每個方向的做法、事先寫定的採用條件與結果）在 [`EXPERIMENTS.md`](EXPERIMENTS.md)。

> 本 repo 是比賽期間實際使用的工作目錄整理而成，保留了所有實驗腳本（包含沒有採用的方向與競賽二的程式），方便對照實驗紀錄。重現最終提交檔只需要下面「重現流程」列出的腳本。本隊使用 Claude Code（Anthropic，Claude Opus 5.5）生成與修改大部分實作程式碼；實驗規則、研究方向的取捨與每次上傳的版本由本隊決定，詳見報告的「捌、使用的外部資源與參考文獻」。

## 方法摘要

test2（每題 1/2/3/5 盤、候選 600 人 × 10 盤）的分數：

```
S = 指紋(h20i:1, p5i:2, mi:4) + 20·ArcFace 序列模型 + 0.8·KataGo 等級相容度
    + 32·cos( [13 個 HL 模型串接] ⊕ √0.1·[對手辨識推得的目標等級機率] )
→ 候選池內 CSLS（k=10, α=0.5）→ 前 5 名
```

原測試集（每題 5–20 盤、候選 400 人 × 100 盤，全部執黑）：指紋（h20i:1, p5i:2, mi:12）+ 32·HL64。

| 元件 | 說明 | 主要程式 |
|---|---|---|
| 讓子棋修正 | HD≥2 的棋譜補讓子石、對調黑白（官方 Q&A Q13） | `go_fix.py` |
| 開局指紋 | 前 20 手熱度圖、前 1–5 手序列、菱形局部棋形，idf 加權，黑白分開比對 | `player_fp2.py` |
| ArcFace 序列模型 | 前 128 手的 Transformer（4 層、d256），ArcFace（s=30, m=0.3），5 個 seed（A3 A4 A6 A7 A8） | `go_seq.py`、`emb_train.py`、`emb_ens.py` |
| KataGo 等級相容度 | Human SL 10 種等級設定的每手 log 機率 → 43 維特徵 → logistic regression 校正 → 等級分布 | `kg_rank.py`、`d_final_mixed.py` |
| HL 模型（核心） | 凍結 KataGo Human SL 主幹 trunkfinal，每手取全盤平均 + 落子點向量（768 維）→ 注意力 head → 128 維，ArcFace（s=30, m=0.2）訓練 | `kg_trunk.py`、`kg_trunk_both.py`、`trunk_head_fast.py` |
| 對手辨識等級 | 用 HL 認出對手是哪位訓練玩家 → 對手已知等級 → 依讓子/執色的等級關係矩陣 → 目標等級機率 | `b12_embed.py`、`c21_build.py` |
| 模型組合 | 各模型向量 L2 正規化後串接、除以 √k | `ens_concat.py` |
| 模擬評估 | 黑白混合 holdout 模擬 test2，依玩家兩半交叉驗證挑權重 | `trunk_eval.py`、`trunk_mixed_check.py` |
| 產生提交檔 | 組合各家族分數、CSLS、輸出前 5 名、格式檢查 | `hl_submit.py`、`orig_hl_submit.py`、`validate_submission.py` |

## 環境

- Windows 11 + WSL2 Ubuntu 22.04；NVIDIA RTX 5070 12 GB（sm_120）；RAM 32 GB（WSL 約 15 GB）
- Python 3.10.12

```bash
python3 -m venv .venv && source .venv/bin/activate
# RTX 50 系列（sm_120）需要 CUDA 12.8 版 PyTorch；其他顯示卡可用對應版本
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python check_setup.py        # 檢查 GPU、訓練資料、測試檔、SGF 重播（官方教學附的檢查程式，也會檢查競賽二的測試檔；只有競賽一資料時，競賽二那兩項顯示缺檔可以忽略）
```

## 資料與外部模型（不包含在 repo 中）

1. **官方資料**：依主辦單位規定下載，放成
   - `training/`：10 個等級的訓練 CSV（v1.1）
   - `tests/`：`player_identification_test_{public,private}.csv`、`player_identification_candidates_{public,private}.csv`、`player_identification_test2_{public,private}.csv`、`player_identification_candidates2_{public,private}.csv`；另外 `rank_prediction_test_{public,private}.csv`（競賽二）只有 `check_setup.py` 和第 1 步的 `rank_v2.py` 會讀到，見第 1 步說明
2. **KataGo 原始碼**（MIT）：
   ```bash
   git clone https://github.com/lightvector/KataGo external/KataGo
   (cd external/KataGo && git checkout d91ea855)
   ```
3. **KataGo Human SL 權重**（KataGo Neural Network License）：下載
   `https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt`
   到 `external/models/`，再執行 `python tools/make_clean_ckpt.py`，產生程式使用的 `external/models/b18c384nbt-humanv0.clean.ckpt`（只保留 config 與權重，讓 `torch.load(weights_only=True)` 可以讀）。`external/models/b18c384nbt-humanv0.config.json` 已附在 repo 中。

`rank-packed/` 已附上比賽時使用的玩家與棋局抽樣清單（holdout 玩家、驗證玩家、第 1–8 批 HL 訓練棋局、黑白混合 holdout），重現時會抽到相同的棋局。`rank-packed/meta.csv`（每盤棋的索引）由第 1 步產生。

## 重現流程（競賽一最終提交檔 TD_C28）

> 這份流程依比賽期間的執行腳本（`gpu_q*.sh`、`cpu_relay*.sh`、`run_*.sh`）與 EXPERIMENTS.md 整理，指令與參數和當時相同，但尚未在全新環境從頭完整重跑一次。若某一步找不到輸入檔，請先查 EXPERIMENTS.md 該步驟的紀錄。

以下指令都在 repo 根目錄、啟用 `.venv` 後執行。括號內是 RTX 5070 上的大約時間。所有中間檔寫在 `logs/`、`runs-emb/`、`runs-trunk/`、`seq-data/`。

### 1. 資料索引與玩家切分

```bash
python pack_rank_features.py      # rank-packed/meta.csv、val_players.txt（每等級 10% 驗證玩家，seed 42）
# CNN 等級模型（官方教學的 baseline 架構）：ArcFace 評估與模擬評估會用到 runs/E4_hd/ 的輸出
python rank_v2.py --tag E4_hd --frac 0.25 --color persp --sched cosine --ls 0.2 --hd   # → runs/E4_hd/val_logp.npy
python rank_games_cpu.py E4_hd test2                                                  # → runs/E4_hd/test2_game_logp.npz
```
`rank_v2.py` 訓練時就會寫出 `runs/E4_hd/best.pth` 與 `val_logp.npy`，訓練結束後才去讀競賽二的測試檔產生 `submission_rank.csv`。沒有競賽二資料時，最後這一步會報錯，但競賽一需要的檔案已經寫好，可以直接往下做。

holdout 玩家（每等級 40 人，不參與任何神經網路的訓練；唯一例外是第 3 步最終提交用的 KataGo 等級校正模型，`d_final_mixed.py` 會另外加入 holdout 的 6,000 盤）與模擬用的黑白混合 holdout 清單已在 `rank-packed/`（`kg_holdout_players.txt`、`kg_holdout_mixed_games.csv`）。

### 2. ArcFace 著手序列模型（每個約 80 分）

```bash
python go_seq.py                                   # seq-data/train_seq.npz（前 128 手）
for t in "A3 1" "A4 2" "A6 4" "A7 5" "A8 6"; do set -- $t    # tag、seed
  python emb_train.py --tag $1 --device cuda --epochs 30 --seed $2 --clip 1.0 --lr 7e-4 --margin-warmup 3
done
for t in A3 A4 A6 A7 A8; do python emb_eval.py $t; done   # 各模型的驗證與 test2 embedding → runs-emb/<tag>/
python emb_ens.py A3 A4 A6 A7 A8                   # runs-emb/ENS_A3_A4_A6_A7_A8/test2_emb.npz
```

### 3. KataGo Human SL 等級 log 機率（GPU 約 4–5 小時）

```bash
python kg_rank.py train8k          # 校正模型用的訓練玩家 8,000 盤
python kg_rank.py holdout          # holdout 玩家棋局
python kg_rank.py holdout_ext      # holdout 玩家的其他棋局
python kg_rank.py holdout_mixed    # 黑白混合 holdout（模擬評估用）
python kg_rank.py test2pools       # test2 兩池的候選與查詢棋局
python d_final_mixed.py            # 校正模型 → logs/kg_test2pools_logp.npz
```

### 4. KataGo 主幹特徵（全域 + 落子點；GPU 每批約 70 分）

```bash
TRUNK_LOCAL=1 python kg_trunk.py trainpl           # 第 1 批（7,607 人 × 6 盤）
TRUNK_LOCAL=1 python kg_trunk.py trainpl2          # 第 2 批
for n in 3 4 5; do TRUNK_LOCAL=1 python kg_trunk.py trainpl$n; done
for n in 6 7; do python kg_trunk_both.py trainpl$n; done   # 一次前向同時抽兩種向量
TRUNK_LOCAL=1 python kg_trunk.py holdout_mixed     # 黑白混合 holdout
TRUNK_LOCAL=1 python kg_trunk.py test2pools        # test2 兩池
TRUNK_LOCAL=1 python kg_trunk.py origsim_moves     # 原測試集型模擬
TRUNK_LOCAL=1 python kg_trunk.py origtest_moves    # 原測試集
TRUNK_LOCAL=1 python kg_trunk.py holdout_opp_moves # holdout 對手方
python kg_trunk_both.py train8k_opp                # 訓練 8,000 盤對手方（等級關係矩陣用）
python kg_trunk_both.py c14_opp                    # 混合 holdout 新棋局與 test2 的對手方
```
落子點每手向量約 15 GB，訓練時的暫存陣列另需約 16 GB 磁碟。

### 5. HL 注意力 head（`trunk_head_fast.py`）

```bash
H="attn --device cuda --memmap --d 256"
# 9 個 96 手模型（四批）：C10e = seed 0，HL96s1–s8 = seed 1–8
TRUNK_LOCAL=1 TRUNK_MAXSETS=4 python trunk_head_fast.py $H --cap 96 --moves 96 --seed 0 --tag C10e
for s in 1 2 3 4 5 6 7 8; do TRUNK_LOCAL=1 TRUNK_MAXSETS=4 python trunk_head_fast.py $H --cap 96 --moves 96 --seed $s --tag HL96s$s; done
# 128 手模型
TRUNK_LOCAL=1 TRUNK_MAXSETS=4 python trunk_head_fast.py $H --cap 128 --moves 128 --seed 0 --tag HL128
TRUNK_LOCAL=1 TRUNK_MAXSETS=4 python trunk_head_fast.py $H --cap 128 --moves 128 --seed 1 --tag HL128s1
TRUNK_LOCAL=1 TRUNK_MAXSETS=5 python trunk_head_fast.py $H --cap 128 --moves 128 --seed 0 --epochs 30 --tag HL128x5
TRUNK_LOCAL=1 TRUNK_MAXSETS=5 python trunk_head_fast.py $H --cap 96  --moves 96  --seed 0 --epochs 30 --tag HL96x5
# 對手辨識用的 7 個 64 手模型（HLALL）
for t in "5 0 HL5" "5 1 HL5s1" "5 2 HL5s2" "6 0 HL6" "7 0 HL7" "7 1 HL7s1" "7 2 HL7s2"; do set -- $t
  TRUNK_LOCAL=1 TRUNK_MAXSETS=$1 python trunk_head_fast.py $H --cap 64 --moves 64 --seed $2 --tag $3; done
# 原測試集模擬（第 8 步 orig_eval3.py）的對照組 H2d64：只用全域主幹向量（四批、64 手）
TRUNK_MAXSETS=4 python trunk_head.py attn --tag H2d64_256 --device cuda --memmap --cap 64 --moves 64 --d 256
# 原測試集用的 HL64（四批、64 手）
TRUNK_LOCAL=1 TRUNK_MAXSETS=4 python trunk_head_fast.py $H --cap 64 --moves 64 --seed 0 --tag HL64
```
每個模型輸出 `runs-trunk/<tag>_best.pth`、`logs/trunk_head_<tag>_hm.npz`（混合 holdout）、`logs/trunk_head_<tag>_t2.npz`（test2）。主要超參數：AdamW lr 1e-3、weight decay 0.01、OneCycle、batch 512、ArcFace s=30 m=0.2（前 5 epoch margin 暖身）、預設 60 epoch；每個 epoch 用 10% 驗證玩家的留一最近鄰準確率挑最佳模型。

### 6. 對手辨識等級證據與最終組合

```bash
TRUNK_LOCAL=1 python b12_embed.py trainref hm_o t2_o train8k_o      # HLALL 嵌入（訓練玩家原型、各組對手方）
python ens_concat.py C28 C10e HL96s1 HL96s2 HL96s3 HL96s4 HL96s5 HL96s6 HL96s7 HL96s8 HL128 HL128s1 HL128x5 HL96x5
C20_BASE=C28 python c21_build.py        # 串接 √0.1·等級機率 → logs/trunk_head_C20C28b0.1_{hm,t2}.npz
```

### 7. 模擬評估（挑權重）

```bash
TRUNK_EVAL_KG=1 TRUNK_EVAL_WT=0,4,8,12,16,24,32 TRUNK_EVAL_WR=0.4,0.8,1.2,1.6,2.4 \
TRUNK_EVAL_OUT=logs/trunk_eval_C20C28b0.1_wide.json \
python trunk_eval.py C20C28b0.1=logs/trunk_head_C20C28b0.1_hm.npz
```
黑白混合模擬、依玩家兩半交叉驗證（5 次）；C28 為 0.8373，全體最佳 w_r = 0.8、w_t = 32。

### 8. 產生提交檔

```bash
python orig_eval3.py                     # 原測試集型模擬 → logs/orig_eval3.json（挑出 HL64 權重 32）
python orig_hl_submit.py                 # 原測試集列（指紋 + HL64×32）→ submission_player_TD_HL64WO.csv
HL_ORIG_SRC=submission_player_TD_HL64WO.csv python hl_submit.py \
  logs/trunk_head_C20C28b0.1_t2.npz logs/trunk_eval_C20C28b0.1_wide.json C20C28b0.1 submission_player_TD_C28.csv
python validate_submission.py player submission_player_TD_C28.csv
```
`orig_hl_submit.py` 寫出提交檔並通過格式檢查後，最後會拿兩份比賽期間的歷史提交檔（`submission_player_TD_HL64W.csv`、`best_backup/submission_player_TD_ORIG.csv`，不在 repo 中）比較第一名變動比例；沒有這兩份檔案時這段會報錯，可以忽略，提交檔已經寫好。

`hl_submit.py` 會依評估檔的最佳權重組出 test2 設定 `h20i:1,p5i:2,mi:4,r5:0.8,e:20,u:32`，原測試集列從 `HL_ORIG_SRC` 取。

## 重要模組的輸入與輸出

| 程式 | 輸入 | 輸出 |
|---|---|---|
| `go_fix.py` | 原始 SGF 字串 | 修正後的 SGF／（讓子石、著手序列） |
| `player_fp2.py` | 棋局清單、設定字串（例 `h20i:1,p5i:2,mi:4,r5:0.8,e:20,u:32`） | 每題候選人分數矩陣、提交檔 |
| `kg_rank.py <組>` | 棋局 SGF、Human SL 權重 | `logs/kg_<組>.npz`（每盤 10 種等級設定的 log 機率特徵） |
| `kg_trunk.py <組>`（`TRUNK_LOCAL=1`） | 棋局 SGF、Human SL 權重 | `logs/kg_trunk_<組>.npz`（每盤平均）、`logs/trunk_moves_<組>[_loc]/`（每手向量） |
| `trunk_head_fast.py` | 第 1–N 批每手向量 | `runs-trunk/<tag>_best.pth`、`logs/trunk_head_<tag>_{hm,t2}.npz`（每盤 128 維） |
| `ens_concat.py` | 多個 `trunk_head_<tag>_*.npz` | 串接後的 `trunk_head_<名稱>_*.npz` |
| `c21_build.py` | HLALL 對手嵌入、等級關係矩陣 | 串接等級機率後的 `trunk_head_C20<名稱>b0.1_*.npz` |
| `trunk_eval.py` | 混合 holdout 的每盤向量 | `logs/trunk_eval_*.json`（交叉驗證分數、最佳權重） |
| `hl_submit.py` | test2 向量、評估 json、原測試集來源 | 提交檔 CSV + 格式檢查結果 |

## 授權與致謝

- KataGo 原始碼：MIT License；KataGo Human SL 權重：KataGo Neural Network License（https://katagotraining.org/network_license/ ）。本 repo 不重新散布權重。
- `utils.py`、`network.py`、`check_setup.py`、`validate_submission.py`、兩個 notebook 來自主辦單位的官方教學 repo [AILAB-NDHU/AICup-2026-Tutorial](https://github.com/AILAB-NDHU/AICup-2026-Tutorial)，原 README 保留在 `docs/TUTORIAL_README.md`。
