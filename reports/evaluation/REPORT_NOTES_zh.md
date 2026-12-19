# Evaluation 報告撰寫筆記（給組員）

這份筆記整理了在 An Hsu 的 Windows 電腦（RTX 4090）上做過的所有 evaluation 和分析。之後不會再用那台電腦寫報告，
所以所有數字、原因和限制都寫在這裡，改報告時不需要回去查。

- 報告草稿（英文）：[`REPORT.md`](REPORT.md)。這份筆記的段落會標明對應到草稿的哪一節。
- 每個 run 的完整表格和資料夾：[`README.md`](README.md)
- 中文是為了方便閱讀；要放進報告的名稱、數字和句子都用英文。

---

## 0. 一句話結論

- **Public eval：act_v3_only 和 act_v23 都是 50/50，act_v2_base 是 49/50**，三個分不出誰最好。
- **在比較難的情境（A + B + C，80 回合），act_v3_only 和 act_v2_base 並列第一（72/80）**。act_v23、act_v3_ft、act_v2_gw 稍差（66～68）。
- **方塊只要在訓練範圍內分散開來，成功率就掉到 60～90%**，再加上旋轉更低（act_v2_base 32/50）。public eval 只是訓練分布裡很簡單的一小塊。
- **沒有任何模型能夾訓練範圍外的方塊（A′：0/100）**，而且會卡住不跳過，原因很可能是夾取順序固定。
- **影響最大的設定是 action horizon**：20～50 最穩，100（checkpoint 預設值）全部失敗。
- **v3 資料（靠近的擺法 + DART）和 v2+v3 一起訓練，都沒有比 act_v2_base 更會泛化。**
- **這些都是 Windows 的數字。** Linux T4 上同一個模型只有 2/10，所以報告要強調模型之間的比較和趨勢，不要強調絕對成功率。

---

## 1. 時間線（做過的所有事）

| 日期 | 做了什麼 | 結果 / 現在的狀態 |
|---|---|---|
| 12/10 | 合併 upstream 的 rollout 修正（reset 後 re-render 5 次），下載 act_v2_base，試跑 2 回合（horizon 100） | 0/2，所以之後都用 horizon 20 |
| 12/10–11 | v2 五個模型的 public eval（act_v2_base、gw、aux、aug 用 h20，dp_v2_base 用 h8） | **TA 修正前（damping 4），已作廢**，見第 10 節 |
| 12/12 | act_v2_base 的 shift-in / shift-out 測試、h10 測試 | 已作廢，見第 10 節 |
| 12/12 | 建立 HF 私人 dataset `pai26-group6/toyblocks-eval-results-v2`，格式照 v1 的 `toyblocks-eval-results`（leo 上傳的） | 現在共 204 個檔案 |
| 12/14 | TA 寄信修正三個問題（damping、per-episode seeding、re-render），合併後重跑 | act_v2_base 49/50 |
| 12/14 | 寫了 `scripts/record_rollout.py`，錄下模型實際看到的畫面；錄了 ep 0–10 和 ep 39 | 見第 8.1 節 |
| 12/15 | 用修正後的程式重跑 gw（47/50）和 aug（42/50）；大範圍 + 旋轉測試（`diag_wide`） | act_v2_base 32/50 |
| 12/15 | 發現 Windows 98% 但 Linux T4 只有 20%；寫 `docs/env_check/` 給助教 | 原因還不知道，見第 9 節 |
| 12/16–17 | act_v2_base 和 act_v2_gw 的 horizon sweep（100, 50, 30, 10, 5, TE） | 見第 5 節 |
| 12/17–18 | 做 leaderboard ZIP（base、gw、v3_only，都是 h20） | 分數要請組員補，見第 11 節 |
| 12/18 | act_v3_only 和 act_v3_ft 的 public eval | 50/50、46/50 |
| 12/18–19 | 泛化測試 A / A′ / B / C-dim / C-bright，跑了五個模型；重跑並錄影 act_v3_only 的 A、B、C-dim | 見第 6、7、8 節 |
| 12/19 | act_v23 的 public eval 和泛化測試，A 重跑並錄影 | 50/50；A 12 → 13 |

GitHub PR（都在 `chloedeuxpancera/physical-ai26-group6`）：
#2 re-render 修正 + shift eval 檔、#4 合併 TA 修正、#5 damping 10 的 v2 結果 + `record_rollout.py`、
#6 / #8 `docs/env_check`、#10 horizon sweep + v3 + 泛化測試、#11 act_v23 + 這份筆記 + 報告草稿。
leo 的 #3（T4 修正前結果、GR00T）和 #7（T4 修正後 2/10）也已合併。

---

## 2. Evaluation setup（→ REPORT.md §1）

| Item | Value |
|---|---|
| Task | Toy Blocks Collection: put the green, blue and red blocks into the storage box |
| Success criterion | All three blocks inside the storage box within 60 s of simulation time |
| Eval file | `eval/toy_blocks_collection_eval.py` (official public eval, unmodified) |
| Code | Course repo with the TA fix of 2026-12-14 (joint damping 10, per-episode seeding, re-render after reset) |
| Settings | `--seed=42 --num_envs=1 --headless --enable_cameras --policy_action_horizon=20` |
| Hardware / software | RTX 4090, Windows 10, Isaac Sim 5.1, Isaac Lab 0.54.3, LeRobot 0.4.4 |
| Episodes | 50 (public eval), 20 per generalization condition, 10 per horizon setting |

- **Public eval 的範圍**：每個方塊在官方位置 ±3 cm 內，不旋轉；光線強度 2500–8000、色溫 3000–6500 K；箱子固定在 (3.0, 0.8)。
  **這跟 leaderboard 的範圍完全一樣**，唯一的差別是 leaderboard 只用 name form 指令，我們的 eval 兩種各一半（50 回合裡 24 個 name、26 個 color）。
- 方塊名稱對應：green = bridge、blue = cylinder、red = triangle。
- 為什麼 ep 0–10 的位置看起來都差不多：public eval 只允許 ±3 cm，但每回合是獨立抽樣的（例如 ep0 → ep1，藍色 y +3.5 cm，紅色 x +3.3 cm）。

**一定要寫進報告的一點：所有模型看到的 episode 完全一樣（paired evaluation）。**
TA 修正後，每個 episode 的方塊位置、光線和指令只由 seed 和 episode 編號決定。所以在同一個條件下，
每個模型的第 N 回合都是同一個擺法。我們逐回合比對過所有 JSONL，確認完全一致。

> Episodes are seeded per episode index, so every model is evaluated on exactly the same 50 layouts, lighting
> conditions and instructions. This makes the comparison paired: differences come from the policy, not from the
> sampled scenes.

這也表示可以只重跑某一回合（例如 `--record_start 39 --eval_rounds 1` 就是第 39 回合），或從第 21 回合接著補跑。

**TA 修正前（damping 4）的結果全部作廢**，不要放進報告的主表。如果要提，只能當作「修正前的舊數據」（REPORT.md §6）。

---

## 3. 模型和訓練資料（→ REPORT.md §2）

| Model | HF repo @ tag | Training data | Steps | 說明 |
|---|---|---|---|---|
| act_v2_base | `act_v2_base` @ step-300000 | v2 | 300k | ACT baseline |
| act_v2_gw | `act_v2_gw` @ step-300000 | v2 | 300k | grasp-weighted loss：夾取前後的樣本權重較高 |
| act_v2_aug | `act_v2_aug` @ step-300000 | v2 | 300k | image augmentation |
| act_v3_only | `act_v3_only` @ step-300000 | v3 | 300k | 只用 v3 從頭訓練 |
| act_v3_ft | `act_v3_ft` @ step-100000 | v3 | 100k | 從 act_v2_base 開始，用 v3 微調 |
| act_v23 | `act_v23` @ step-400000 | v2 + v3 (`toyblocks-v23`) | 400k | 兩個資料集一起從頭訓練，batch 32 |

所有 ACT 模型每次預測 100 步（`chunk_size=100`）。完整的 commit hash 在 README.md 的 Checkpoints 表。

### 3.1 訓練資料（**之前的筆記這裡寫錯了，已更正**）

| | v2 (`toyblocks-v2`) | v3 (`toyblocks-v3-revised`) |
|---|---|---|
| 回合數 | 420（訓練用 0–401，共 402 個） | 326（訓練用 0–311） |
| 方塊範圍 | x 3.20–3.55, y 0.68–1.00 | **一樣** |
| 旋轉 | yaw ±45° | **一樣** |
| 方塊間距 | 中心至少 8 cm | 外框至少 1 cm（最近的中心距離 3.6 cm） |
| DART noise | 沒有 | 有：執行時加雜訊，但資料集存的是沒雜訊的動作 |
| 錄製 | 12/8 在這台 Windows（RTX 4090）上錄的 | Chris 錄的 |

**更正：** 之前寫「v3 的範圍更大、可以旋轉」是錯的。**v2 本來就涵蓋同樣的範圍和 ±45° 旋轉**
（`datasets/group6/toyblocks-v2-stage_map.json` 裡 420 回合全部是 wide stage）。
v3 真正新增的只有兩點：**方塊可以靠很近**、**DART noise**。

兩個資料集都是同一個 state machine 錄的，所以有三個共同特性，後面的分析都會用到：

1. **夾取順序永遠是 green → blue → red**（`_OBJECT_NAMES`，在
   `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py`）。指令也永遠照這個順序列出物體。
2. **沒有重試**：夾失敗的回合直接丟掉，所以資料裡每次夾取都是一次成功。
3. **難的擺法比較少**：錄 v2 時，大範圍的嘗試只有約 68% 成功（例如 17/25），失敗的都被丟掉了，所以難的擺法在資料裡可能比例偏低。

### 3.2 沒有重跑的模型

act_v2_aux（auxiliary head）、dp_v2_base（Diffusion Policy，step-200000）和 GR00T 在 TA 修正後**都沒有重跑**：

- act_v2_aux：修正前 10/50。它的 config 和權重 key 跟 base 一樣，是當作一般 ACT 讀取的。如果 auxiliary head 在推論時應該有作用，這個結果就不代表它（要問 Chris）。
- dp_v2_base：修正前 0/50。用的是它自己的 horizon 8（checkpoint 的 `n_action_steps=8`）。
- GR00T（groot_v2_base, step-050000）：需要 `flash_attn`，只有 Linux 能裝，所以這台沒跑。leo 在 Brev 的 L4 上跑過（修正前，h16）是 0/10，原因沒查。

---

## 4. 結果一：Public evaluation（50 episodes, horizon 20）（→ REPORT.md §3.1）

| Model | Success | Failed episodes | Name-form instr. (24) | Color-form instr. (26) |
|---|---|---|---|---|
| act_v3_only | **50/50** | — | 24/24 | 26/26 |
| act_v23 | **50/50** | — | 24/24 | 26/26 |
| act_v2_base | 49/50 | 39 | 24/24 | 25/26 |
| act_v2_gw | 47/50 | 1, 16, 32 | 23/24 | 24/26 |
| act_v3_ft | 46/50 | 26, 27, 35, 42 | 24/24 | 22/26 |
| act_v2_aug | 42/50 | 7, 14, 25, 29, 31, 32, 39, 46 | 21/24 | 21/26 |

怎麼解讀：

- 前三名只差 0～1 回合，**這在雜訊範圍內**（見第 7 節），報告不要寫「v3_only 比 v2_base 好」。
- **act_v2_aug 明顯比較差**（42/50），image augmentation 在這個任務上沒有幫助。
- **指令形式：** 排除 aug 後，public eval 的 8 個失敗裡有 7 個是 color form（name 119/120、color 123/130）。
  但泛化測試（A、B、C 的第一次 run）兩種都是 86%（name 155/180、color 189/220），所以**不能說 color form 比較難**。
  leaderboard 只用 name form，所以 name form 那一欄比較接近 leaderboard 的情況。
- 三個 v2 模型沒有任何一回合是三個都失敗的。

---

## 5. 結果二：Action horizon sweep（public eval, episodes 0–9）（→ REPORT.md §3.2）

ACT 每次預測 100 步，horizon 是「執行幾步之後才重新看畫面、重新預測」（rollout 的 `--policy_action_horizon`，會覆寫 checkpoint 的 `n_action_steps`）。
模擬是 60 Hz，所以 horizon 20 ≈ 每 0.33 秒重新規劃一次，horizon 100 ≈ 1.67 秒。
TE = temporal ensembling：每一步都預測，把重疊的預測加權平均。做法是複製一份 checkpoint，只改 `config.json` 的
`n_action_steps=1` 和 `temporal_ensemble_coeff=0.01`，不用重新訓練。

| Horizon | act_v2_base | act_v2_gw |
|---|---|---|
| 100 (checkpoint default) | 0/10 | 0/10 |
| 50 | 10/10 | 10/10 |
| 30 | 10/10 | 10/10 |
| 20 | 10/10 | 9/10 |
| 10 | 9/10 | 9/10 |
| 5 | 5/10 | 9/10 |
| TE (horizon 1) | 9/10 | 10/10 |

h20 那一列是 50 回合 run 的前 10 回合，沒有另外跑。

怎麼解讀：

- **太長不行**：horizon 100 時手臂一次盲目執行 1.67 秒，夾偏了來不及修正，兩個模型都 0/10。
  所以其他所有實驗和 leaderboard ZIP 都用 horizon 20。
- **太短對 base 不好**：horizon 5 時 base 掉到 5/10。可能是前後兩次預測不一致，動作在不同策略之間切換（沒有 temporal ensembling 來平滑）。
  gw 在 horizon 5 還有 9/10，**grasp weighting 可能讓模型對短 horizon 比較穩**，但只有 10 回合，只能說「可能」。
- 修正前（damping 4）act_v2_base 的 h10 是 21/50，比 h20 差很多；修正後 h10 是 9/10。修正前的數字不能用。
- **20～50 都安全**，三者之間分不出高下。TE 沒有比固定 horizon 更好，這跟 ACT 原論文的結論不同，但 10 回合不足以下結論。

報告可用的句子：

> Executing the full 100-step chunk open-loop fails every episode; re-planning every 20–50 steps gives the best
> results. Very short horizons (5 steps) hurt act_v2_base (5/10) but not act_v2_gw (9/10).

---

## 6. 結果三：Generalization test（20 episodes per condition, horizon 20）（→ REPORT.md §3.3）

每個條件都是官方 eval 檔的複製版，**只改一個因素**（方塊位置或光線），其他（場景、相機、指令、成功條件、60 秒）都不變。
方塊都不旋轉（yaw 0），跟 public eval 一樣。這五個條件是組員提議的。

| Condition | 改了什麼 |
|---|---|
| A: wider positions | 每個方塊在 x 3.20–3.55, y 0.68–1.00 任意位置（**= v2 和 v3 的訓練範圍**），中心至少相距 8 cm |
| A′: even wider | x 3.12–3.63, y 0.58–1.08，每回合至少一個方塊在 A 範圍外，但都在手臂可及範圍內（距離 ≤ 0.76 m），離箱子至少 2 cm |
| B: close layouts | 三個方塊擠在 13 cm 見方的範圍，中心至少相距 5.5 cm（每回合最近的一對中位數 6.3 cm，public eval 是 10.7 cm） |
| C-dim | 光線強度 1500–2500，色溫 2500–3000 K |
| C-bright | 光線強度 8000–11000，色溫 6500–8000 K |

- B 寫「≥ 5.5 cm」是**下限**，用來避免方塊重疊；讓方塊靠很近的是「13 cm 的小範圍」。
- A、A′、B 都另外要求方塊外框（照實際旋轉算）至少相距 1 cm。跑之前做過 spawn check：ep 0–19 每個方塊都穩定在桌上，front camera 都看得到。

| Condition | act_v3_only | act_v2_base | act_v3_ft | act_v2_gw | act_v23 |
|---|---|---|---|---|---|
| A | 17 (rerun 18) | 16 | 16 | 15 | 12 (rerun 13) |
| A′ | 0 | 0 | 0 | 0 | 0 |
| B | 19 (rerun 18) | 19 | 17 | 16 | 17 |
| C-dim | 16 (rerun 18) | 17 | 15 | 17 | 19 |
| C-bright | 20 | 20 | 19 | 18 | 19 |
| **A + B + C (80)** | **72** (rerun 74) | **72** | 67 | 66 | 67 (rerun 68) |

### 6.1 大範圍 + 旋轉（`eval/diag_wide_eval.py`，只測了 act_v2_base）

A 的範圍再加上 ±45° 旋轉，**這就是 v2 的完整訓練分布**。50 回合，act_v2_base **32/50**。

- 失敗的回合：1, 2, 3, 6, 7, 16, 17, 22, 25, 29, 30, 31, 35, 36, 37, 45, 47, 48。
- name form 19/24、color form 13/26（Fisher p ≈ 0.04）。但只有一次 run，而且泛化測試沒有看到同樣的差距，**不要當成結論**。
- 比較弱的趨勢：綠色 x ≥ 3.44 時 7/15、紅色 y ≥ 0.90 時 9/18、光線 ≥ 6100 時 6/14。
- 擺法和離線預測完全一致（誤差 2.2e-7 m）。

### 6.2 怎麼解讀（每一點都有數據支持）

1. **A′ 全部 0/100：沒有模型能外推到訓練範圍外。**
   影片確認場景是正常的：模型會先把範圍內的方塊放好，但範圍外的那個方塊（即使只超出 3 cm）從來不會去夾，然後就卡住。
   **為什麼會卡住而不是跳過：** 夾取順序永遠固定（第 3.1 節），所以模型從沒看過別的順序，前一個夾不到就不會往下一個走。
   修正前的 shift-out 測試（全部方塊往 x +25 cm，還在桌上，離桌邊至少 7.6 cm）也是 0/50，結論一致。
   限制：「手臂可及」是用距離估的，沒有用 IK 確認。
2. **在訓練範圍內分散開來，成功率就掉 12～40 個百分點**（public 92～100% → A 60～90%），而且 A 對每個模型都在訓練範圍內。
   加上旋轉更低（act_v2_base：public 49/50 → A 16/20 → A + 旋轉 32/50）。
   所以 **public eval 是訓練分布裡很簡單的一小塊**。可能的原因是第 3.1 節第 3 點：難的擺法在資料裡比較少。
3. **v3 資料對 A 和 B 沒有明顯幫助。**
   - A：只用 v2 訓練的 act_v2_base（16）跟 act_v3_only（17～18）差不多，這在雜訊範圍內。
   - B：方塊比任何 v2 示範都靠得更近（v2 中心至少 8 cm），但 act_v2_base 還是 19/20。v3 新增的「靠近擺法」沒有帶來差距。
   - v3 模型**沒有**在有旋轉的條件下測過，這是報告要誠實寫的限制。
4. **光線影響很小。** 強光最多少 2 回合。暗光跟強光比，五個模型中有四個少了 1～4 回合（act_v23 沒有少）。
5. **act_v23 在 A 最差（12 和 13），而且重跑後結果一致。** 6 個回合（5, 7, 8, 9, 13, 14）兩次都失敗，
   其中 3 個（5, 8, 13）其他模型都沒失敗。這超過了 ±2 的雜訊，所以是真的弱點，不是運氣。

**不能下的結論：**

- 「act_v3_only 是最好的模型」：它在 A + B + C 跟 act_v2_base 並列，差距 0～2 回合，在雜訊內。
- 「v3 資料讓模型更會泛化」：A 和 B 都沒有明顯差距（見上面第 3 點）。
- 「DART noise 讓模型學會重試」：只看到 1 次成功的重試（第 8.2 節），而且沒有 DART 的 act_v2_base 也會重試（第 8.1 節），只是沒成功。
- 「color form 指令比較難」：public eval 看起來像，但泛化測試沒有重現（第 4 節）。
- 「暗光主要影響 name-form 指令」：第一次跑看起來像，但重跑沒有重現，**已撤回**。

---

## 7. Run-to-run variation（為什麼 1～2 回合的差距不算數）（→ REPORT.md §3.4）

同一個模型、同一台電腦、完全一樣的擺法重跑，結果會變：

| Model, condition | First run | Rerun | Failed episodes (first → rerun) |
|---|---|---|---|
| act_v3_only, A | 17/20 | 18/20 | 0, 6, 16 → 0, 16 |
| act_v3_only, B | 19/20 | 18/20 | 7 → 2, 7 |
| act_v3_only, C-dim | 16/20 | 18/20 | 8, 9, 18, 19 → 11, 13 |
| act_v23, A | 12/20 | 13/20 | 0, 1, 5, 7, 8, 9, 13, 14 → 5, 7, 8, 9, 13, 14, 19 |

每 20 回合大約有 **±2** 的波動。Linux 上兩次 T4 run 也都是 2/10，但成功的回合不一樣（ep 1、5 和 ep 1、8）。

> Re-running the same model on identical layouts changed the outcome of a few episodes (±2 out of 20), so gaps of
> 1–2 episodes between models are within run-to-run variation.

---

## 8. 影片看到的資訊（→ REPORT.md §4）

每個影片左邊是 front camera、右邊是 wrist camera，就是模型實際看到的畫面（1280×480, 60 fps）。
正常成功一回合大約 34～40 秒，失敗的回合會跑滿 60 秒（3600 frames）。錄過的影片（都在 HF）：

- act_v2_base public eval：ep 0–10（都成功）、ep 39（唯一失敗）
- act_v3_only：A、B、C-dim 各 20 回合（重跑），A′ 的 ep 17、18
- act_v23：A 的 20 回合（重跑）

錄影的 run 就是第 7 節的 rerun，所以影片和 JSONL 的結果是一致的。每個影片的格數和成功／失敗都跟 log 核對過。

### 8.1 act_v2_base public ep 39：夾失敗後重複同樣的動作

（第一次分析寫成「在箱子上方 hover」是錯的，組員看影片後指正，已更正如下。）

- 約 4.5～6 秒第一次夾綠色 bridge 時滑掉，bridge 掉下來後轉了方向。
- 手臂空著夾爪去了一趟箱子。
- 之後在約 17、32、46 秒各重試一次，每次之後都空手去箱子（21–28、36–43、50–57 秒）。三次都在同一個位置沒夾到，bridge 在 wrist 畫面的下緣。6 秒之後方塊都沒動過。
- 原因：資料裡沒有夾失敗或重夾的示範（每次都是一次成功）、bridge 是比較難夾的形狀（中空），而且模型不會確認有沒有夾到。
- act_v2_gw 在 ep 39 成功了，act_v2_aug 也失敗。

那時候提的資料改進方向：加入「夾失敗 → 重夾」的示範（失敗的那一段不算 loss）、空夾爪的示範、DART noise、更多樣的 bridge 夾法。
**不要針對 ep 39 這個擺法去 overfit。** 後來 v3 加了 DART，但第 8.2 節顯示效果有限。

### 8.2 act_v3_only：有沒有「失敗後重試成功」

v3 的 DART noise 有一部分是為了讓模型學會修正。60 個影片裡：

- **A ep 6：真正的重試成功。** 約 5 秒時第一次夾綠色方塊沒夾到，手臂空著去了一趟箱子，回來在約 16 秒重新夾起，最後三個都完成（52 秒）。
- A ep 18、B ep 12：在方塊上方猶豫 10～20 秒，然後一次夾起。這是**猶豫**，不是重試。
- 失敗的情況：
  - B ep 2：綠色方塊緊貼紅色，反覆嘗試都沒夾起來。
  - A ep 0、16：放好綠色之後卡在藍色和紅色上方。
  - B ep 7：放好綠色之後在桌面上方亂晃。
  - C-dim ep 11、13：紅色已夾起，但停在箱子旁邊不放進去。

結論：**成功的重試會發生，但很少（60 回合中 1 次）**，報告可以當作一個例子，不要當作普遍行為。

### 8.3 act_v23：為什麼在 A 失敗

7 個失敗可以分成三類：

| Pattern | Episodes | 發生什麼事 |
|---|---|---|
| Never commits to the first block | 7, 9, 13 | 手臂整整 60 秒都在桌面上方猶豫（多半靠近機器人那側），綠色從沒夾起來，一個都沒放進去 |
| Too slow, time runs out | 8, 14, 19 | 有在做，但太慢：ep 8 到 30 秒才夾起綠色，60 秒時紅色還在夾爪裡 |
| Stuck on the last block | 5 | 綠、藍在 24 秒前就放好，剩下 36 秒都沒夾起紅色 |

- 成功的回合要 34～59 秒（ep 0 在 59 秒才完成），比其他模型慢。
- 7 個失敗裡有 5 個，猶豫的那個方塊在 A 範圍的**遠端**（y ≥ 0.95，離機器人約 60 cm）。
  但遠端的方塊也不一定失敗（ep 3、ep 19 的綠色都在遠端，都順利夾起），所以**距離不能完全解釋**。
- 影片能確定的是：act_v23 比較會猶豫、不下手；加上夾取順序固定，第一個方塊一猶豫，整回合就沒了。

### 8.4 A′：範圍外的方塊

act_v3_only ep 17：範圍外的綠色從沒被夾，手臂最後停在箱子上方。
ep 18：綠色放好了，接著在範圍外的藍色上方一直猶豫到時間結束。

---

## 9. Windows vs Linux（→ REPORT.md §5，詳細在 `docs/env_check/README.md`）

| Run | Machine | Episodes 0–9 |
|---|---|---|
| act_v2_base, h20, damping 10 | RTX 4090, Windows（我們的） | 10/10 |
| same（leo 跑的） | Tesla T4, Linux (Brev) | 2/10（ep 1, 5） |
| same（yachen 錄影的那次） | Tesla T4, Linux (Brev) | 2/10（ep 1, 8） |

- 程式、checkpoint、設定都一樣，擺法逐回合比對過也一樣（eval 檔 hash 不同只是 CRLF / LF 換行的差別）。
- 我們的程式和助教的只差一個檔案：`toy_blocks_collection_env_cfg.py`，只影響資料收集（指令改成 name / color 各一半、光線範圍改成跟 eval 一樣），不影響 rollout。
- Windows 上的套件版本都跟 `requirements-sim.txt` 一樣，只少了 Linux 專用的套件（`nvidia-*-cu12`、`triton`、`flash_attn` 等）。完整清單在 `docs/env_check/env_windows_sim_packages.txt`。
- **課程文件寫只支援 Linux**，而且 rollout 和錄影需要有 RT core 的 GPU（A100 / H100 / H200 只能拿來訓練）。官方和 leaderboard 也是跑在 Linux。
- 原因還沒確定，兩個假設：
  1. 不同 GPU 的渲染結果不同。兩邊的 log 都有 `DLSS increasing input dimensions: Render resolution of (371, 278)`，也就是相機畫面被 DLSS 放大，不同世代的 GPU 可能不一樣。
  2. v2 的訓練畫面是在這台 RTX 4090 上渲染的，所以換一張 GPU 看到的畫面可能就跟訓練時不一樣。
- 修正前 leo 在 T4 上也跑過：2/10 和 5/10。
- **T4 的影片沒有上傳到 HF。** yachen003 的 HF token 沒有組織的寫入權限，上傳失敗。影片如果還在，位置是 Brev 上的 `outputs/videos/act_v2_base_h20_damp10_linux/`。
- 報告要寫：**所有比較都在同一台電腦上做，所以「模型之間」和「設定之間」的比較仍然成立，但絕對成功率可能偏高。**

---

## 10. TA 修正前的結果（已作廢，只能當作舊數據）（→ REPORT.md §6）

修正前 rollout 的 damping 是手臂 4、夾爪 100，但示範資料是 10，所以動態跟訓練時不一樣。

| Run | 結果 | 備註 |
|---|---|---|
| act_v2_base h20 | 50/50 | 修正後 49/50 |
| act_v2_gw h20 | 45/50 | 修正後 47/50 |
| act_v2_aug h20 | 36/50 | 修正後 42/50 |
| act_v2_aux h20 | 10/50 | 沒重跑 |
| dp_v2_base h8 | 0/50 | 沒重跑 |
| act_v2_base h10 | 21/50 | 修正後 9/10（10 回合） |
| act_v2_base shift-in（全部方塊 y +12 cm，還在訓練範圍內） | 50/50 | `eval/diag_shift_in_eval.py` |
| act_v2_base shift-out（全部方塊 x +25 cm，超出訓練範圍，但還在桌上） | 0/50 | `eval/diag_shift_out_eval.py`，跑了 131 分鐘 |
| act_v2_base h20 on T4（leo） | 2/10、5/10 | |
| act_v2_base h10 on T4（leo） | 0/5 | |
| groot_v2_base h16 on L4（leo） | 0/10 | |

- Windows 上修正前的 public eval（base、gw、aug、aux、dp）在 HF 的 `<model>/public_h20` 和 `dp_v2_base/public_h8`。
- shift-in / shift-out 和 h10 的 log **只在這台電腦上**（`outputs/rollout/`），沒有上傳，因為已經作廢。
- leo 的 T4 結果在 GitHub 的 `reports/evaluation/2026-12-12/` 和 `2026-12-13/`。

---

## 11. Leaderboard（→ REPORT.md §9）

- 網址：http://140.113.240.54:8082/login 。每天最多上傳 3 個 checkpoint，public leaderboard 開到 12/22 23:59。
- **12/22 也要交 private leaderboard 的 checkpoint 和海報 PDF（E3）**。
- ZIP 的做法：把 checkpoint 的 7 個檔案直接放在 ZIP 最上層（不要有資料夾），**只把 `config.json` 的 `n_action_steps` 從 100 改成 20**，其他檔案都不動。
  因為 leaderboard 只收 checkpoint，不能傳 `--policy_action_horizon`，而預設值 100 是 0/10。
  - 7 個檔案：`config.json`、`model.safetensors`、`policy_postprocessor.json`、`policy_postprocessor_step_0_unnormalizer_processor.safetensors`、
    `policy_preprocessor.json`、`policy_preprocessor_step_3_normalizer_processor.safetensors`、`train_config.json`
  - 助教信上寫的 `policy_preprocessor_step__normalizer_processor` 少了數字，實際的 LeRobot 檔名是 `step_3`。
  - `train_config.json` 裡還是 100，那是訓練紀錄，LeRobot 讀模型時用的是 `config.json`。
- 做好的 ZIP（每個 191 MB，在這台的 `outputs/leaderboard/`，git-ignored）：

| ZIP | 狀態 | 分數 |
|---|---|---|
| `act_v2_base_h20.zip` | 已上傳 | **請補** |
| `act_v2_gw_h20.zip` | 做好了，**是否已上傳請補** | **請補** |
| `act_v3_only_h20.zip` | 做好了，**是否已上傳請補** | **請補** |

每個 ZIP 都檢查過：7 個檔案在最上層、CRC 正確、除了 `config.json` 都跟原 checkpoint 完全一樣、解壓後用 LeRobot 讀取是 `chunk_size 100, n_action_steps 20`，權重也一致。

**報告可以用 leaderboard 分數驗證第 9 節**：如果 leaderboard（Linux）分數很低，就證實 Windows vs Linux 的差距。

---

## 12. Limitations（→ REPORT.md §8，報告一定要寫）

1. **Windows vs Linux。** 見第 9 節。我們的絕對成功率可能偏高。
2. **樣本數小。** 泛化測試每個條件 20 回合、horizon 每個 10 回合，只能分出明顯差距。
3. **只用一個 seed（42）。**
4. **泛化條件沒有旋轉。** 旋轉在 v2 和 v3 的訓練資料裡都有，但只有 act_v2_base 在有旋轉的條件下測過（32/50）。
5. **A′ 的「手臂可及」是用距離估的**，沒有用 IK 驗證。
6. **act_v2_aux、Diffusion Policy、GR00T 沒有在修正後的程式上測**；act_v2_aux 是當作一般 ACT 讀取的。

---

## 13. 檔案在哪裡

| 內容 | 位置 |
|---|---|
| 所有 run 的 `run.log` 和 JSONL | GitHub：`reports/evaluation/<date>/<model>_<condition>_<horizon>_damp10[_Nep][_rerun]/` |
| 完整英文說明 | GitHub：`reports/evaluation/README.md` |
| 報告草稿 | GitHub：`reports/evaluation/REPORT.md` |
| 泛化測試的 eval 檔 | GitHub：`eval/diag_gen_{a_wide,a2_wider,b_close,c_dim,c_bright}_eval.py`、`eval/diag_wide_eval.py`、`eval/diag_shift_{in,out}_eval.py` |
| Windows vs Linux 環境比較 | GitHub：`docs/env_check/README.md`、`docs/env_check/env_windows_sim_packages.txt` |
| 影片（不在 GitHub） | HF private dataset `pai26-group6/toyblocks-eval-results-v2`，`<model>/<run>/videos/` |
| 錄影的程式 | GitHub：`scripts/record_rollout.py` |
| v1 的結果 | HF private dataset `pai26-group6/toyblocks-eval-results`（leo 上傳的） |

HF 的資料夾名稱是 `<model>/<condition>_<horizon>[_damp10][_Nep][_rerun]`，沒有 `damp10` 的是修正前的結果。

JSONL 格式：第一行是 header（eval 檔 hash、seed、機器人和箱子位置；`rot` 是四元數 `[w, x, y, z]`），
之後每行是一個 episode，有 `status`、三個方塊的起始位置（z 是 0.45，放下後會落到桌面）、光線 `[intensity, color temperature]`、指令。
**方塊的 yaw 沒有記錄。** 要自己畫圖（例如失敗回合的方塊位置分布）可以直接讀 JSONL。

---

## 14. 怎麼重現或補跑（如果之後要在 Linux 上跑）

```bash
# 下載 checkpoint（以 act_v2_base 為例）
hf download pai26-group6/act_v2_base --revision step-300000 --local-dir checkpoints/act_v2_base

# 跑 50 回合（從 repo root）
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=checkpoints/act_v2_base --policy_action_horizon=20 \
  --device=cuda --enable_cameras --headless --num_envs=1 --eval_rounds=50 --seed=42 \
  2>&1 | tee outputs/act_v2_base_h20_50ep.log

# 錄影：同樣的參數，加 --record_dir；--record_start N 從第 N 回合開始（例如只錄第 39 回合）
mkdir -p outputs/videos
python scripts/record_rollout.py --record_dir outputs/videos/act_v2_base_h20 --record_start 39 \
  --task=eval/toy_blocks_collection_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path=checkpoints/act_v2_base --policy_action_horizon=20 \
  --device=cuda --enable_cameras --headless --num_envs=1 --eval_rounds=1 --seed=42
```

- 泛化測試：把 `--task` 換成 `eval/diag_gen_*_eval.py`，`--eval_rounds=20`。
- 從第 21 回合接著補：用 `record_rollout.py --record_start 20`（會同時存影片；rollout.py 本身都從第 0 回合開始）。
- 時間：50 回合大約 1.5～2 小時，失敗越多越久（每個失敗都跑滿 60 秒）。
- `num_envs` 是同時跑幾個環境。我們都用 1，因為 `record_rollout.py` 只支援 1；TA 修正後，每回合的擺法跟 `num_envs` 無關。
- Windows 上要另外設 `ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y`。
  每跑一次 Isaac Sim，記憶體的 commit charge 會多幾 GB；滿了要用「重新啟動」，不要用「關機」（Fast Startup 會保留狀態）。

---

## 15. 還沒做的事（報告可以補，或寫進 future work）

1. **Leaderboard 分數**（第 11 節）。
2. **v3 模型在有旋轉的大範圍條件下測試**（`eval/diag_wide_eval.py`），才能判斷 v3 對旋轉有沒有幫助。
3. **在 Linux 上重跑主要結果**，或至少 public eval，才能給出接近 leaderboard 的絕對成功率。
4. T4 影片上傳 HF（需要有寫入權限的 token），可以跟 Windows 的影片逐回合比較。
5. act_v2_aux、dp_v2_base、GR00T 在修正後的程式上重跑；確認 aux head 在推論時是否應該有作用。
6. h20、30、50 三個 horizon 各補到 50 回合，才能分出誰最好。

---

## 16. 建議的報告圖表

1. **Table: public eval**（第 4 節的表），加一句 paired evaluation 的說明。
2. **Line plot: horizon vs success**（第 5 節），x 軸用 log scale（5, 10, 20, 30, 50, 100）。
3. **Table or grouped bar chart: generalization**（第 6 節），每個條件一組，每個模型一根。
4. **Figure: 方塊位置散點圖**（condition A），成功／失敗用不同顏色，看失敗是否集中在遠端。資料直接從 JSONL 讀。
5. **Figure: 影片截圖**：act_v3_only A ep 6 的重試成功、act_v2_base ep 39 的重複失敗、A′ 的卡住。影片在 HF。
6. **Table: Windows vs Linux**（第 9 節），放在 limitations 或 discussion。
