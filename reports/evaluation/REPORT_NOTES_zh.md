# Evaluation 報告撰寫筆記（給組員）

這份是寫 evaluation 報告用的整理。中文是為了方便閱讀；要放進報告的名稱、數字和句子都用英文。
完整數據和每一組的資料夾在 [`README.md`](README.md)；這份只挑報告需要的重點，並說明哪些結論站得住、哪些不行。

---

## 0. 一句話結論

- **Public eval 上 act_v3_only 和 act_v23 都是 50/50，act_v2_base 49/50**，分不出誰最好。
- **在比較難的情境（A + B + C，80 回合）act_v3_only 和 act_v2_base 並列第一（72/80）**，act_v23、act_v3_ft、act_v2_gw 稍差（66～68）。
- **沒有任何模型能夾訓練範圍外的方塊（A′：0/100）**，原因很可能是夾取順序固定。
- **Action horizon 20～50 最穩；100（checkpoint 預設值）全部失敗。**
- **這些都是 Windows 的數字**，Linux T4 上同一個模型只有 2/10，所以報告要強調趨勢，不要強調絕對成功率。

---

## 1. Evaluation setup（可以直接用在報告）

| Item | Value |
|---|---|
| Task | Toy Blocks Collection: put the green, blue and red blocks into the storage box |
| Success criterion | All three blocks inside the storage box within 60 s of simulation time |
| Eval file | `eval/toy_blocks_collection_eval.py` (official public eval, unmodified) |
| Code | Course repo with the TA fix of 2026-12-14 (joint damping 10, per-episode seeding, re-render after reset) |
| Settings | `--seed=42 --num_envs=1 --headless --enable_cameras --policy_action_horizon=20` |
| Hardware / software | RTX 4090, Windows 10, Isaac Sim 5.1, Isaac Lab 0.54.3, LeRobot 0.4.4 |
| Episodes | 50 (public eval), 20 per generalization condition, 10 per horizon setting |

**一定要寫進報告的一個重點：所有模型看到的是完全一樣的 episode。**
TA 修正後，每個 episode 的方塊位置、光線和指令只由 seed 和 episode 編號決定，所以同一個條件下，
每個模型的第 N 回合都是同一個擺法。我們逐回合比對過所有 JSONL，確認完全一致。
報告可以這樣寫：

> Episodes are seeded per episode index, so every model is evaluated on exactly the same 50 layouts, lighting
> conditions and instructions. This makes the comparison paired: differences come from the policy, not from the
> sampled scenes.

**TA 修正前（damping 4）的結果全部作廢**，不要放進報告的主表。如果要提，只能當作「修正前的舊數據」。

---

## 2. 模型

| Model | Training data | Steps | 說明 |
|---|---|---|---|
| act_v2_base | v2 (`toyblocks-v2`, 402 episodes) | 300k | ACT baseline |
| act_v2_gw | v2 | 300k | grasp-weighted loss：夾取前後的樣本權重較高 |
| act_v2_aug | v2 | 300k | image augmentation |
| act_v3_only | v3 (`toyblocks-v3-revised`) | 300k | 只用 v3 從頭訓練 |
| act_v3_ft | v3 | 100k | 從 act_v2_base 開始，用 v3 微調 |
| act_v23 | v2 + v3 (`toyblocks-v23`) | 400k | 兩個資料集一起從頭訓練 |

v3 資料的設計（Chris 錄的）：方塊範圍更大（x 3.20–3.55, y 0.68–1.00）、可旋轉 ±45°、可以靠得很近、
錄製時加了 DART noise（執行時加雜訊、但存的是沒雜訊的動作），目的是讓模型學會偏離後修正回來。

act_v2_aux（auxiliary head）和 dp_v2_base（Diffusion Policy）在 TA 修正後**沒有重跑**，
修正前分別是 10/50 和 0/50。報告如果要提，要註明是 superseded results。

---

## 3. 結果一：Public evaluation（50 episodes, horizon 20）

| Model | Success | Failed episodes | Name-form instr. (24) | Color-form instr. (26) |
|---|---|---|---|---|
| act_v3_only | **50/50** | — | 24/24 | 26/26 |
| act_v23 | **50/50** | — | 24/24 | 26/26 |
| act_v2_base | 49/50 | 39 | 24/24 | 25/26 |
| act_v2_gw | 47/50 | 1, 16, 32 | 23/24 | 24/26 |
| act_v3_ft | 46/50 | 26, 27, 35, 42 | 24/24 | 22/26 |
| act_v2_aug | 42/50 | 7, 14, 25, 29, 31, 32, 39, 46 | 21/24 | 21/26 |

怎麼解讀：

- 前三名只差 0～1 回合，**這個差距在雜訊範圍內**（見第 6 節），報告不要寫「v3_only 比 v2_base 好」。
- 指令有兩種：name form（"the bridge, the cylinder and the triangle"）和 color form（"the green object, ..."）。
  **Leaderboard 只用 name form**，所以 name form 那一欄比較接近 leaderboard 的情況。
- act_v2_aug 明顯比較差（42/50），image augmentation 在這個任務上沒有幫助。

---

## 4. 結果二：Action horizon sweep（public eval, episodes 0–9）

ACT 每次預測 100 步（`chunk_size=100`），horizon 是「執行幾步之後才重新看畫面、重新預測」。
模擬是 60 Hz，所以 horizon 20 ≈ 每 0.33 秒重新規劃一次，horizon 100 ≈ 1.67 秒。
TE = temporal ensembling（每一步都預測，把重疊的預測加權平均）。

| Horizon | act_v2_base | act_v2_gw |
|---|---|---|
| 100 (checkpoint default) | 0/10 | 0/10 |
| 50 | 10/10 | 10/10 |
| 30 | 10/10 | 10/10 |
| 20 | 10/10 | 9/10 |
| 10 | 9/10 | 9/10 |
| 5 | 5/10 | 9/10 |
| TE (horizon 1) | 9/10 | 10/10 |

怎麼解讀：

- **太長不行**：horizon 100 時手臂一次盲目執行 1.67 秒，夾偏了來不及修正，兩個模型都 0/10。
  這也是為什麼所有其他實驗和 leaderboard ZIP 都用 horizon 20。
- **太短對 base 不好**：horizon 5 時 base 掉到 5/10，可能是前後預測不一致、動作搖擺。
  gw 在 horizon 5 還有 9/10，**grasp weighting 可能讓模型對短 horizon 比較穩**，但只有 10 回合，只能說「可能」。
- **20～50 都是安全範圍**，三者之間分不出高下。TE 沒有比固定 horizon 更好。

報告可用的句子：

> Executing the full 100-step chunk open-loop fails every episode; re-planning every 20–50 steps gives the best
> results. Very short horizons (5 steps) hurt act_v2_base (5/10) but not act_v2_gw (9/10).

---

## 5. 結果三：Generalization test（20 episodes per condition, horizon 20）

每個條件都是官方 eval 檔的複製版，**只改一個因素**（方塊位置或光線），其他（場景、相機、指令、成功條件、60 秒）都不變。
方塊都不旋轉（yaw 0），跟 public eval 一樣。

| Condition | 改了什麼 |
|---|---|
| A: wider positions | 每個方塊在 x 3.20–3.55, y 0.68–1.00 任意位置（= v3 資料的範圍），中心至少相距 8 cm |
| A′: even wider | x 3.12–3.63, y 0.58–1.08，每回合至少一個方塊在 A 範圍外，但都在手臂可及範圍內（距離 ≤ 0.76 m） |
| B: close layouts | 三個方塊擠在 13 cm 見方的範圍，中心至少相距 5.5 cm（每回合最近的一對中位數 6.3 cm，public eval 是 10.7 cm） |
| C-dim | 光線強度 1500–2500，色溫 2500–3000 K |
| C-bright | 光線強度 8000–11000，色溫 6500–8000 K |

（B 寫「≥ 5.5 cm」是下限，避免方塊重疊；讓方塊靠很近的是「13 cm 的小範圍」。）

| Condition | act_v3_only | act_v2_base | act_v3_ft | act_v2_gw | act_v23 |
|---|---|---|---|---|---|
| A | 17 (rerun 18) | 16 | 16 | 15 | 12 (rerun 13) |
| A′ | 0 | 0 | 0 | 0 | 0 |
| B | 19 (rerun 18) | 19 | 17 | 16 | 17 |
| C-dim | 16 (rerun 18) | 17 | 15 | 17 | 19 |
| C-bright | 20 | 20 | 19 | 18 | 19 |
| **A + B + C (80)** | **72** (rerun 74) | **72** | 67 | 66 | 67 (rerun 68) |

另外：act_v2_base 在 A 的範圍**加上 ±45° 旋轉**（`eval/diag_wide_eval.py`, 50 episodes）是 32/50。

怎麼解讀（每一點都是數據能撐住的）：

1. **A′ 全部 0/100：沒有模型能外推到訓練範圍外。**
   影片確認場景是正常的：模型會先把範圍內的方塊放好，但範圍外的那個方塊（即使只超出 3 cm）從來不會去夾，然後就卡住。
   **為什麼會卡住而不是跳過：** 資料收集的 state machine 永遠照 green → blue → red 的順序夾
   （`_OBJECT_NAMES`, `packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py`），
   指令也永遠照這個順序列出物體，所以模型從沒看過其他順序，前一個夾不到就不會往下一個走。
   限制：「手臂可及」是用距離估的，沒有用 IK 確認。
2. **B（靠很近）和 C-bright（強光）幾乎沒影響；C-dim（暗光）跟強光比，五個模型中有四個少了 1～4 回合**（act_v23 沒有少）。
3. **A（大範圍）所有模型都會掉分，而且 v3 資料沒有明顯幫助。**
   v3 資料就是在這個範圍錄的，但只用 v2 訓練的 act_v2_base（16）跟 act_v3_only（17～18）差不多。
   可能的原因：v3 主要多了旋轉和靠近的擺法，而我們的 A 沒有旋轉。**v3 模型沒有在有旋轉的條件下測過**，這是報告要誠實寫的限制。
4. **act_v23 在 A 最差（12 和 13），而且重跑後結果一致**，6 個回合（5, 7, 8, 9, 13, 14）兩次都失敗，
   其中 3 個（5, 8, 13）其他模型都沒失敗。這超過了 ±2 的雜訊，所以是真的弱點，不是運氣。

**不能下的結論：**

- 「act_v3_only 是最好的模型」：它在 A + B + C 跟 act_v2_base 並列，差距 0～2 回合，在雜訊內。
- 「DART noise 讓模型學會重試」：只看到 1 次真正的重試（見第 7 節），不夠支持這個結論。
- 「暗光主要影響 name-form 指令」：第一次跑看起來像，但重跑沒有重現，**已撤回**。

---

## 6. Run-to-run variation（為什麼 1～2 回合的差距不算數）

同一個模型、同一台電腦、完全一樣的擺法重跑，結果會變：

| Model, condition | First run | Rerun | Failed episodes (first → rerun) |
|---|---|---|---|
| act_v3_only, A | 17/20 | 18/20 | 0, 6, 16 → 0, 16 |
| act_v3_only, B | 19/20 | 18/20 | 7 → 2, 7 |
| act_v3_only, C-dim | 16/20 | 18/20 | 8, 9, 18, 19 → 11, 13 |
| act_v23, A | 12/20 | 13/20 | 0, 1, 5, 7, 8, 9, 13, 14 → 5, 7, 8, 9, 13, 14, 19 |

所以每 20 回合大約有 **±2** 的波動。報告可用的句子：

> Re-running the same model on identical layouts changed the outcome of a few episodes (±2 out of 20), so gaps of
> 1–2 episodes between models are within run-to-run variation.

---

## 7. 影片看到的資訊

每個影片左邊是 front camera、右邊是 wrist camera，就是模型實際看到的畫面（1280×480, 60 fps）。
正常成功一回合大約 34～40 秒。錄過的影片：

- act_v2_base public eval：ep 0–10、ep 39（唯一失敗）
- act_v3_only：A、B、C-dim 各 20 回合（重跑），A′ 的 ep 17、18
- act_v23：A 的 20 回合（重跑）

### 7.1 act_v3_only：有沒有「失敗後重試成功」

v3 的 DART noise 有一部分是為了讓模型學會修正。60 個影片裡：

- **A ep 6：真正的重試成功。** 約 5 秒時第一次夾綠色方塊沒夾到，手臂空著去了一趟箱子，回來在約 16 秒重新夾起，最後三個都完成（52 秒）。
- A ep 18、B ep 12：在方塊上方猶豫 10～20 秒，然後一次夾起。這是**猶豫**，不是重試。
- 失敗的情況：
  - B ep 2：綠色方塊緊貼紅色，反覆嘗試都沒夾起來。
  - A ep 0、16：放好綠色之後卡在藍色和紅色上方。
  - B ep 7：放好綠色之後在桌面上方亂晃。
  - C-dim ep 11、13：紅色已夾起，但停在箱子旁邊不放進去。

結論：**重試是會發生的，但很少（60 回合中 1 次）**，報告可以當作一個例子，不要當作普遍行為。

### 7.2 act_v23：為什麼在 A 失敗

7 個失敗可以分成三類：

| Pattern | Episodes | 發生什麼事 |
|---|---|---|
| Never commits to the first block | 7, 9, 13 | 手臂整整 60 秒都在桌面上方猶豫（多半靠近機器人那側），綠色從沒夾起來，一個都沒放進去 |
| Too slow, time runs out | 8, 14, 19 | 有在做，但太慢：ep 8 到 30 秒才夾起綠色，60 秒時紅色還在夾爪裡 |
| Stuck on the last block | 5 | 綠、藍在 24 秒前就放好，剩下 36 秒都沒夾起紅色 |

7 個失敗裡有 5 個，猶豫的那個方塊在 A 範圍的**遠端**（y ≥ 0.95，離機器人約 60 cm）。
但遠端的方塊也不一定失敗（ep 3、ep 19 的綠色都在遠端，都順利夾起），所以**距離不能完全解釋**。
影片能確定的是：act_v23 比較會猶豫、不下手；加上夾取順序固定，第一個方塊一猶豫，整回合就沒了。

### 7.3 A′：範圍外的方塊

act_v3_only ep 17：範圍外的綠色從沒被夾，手臂最後停在箱子上方。
ep 18：綠色放好了，接著在範圍外的藍色上方一直猶豫到時間結束。

---

## 8. Limitations（報告一定要寫）

1. **Windows vs Linux。** act_v2_base 在這台（RTX 4090, Windows）是 10/10，在 Linux Tesla T4 上同樣 10 個 episode 只有 2/10
   （擺法逐回合比對過是一樣的）。原因還沒確定，可能跟 GPU 渲染（例如 DLSS 放大相機畫面）有關。
   官方和 leaderboard 是跑在 Linux，所以**我們的絕對成功率可能偏高**。詳見 `docs/env_check/README.md`。
2. **樣本數小。** 泛化測試每個條件 20 回合、horizon 每個 10 回合，只能分出明顯差距。
3. **泛化條件沒有旋轉。** v3 的主要設計之一（±45° 旋轉）沒有在 v3 模型上測。
4. **A′ 的「手臂可及」是用距離估的**，沒有用 IK 驗證。
5. **act_v2_aux 是當作一般 ACT 讀取的**（config 和權重 key 跟 base 一樣），如果 auxiliary head 在推論時應該有作用，那個結果不代表它。
6. **只用一個 seed（42）。**

---

## 9. 檔案在哪裡

| 內容 | 位置 |
|---|---|
| 所有 run 的 `run.log` 和 JSONL | GitHub：`reports/evaluation/<date>/<model>_<condition>_<horizon>_damp10[_Nep][_rerun]/` |
| 完整英文說明 | GitHub：`reports/evaluation/README.md` |
| 泛化測試的 eval 檔 | GitHub：`eval/diag_gen_{a_wide,a2_wider,b_close,c_dim,c_bright}_eval.py`、`eval/diag_wide_eval.py` |
| Windows vs Linux 環境比較 | GitHub：`docs/env_check/README.md` |
| 影片（不在 GitHub） | HF private dataset `pai26-group6/toyblocks-eval-results-v2`，`<model>/<run>/videos/` |
| 錄影的程式 | GitHub：`scripts/record_rollout.py` |

JSONL 格式：第一行是 header（eval 檔 hash、seed、機器人和箱子位置），之後每行是一個 episode，
有 `status`、三個方塊的起始位置、光線、指令。要自己畫圖（例如失敗回合的方塊位置分布）可以直接讀這個。

---

## 10. 建議的報告圖表

1. **Table: public eval**（第 3 節的表），加一句 paired evaluation 的說明。
2. **Line plot: horizon vs success**（第 4 節），x 軸用 log scale（5, 10, 20, 30, 50, 100）。
3. **Table or grouped bar chart: generalization**（第 5 節），每個條件一組，每個模型一根。
4. **Figure: 方塊位置散點圖**（condition A），成功/失敗用不同顏色，可以看出失敗是否集中在遠端。資料直接從 JSONL 讀。
5. **Figure: 影片截圖**（例如 act_v3_only A ep 6 的重試過程，或 A′ 的卡住）。影片在 HF。
