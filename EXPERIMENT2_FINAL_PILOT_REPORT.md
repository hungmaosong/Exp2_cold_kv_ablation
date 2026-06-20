# Experiment 2：Cold KV Ablation Pilot Report

## 1. 實驗目的

本報告針對以下問題進行驗證：

> 移除 Cold context / Cold KV 後，模型回答正確率會下降多少？

比較三種 context 保留策略：

- `full_kv`：保留完整 context。
- `hot_only`：保留前 4 個 Sink tokens + 最後 128 個 Recent tokens，移除中間 Cold context。
- `recent_only`：僅保留最後 128 個 Recent tokens。

實驗採用 text-level ablation：在 prefill 前移除對應 context（不是直接操作模型內部 `past_key_values`）；因此結果用於驗證 Cold context 被移除後的 accuracy 趨勢。

## 2. 實驗資料與類型

共 40 筆 synthetic pilot samples，類型分布如下：

- `local`：10 筆
- `early_recall`：10 筆
- `middle_recall`：10 筆
- `comparison`：10 筆

本次報告之 **正式 primary result 僅使用 30 筆**，由下列組成：

- `local`：10 筆
- `long_range_recall`（early_recall + middle_recall）：20 筆

`comparison`（10 筆）視為 secondary analysis，不納入 primary accuracy 與主要圖表。

## 3. 實驗設定

以下為本次正式 pilot 的設定：

```
model_name = TinyLlama/TinyLlama-1.1B-Chat-v1.0
sink_size = 4
recent_window = 128
max_input_tokens = 900
max_new_tokens = 32
device = cuda
dtype = float16
do_sample = False
num_beams = 1
```

說明：初版曾使用 `max_new_tokens = 16`，後來在 audit 中發現多筆輸出遭到 generation truncation（被截斷）。為了最小化因生成長度限制導致的誤判，維持其它參數不變，僅將 `max_new_tokens` 提高至 32。最終正式 pilot 結果位於：

`outputs/cold_kv_ablation_tinyllama_full40_v3_max32`

（初版 v2，`max_new_tokens=16`，保留作為 sensitivity check 不刪除）

## 4. 評估規則與資料驗證

- Accuracy denominator 採用固定規則：僅計入那些在 full truncated context 中答案仍存在（`answer_in_truncated_context = True`）且樣本具有 Cold region（`has_cold_region = True`）的資料。
- 三種 setting 使用相同 denominator，不會因為答案在 `hot_only`/`recent_only` 被移除而排除該 sample；也就是 primary 比較是在相同可評估樣本集合上進行。
- 已驗證 context 中答案可見性（raw counts）：
  - full_kv：答案存在於 context 的樣本為 40/40
  - hot_only：答案存在於 context 的樣本為 10/40
  - recent_only：答案存在於 context 的樣本為 10/40
- `comparison` 類型使用較嚴格的 comparison-specific evaluator（audit 發現原先的 substring matching 會造成誤判），因此 `comparison` 10 筆被視為 secondary analysis，不納入 primary result。

## 5. Primary Result

以下表格為 TinyLlama v3（`outputs/cold_kv_ablation_tinyllama_full40_v3_max32`）之 primary 結果。

| Evaluation group | Full KV | Hot-only | Recent-only |
|---|---:|---:|---:|
| Local (n=10) | 1.00 | 1.00 | 1.00 |
| Long-range recall (n=20) | 1.00 | 0.00 | 0.00 |
| Overall primary (n=30) | 1.00 | 0.3333 | 0.3333 |

Accuracy drop 表：

| Evaluation group | Full → Hot-only drop | Full → Recent-only drop |
|---|---:|---:|
| Local | 0.00 | 0.00 |
| Long-range recall | 1.00 | 1.00 |

嵌入或引用的正式圖表（primary charts，v3）：

- [accuracy_primary_by_group.png](outputs/cold_kv_ablation_tinyllama_full40_v3_max32/accuracy_primary_by_group.png)

  ![accuracy_primary_by_group](outputs/cold_kv_ablation_tinyllama_full40_v3_max32/accuracy_primary_by_group.png)

- [accuracy_primary_drop_by_group.png](outputs/cold_kv_ablation_tinyllama_full40_v3_max32/accuracy_primary_drop_by_group.png)

  ![accuracy_primary_drop_by_group](outputs/cold_kv_ablation_tinyllama_full40_v3_max32/accuracy_primary_drop_by_group.png)

（上述圖表位於 `outputs/cold_kv_ablation_tinyllama_full40_v3_max32/`）

## 6. Generation Length Sensitivity Check

簡短說明 v2 與 v3 差異：

- v2：`max_new_tokens = 16`（pilot v2，保留作為 sensitivity check）
- v3：`max_new_tokens = 32`（正式 pilot）

結果比較表：

| Group | v2 Full | v2 Hot | v2 Recent | v3 Full | v3 Hot | v3 Recent |
|---|---:|---:|---:|---:|---:|---:|
| Local | 1.00 | 0.80 | 0.90 | 1.00 | 1.00 | 1.00 |
| Long-range recall | 0.95 | 0.00 | 0.00 | 1.00 | 0.00 | 0.00 |

結論：

- v2 的 local accuracy drop 主要受到 generation truncation（max_new_tokens=16）影響；部分 sample 在 v2 中的生成被截斷導致錯誤判定。
- v3 提升 generation length（32 tokens）後，local 三種 setting 的 accuracy 恢復至 1.00。
- long-range recall 的趨勢在 v2 與 v3 中一致：完整 context 明顯優於 `hot_only` 與 `recent_only`（表示 long-range evidence 位於被移除的 Cold region）。

## 7. 結論

1. 對於 `local` request，當答案位於 recent context 時，移除 Cold context 對 accuracy 沒有明顯影響（在本資料集與設定下三種 setting 的 local accuracy 均為 1.00）。
2. 對於 long-range factual recall（early / middle evidence），當答案位於 Cold region 時，移除 Cold context 會使 accuracy 從 1.00 降至 0.00（full_kv vs hot_only/recent_only）。
3. 因此 Cold KV 不適合直接全部丟棄；系統應支援針對 long-range request 的 selective Cold-KV retrieval（或保留可查詢的 Cold tier）。
4. `hot_only` 與 `recent_only` 在本實驗中結果相同，僅代表在 `sink_size=4` 與本資料集下的 early evidence 無法被保留；不可由此直接推論 attention sink 機制沒有價值。

## 8. 限制與下一步

限制：

- 僅 40 筆人工設計的 synthetic pilot samples；primary analysis 僅 30 筆。
- 使用 TinyLlama 1.1B 作為 sanity-check model；尚未在 instruction-tuned 7B 類模型上重跑。
- 採用 text-level context ablation（在 prefill 前移除 context），不是直接做 `past_key_values` 的 slicing，因此仍需驗證結果是否能延伸至真實 KV-cache 操作。
- `comparison` 題容易受到 guessing 與選項語句影響，故採用獨立 secondary analysis。

下一步建議：

- 使用相同資料、prompt、evaluator 與 `max_new_tokens=32` 設定，在 instruction-tuned 7B target model（如 Llama-2-7B 或相當級別）上重跑以驗證結論。
- 進一步實作 real KV-cache slicing（保留 Sink + Recent 的 past_key_values），驗證 text-level ablation 結論是否能延伸到實際 KV management。

## Artifacts / Reproducibility

可重現之檔案／路徑：

- `data/samples_pilot_40_with_answers.jsonl`
- `run_cold_kv_ablation.py`
- `outputs/cold_kv_ablation_gpt2_full40_v2`
- `outputs/cold_kv_ablation_tinyllama_full40_v2`
- `outputs/cold_kv_ablation_tinyllama_full40_v3_max32`

---

報告生成時間：2026-06-20
