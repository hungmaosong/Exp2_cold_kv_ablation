# Experiment 2：Cold KV Ablation Accuracy Study

## 1. 實驗目的

本實驗的目的是回答老師提出的問題：

```text
移除 Cold KV 之後，對模型 accuracy 的影響有多大？
```

具體來說，本實驗要比較模型在不同 KV cache / context 使用策略下的回答正確率：

1. 使用完整 context / 完整 KV cache 的 `full_kv` baseline。
2. 只保留 Sink tokens + Recent tokens，移除中間 Cold tokens / Cold KV 的 `hot_only` setting。
3. 只保留 Recent tokens，不保留 Sink tokens 的 `recent_only` setting。
4. 比較這些 settings 在 `local` request 和 `long_range` request 上的 accuracy 差異。

本實驗希望觀察：

1. 對於 `local` request，移除 Cold KV 是否影響不大。
2. 對於 `long_range` request，移除 Cold KV 是否造成明顯 accuracy drop。
3. Cold KV 是否不能直接丟棄，而應該保留在外部 memory tier，並在需要時 selective retrieval。

---

## 2. 實驗核心想法

本實驗使用同一批 samples，在不同 setting 下進行推論，並比較模型回答是否正確。

主要比較方法如下：

| Setting       | 說明                                               |
| ------------- | ------------------------------------------------ |
| `full_kv`     | 使用完整 context，作為 accuracy upper bound             |
| `hot_only`    | 只保留 Sink tokens 和 Recent tokens，移除中間 Cold tokens |
| `recent_only` | 只保留 Recent tokens，不保留 Sink tokens，作為額外對照組        |

其中：

```text
Hot KV = Sink KV + Recent KV
Cold KV = Sink KV 和 Recent KV 中間 tokens 對應的 KV cache
```

若 `hot_only` 相比 `full_kv` accuracy 明顯下降，代表 Cold KV 對某些任務仍然重要，不能直接丟棄。

若 `hot_only` 在 `local` request 上 accuracy 接近 `full_kv`，但在 `long_range` request 上 accuracy 明顯下降，代表不同 request 對 Cold KV 的需求不同，支援 request-aware Cold-KV retrieval 的設計方向。

---

## 3. 重要實作策略

### 3.1 第一版採用 text-level Hot-only ablation

第一版請先採用較穩定、容易實作的方式：

```text
full_kv:
    context + query

hot_only:
    sink_text + recent_text + query

recent_only:
    recent_text + query
```

也就是說，`hot_only` 不直接修改模型內部的 `past_key_values`，而是重新建構輸入 prompt，只讓模型看到 Sink tokens 和 Recent tokens。

這樣做的原因是：

1. 可以保證 Cold tokens 完全沒有進入模型。
2. 可以避免 Hugging Face 不同模型在 `past_key_values` slicing、position ids、attention mask 上的不相容問題。
3. 可以穩定量測「移除 Cold context / Cold KV 後，accuracy 會下降多少」。

這個方法是保守的 ablation baseline，可能會比實際 decode-time KV removal 更嚴格，因為 Cold tokens 在 prefill 階段也完全被移除。

### 3.2 第一版不直接做 KV-cache slicing

第一版不需要實作以下進階方法：

```text
先 full prefill
再切 past_key_values，只保留 Sink KV + Recent KV
接著進行 answer generation
```

KV-cache slicing 可能涉及：

```text
position ids
RoPE cache position
attention mask
past_key_values shape
不同模型的 cache 實作差異
```

因此請不要把 KV-cache slicing 作為第一版必要功能。

---

## 4. 輸入資料

本實驗沿用 Experiment 1 的資料：

```text
samples_pilot_40.jsonl
```

但為了計算 accuracy，每筆 sample 需要包含 ground-truth answer。

建議建立新檔案：

```text
data/samples_pilot_40_with_answers.jsonl
```

每筆 sample 格式如下：

```json
{
  "id": "sample_001",
  "context": "long context text ...",
  "query": "question ...",
  "type": "local",
  "answer": "ground truth answer",
  "aliases": ["acceptable answer 1", "acceptable answer 2"]
}
```

欄位說明：

| 欄位        | 說明                     |
| --------- | ---------------------- |
| `id`      | sample ID              |
| `context` | 長上下文內容                 |
| `query`   | 問題                     |
| `type`    | `local` 或 `long_range` |
| `answer`  | 標準答案                   |
| `aliases` | 可接受答案，若沒有可留空陣列         |

---

## 5. Ground-truth answer 準備方式

如果原始 `samples_pilot_40.jsonl` 尚未包含 `answer` 欄位，請先產生一份 answer template：

```text
data/samples_pilot_40_answer_template.jsonl
```

template 格式如下：

```json
{
  "id": "sample_001",
  "context": "long context text ...",
  "query": "question ...",
  "type": "local",
  "answer": "",
  "aliases": [],
  "answer_status": "needs_manual_check"
}
```

注意：

1. 不要讓程式隨機猜測答案。
2. 不要使用模型生成的答案當作 ground truth。
3. 若答案可以從 context 中明確抽取，可以先填入候選答案，但必須標記 `answer_status = "needs_manual_check"`。
4. 最終正式實驗應使用人工檢查過的 `samples_pilot_40_with_answers.jsonl`。
5. 若 `answer` 和 `aliases` 皆為空，該 sample 不可計入 accuracy denominator。

若原始資料中的答案是明確字串，例如 secret code、系統名稱、數字、關鍵詞，則可用簡單規則輔助抽取候選答案，但仍需要人工檢查。

---

## 6. 模型與執行設定

本實驗使用 Hugging Face Transformers 和 PyTorch 實作。

為了讓 Experiment 2 能夠和 Experiment 1 對照，本實驗預設沿用 Experiment 1 的主要設定：

```text
sink_size = 4
recent_window = 128
max_input_tokens = 900
max_new_tokens = 32
device = cuda
```

其中：

| 參數                       | 說明                                            |
| ------------------------ | --------------------------------------------- |
| `sink_size = 4`          | 代表保留 context 開頭 4 個 tokens 作為 Sink tokens     |
| `recent_window = 128`    | 代表保留 context 最後 128 個 tokens 作為 Recent tokens |
| `max_input_tokens = 900` | 代表每筆 sample 的完整 prompt token 數上限              |
| `max_new_tokens = 32`    | 代表每筆 sample 最多生成 32 個 tokens                  |
| `device = cuda`          | 代表使用 GPU 執行                                   |

注意：在初期的 pilot run 我們曾使用 `max_new_tokens = 16`，但觀察到多筆 sample 的生成被截斷（generation truncation），導致模型回傳不完整答案並低估 accuracy。經過 sensitivity check（保留該 v2 結果作為比較），正式報告改採 `max_new_tokens = 32` 作為 canonical 設定以避免截斷偏誤；請保留 v2 輸出作為 sensitivity check，不要刪除。

本實驗不需要使用 Experiment 1 的 `top_k`，因為 Experiment 2 主要評估 accuracy drop，而不是觀察 top-k hot chunks。

`chunk_size = 64` 可作為 optional 參數保留，但第一版 text-level ablation 不需要依照 chunk 移除 KV。第一版主要比較：

```text
full_kv     = 使用完整 context
hot_only    = 只保留 Sink tokens + Recent tokens
recent_only = 只保留 Recent tokens
```

### 6.1 Debug 模型

初期請先用：

```text
gpt2
```

目的：

1. 確認資料讀取、prompt construction、generation、evaluation 流程可以正常執行。
2. 確認 CSV 和 summary 輸出正確。
3. 降低 GPU memory 壓力，方便除錯。

注意：GPT-2 不是 instruction-tuned model，因此 accuracy 不一定有研究意義。GPT-2 主要用於 debug pipeline。

### 6.2 Sanity check 模型

接著可使用：

```text
TinyLlama/TinyLlama-1.1B-Chat-v1.0
```

目的：

1. 使用較接近 LLaMA 架構的小模型進行 sanity check。
2. 確認方法不只在 GPT-2 上能跑。
3. 觀察 local / long_range 的 accuracy drop 是否出現合理趨勢。

### 6.3 目標模型

後續目標模型為：

```text
meta-llama/Llama-2-7b-hf
```

注意：

1. LLaMA-2 7B 在 RTX 5080 16GB 上可能有 VRAM 壓力。
2. `meta-llama/Llama-2-7b-hf` 是 gated model，執行環境需要 Hugging Face access token。
3. 請先用 `gpt2` 和 TinyLlama 確認流程，再嘗試 LLaMA-2 7B。
4. 若 LLaMA-2 7B 無法載入，可先以 TinyLlama 結果作為 sanity result。

---

## 7. Prompt construction

對每筆 sample，原始資料有：

```text
context
query
```

請使用固定 prompt template 產生模型輸入。

建議 template：

```text
Context:
{context}

Question:
{query}

Answer:
```

### 7.1 `full_kv` prompt

使用完整 context：

```text
Context:
{full_context}

Question:
{query}

Answer:
```

### 7.2 `hot_only` prompt

先對 `context` tokenize，根據 token position 切出：

```text
Sink tokens = 前 sink_size 個 context tokens
Recent tokens = 最後 recent_window 個 context tokens
Cold tokens = Sink tokens 和 Recent tokens 中間的 tokens
```

`hot_only` prompt 只保留 Sink tokens 和 Recent tokens：

```text
Context:
{sink_text}

{recent_text}

Question:
{query}

Answer:
```

正式實驗中，請不要在 prompt 中加入以下人工標記：

```text
[... Cold context removed ...]
```

原因是該標記會明確告訴模型中間內容被移除，可能造成模型傾向回答資訊不足，進而低估 `hot_only` accuracy。

若需要 debug，可以透過 optional argument 控制：

```text
--add-removed-marker
```

但預設值必須是：

```text
add_removed_marker = false
```

正式 accuracy evaluation 應使用沒有 removed marker 的 prompt。

### 7.3 `recent_only` prompt

`recent_only` prompt 只保留 Recent tokens：

```text
Context:
{recent_text}

Question:
{query}

Answer:
```

### 7.4 Context 太短的處理

若 context token 數量小於或等於：

```text
sink_size + recent_window
```

則此 sample 沒有明確 Cold region。

請使用以下規則：

```text
has_cold_region = false
hot_only_context = full_context
```

請不要直接做：

```text
sink_text + recent_text
```

因為 sink tokens 和 recent tokens 會重疊，導致部分 context 被重複放入 prompt。

若 context token 數量大於：

```text
sink_size + recent_window
```

則使用：

```text
has_cold_region = true
hot_only_context = sink_text + recent_text
```

所有 samples 仍然要輸出到 `predictions.csv`，但主實驗的 Cold-KV accuracy drop 建議只統計：

```text
evaluable = true
has_cold_region = true
answer_in_truncated_context = true
```

### 7.5 max_input_tokens 處理

本實驗需要支援：

```text
max_input_tokens = 900
```

為了和 Experiment 1 對齊，請在建立 prompt 時限制最大輸入 token 數。

建議做法：

1. 先 tokenize `query` 和 prompt template。
2. 計算 context 可用 token 長度。
3. 將 context 截斷到可用長度。
4. 再根據截斷後的 context 建立 `full_kv`、`hot_only`、`recent_only` prompt。
5. 確保最後完整 prompt 的 token 數不超過 `max_input_tokens`。

若因為 query / template 太長導致超過 `max_input_tokens`，請優先保留：

```text
Question:
{query}

Answer:
```

再縮短 context。

### 7.6 截斷後答案檢查

在套用 `max_input_tokens` 並取得 truncated context 後，必須檢查 ground-truth answer 是否仍然存在於 truncated context 中。

請做以下檢查：

```text
answer_in_truncated_context =
    normalized_answer in normalized_truncated_context
    or any(normalized_alias in normalized_truncated_context for alias in normalized_aliases)
```

若 `answer` 和 `aliases` 皆為空，則：

```text
answer_in_truncated_context = false
evaluable = false
```

若答案不在 truncated context 中，則：

```text
answer_in_truncated_context = false
evaluable = false
```

這類 sample 仍然可以執行 generation 並寫入 `predictions.csv`，但不可計入 accuracy denominator。

原因是如果答案在截斷時已經被移除，則 `full_kv` baseline 也沒有完整資訊，這樣的結果不能用來衡量 Cold KV removal 的影響。

---

## 8. 程式需求與檔案結構

請實作主要程式：

```text
run_cold_kv_ablation.py
```

此程式負責：

1. 讀取資料。
2. 載入 Hugging Face causal language model。
3. 根據 setting 建立 prompt。
4. 執行 deterministic generation。
5. 儲存每筆 sample 的模型回答。
6. 根據 ground-truth answer 評估正確性。
7. 輸出 CSV、summary 和圖表。

請額外實作：

```text
prepare_answer_template.py
```

此程式負責：

1. 讀取原始 `samples_pilot_40.jsonl`。
2. 若 sample 缺少 `answer` 欄位，則補上空字串。
3. 若 sample 缺少 `aliases` 欄位，則補上空陣列。
4. 若 sample 缺少 `answer_status`，則補上 `needs_manual_check`。
5. 輸出 `samples_pilot_40_answer_template.jsonl`。

建議資料夾結構如下：

```text
exp2_cold_kv_ablation/
├── EXP2_cold_kv_ablation.md
├── run_cold_kv_ablation.py
├── prepare_answer_template.py
├── requirements.txt
├── data/
│   ├── samples_pilot_40.jsonl
│   ├── samples_pilot_40_answer_template.jsonl
│   └── samples_pilot_40_with_answers.jsonl
└── outputs/
    └── cold_kv_ablation/
        ├── predictions.csv
        ├── accuracy_summary.csv
        ├── accuracy_by_type.csv
        ├── accuracy_drop.csv
        ├── accuracy_drop_by_type.csv
        ├── accuracy_by_setting.png
        ├── accuracy_by_type.png
        └── accuracy_drop_by_type.png
```

請優先確保程式可以正確執行與輸出結果，不需要先做效能最佳化。

---

## 9. Command-line arguments

請讓 `run_cold_kv_ablation.py` 支援以下 command-line arguments：

```bash
python run_cold_kv_ablation.py \
  --model-name gpt2 \
  --input data/samples_pilot_40_with_answers.jsonl \
  --output-dir outputs/cold_kv_ablation_gpt2 \
  --sink-size 4 \
  --recent-window 128 \
  --max-input-tokens 900 \
  --max-new-tokens 32 \
  --device cuda
```

參數說明：

| 參數                     | 預設值                                        | 說明                                                |
| ---------------------- | ------------------------------------------ | ------------------------------------------------- |
| `--model-name`         | `gpt2`                                     | Hugging Face model name                           |
| `--input`              | `data/samples_pilot_40_with_answers.jsonl` | 輸入資料                                              |
| `--output-dir`         | `outputs/cold_kv_ablation`                 | 輸出資料夾                                             |
| `--sink-size`          | `4`                                        | Sink tokens 數量，沿用 Experiment 1                    |
| `--recent-window`      | `128`                                      | Recent tokens 數量，沿用 Experiment 1                  |
| `--max-input-tokens`   | `900`                                      | 完整 prompt 的最大 token 數，沿用 Experiment 1             |
| `--max-new-tokens`     | `16`                                       | 每筆 sample 最多生成 token 數，沿用 Experiment 1            |
| `--device`             | `cuda`                                     | 執行裝置，可為 `cuda` 或 `cpu`                            |
| `--settings`           | `full_kv,hot_only,recent_only`             | 要執行哪些 settings                                    |
| `--limit`              | `null`                                     | 只跑前 N 筆資料，用於 debug                                |
| `--dtype`              | `float16`                                  | 模型 dtype，可為 `float16`、`bfloat16`、`float32`        |
| `--add-removed-marker` | `false`                                    | 是否在 debug prompt 中加入 removed marker，正式實驗預設為 false |
| `--seed`               | `42`                                       | 固定 random seed                                    |

請確保程式會自動建立 output directory。

本實驗不需要 `top_k` 參數，因為不分析 top-k hot chunks。

`chunk_size` 可暫時不加入第一版，除非後續要做 chunk-level ablation。

---

## 10. Generation setting

為了讓不同 settings 的結果可比較，請使用 deterministic generation。

建議設定：

```text
do_sample = false
num_beams = 1
```

請不要依賴：

```text
temperature = 0
```

因為在 Hugging Face `generate()` 中，當 `do_sample = false` 時，`temperature` 和 `top_p` 通常不需要，部分版本可能出現 warning 或不一致行為。

請確保不同 settings 使用相同 generation parameters。

實作時請加入：

```python
model.eval()
torch.no_grad()
```

並固定 random seed：

```python
torch.manual_seed(seed)
```

若使用 CUDA，也建議加入：

```python
torch.cuda.manual_seed_all(seed)
```

對 GPT-2 類模型，請設定：

```python
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id
```

生成後，請只保留模型在 prompt 之後新生成的文字，作為 prediction。

---

## 11. Accuracy evaluation

本實驗主要使用 answer matching 來計算 accuracy。

### 11.1 Normalization

在比較 prediction 和 ground-truth answer 前，請先做 normalize：

1. 轉成 lowercase。
2. 移除前後空白。
3. 移除多餘空白。
4. 可選：移除標點符號。

建議實作 function：

```python
def normalize_text(text):
    text = text.lower().strip()
    text = collapse_multiple_spaces(text)
    text = remove_punctuation(text)
    return text
```

### 11.2 Empty answer handling

正式計算 accuracy 前，必須先處理空答案。

請先 normalize：

```text
normalized_answer
normalized_aliases
```

並移除所有空字串。

若 `answer` 和 `aliases` 經過 normalization 後皆為空，則：

```text
evaluable = false
correct = false
```

此 sample 不可計入 accuracy denominator。

注意：不可直接使用以下判斷：

```python
normalized_answer in normalized_prediction
```

因為當 `normalized_answer = ""` 時：

```python
"" in normalized_prediction
```

永遠會是 true，會導致所有空答案樣本被誤判為正確。

### 11.3 Correctness rule

若 sample 滿足：

```text
evaluable = true
answer_in_truncated_context = true
```

則使用以下規則判斷 correctness：

```text
correct =
    normalized_answer in normalized_prediction
    or any(normalized_alias in normalized_prediction for normalized_alias in normalized_aliases)
```

其中：

1. 空的 `answer` 不參與 matching。
2. 空的 alias 不參與 matching。
3. 若所有答案欄位皆為空，該 sample 不可計入 accuracy。
4. 若答案在 truncated context 中已不存在，該 sample 不可計入 accuracy。

### 11.4 Main accuracy filter

主實驗 accuracy 建議只統計：

```text
evaluable = true
answer_in_truncated_context = true
has_cold_region = true
```

原因：

1. `evaluable = false` 代表沒有可用 ground truth。
2. `answer_in_truncated_context = false` 代表答案在截斷後已不存在，不能衡量 ablation 影響。
3. `has_cold_region = false` 代表該 sample 沒有明確 Cold region，不能衡量 Cold KV removal。

程式仍可另外輸出 all-sample accuracy 作為 debug，但主結果應以 filtered samples 為準。

### 11.5 指標

請計算：

| 指標                 | 說明                                           |
| ------------------ | -------------------------------------------- |
| `accuracy`         | 正確 samples / 可評估 samples                     |
| `accuracy_by_type` | 分別計算 `local` 和 `long_range` accuracy         |
| `accuracy_drop`    | `full_kv accuracy - target_setting accuracy` |
| `num_correct`      | 正確數量                                         |
| `num_total`        | 可評估總數                                        |
| `num_all_samples`  | 原始總樣本數                                       |
| `num_evaluable`    | 可計入 accuracy 的樣本數                            |

---

## 12. 輸出檔案格式

### 12.1 `predictions.csv`

每一列代表一筆 sample 在某個 setting 下的輸出。

欄位：

```text
sample_id,
type,
setting,
has_cold_region,
evaluable,
answer_in_truncated_context,
original_context_token_count,
truncated_context_token_count,
cold_token_count,
prompt_token_count,
output_text,
answer,
aliases,
correct
```

欄位說明：

| 欄位                              | 說明                                 |
| ------------------------------- | ---------------------------------- |
| `sample_id`                     | sample ID                          |
| `type`                          | `local` 或 `long_range`             |
| `setting`                       | `full_kv`、`hot_only`、`recent_only` |
| `has_cold_region`               | 是否存在 Cold region                   |
| `evaluable`                     | 是否可計入 accuracy                     |
| `answer_in_truncated_context`   | 答案是否仍存在於截斷後 context                |
| `original_context_token_count`  | 原始 context token 數                 |
| `truncated_context_token_count` | 截斷後 context token 數                |
| `cold_token_count`              | Cold region token 數                |
| `prompt_token_count`            | 該 setting 下 prompt token 數量        |
| `output_text`                   | 模型生成答案                             |
| `answer`                        | 標準答案                               |
| `aliases`                       | 可接受答案                              |
| `correct`                       | 是否答對                               |

---

### 12.2 `accuracy_summary.csv`

每一列代表一個 setting 的整體 accuracy。

欄位：

```text
setting, num_total, num_correct, accuracy
```

其中 `num_total` 應使用主實驗 filter 後的可評估樣本：

```text
evaluable = true
answer_in_truncated_context = true
has_cold_region = true
```

---

### 12.3 `accuracy_by_type.csv`

每一列代表一個 setting 在某個 request type 上的 accuracy。

欄位：

```text
setting, type, num_total, num_correct, accuracy
```

---

### 12.4 `accuracy_drop.csv`

比較各 setting 相對於 `full_kv` 的 accuracy drop。

欄位：

```text
setting, full_kv_accuracy, setting_accuracy, accuracy_drop
```

其中：

```text
accuracy_drop = full_kv_accuracy - setting_accuracy
```

`full_kv` 自己的 accuracy drop 可為：

```text
0
```

---

### 12.5 `accuracy_drop_by_type.csv`

比較各 setting 在不同 request type 上，相對於 `full_kv` 的 accuracy drop。

欄位：

```text
setting, type, full_kv_accuracy, setting_accuracy, accuracy_drop
```

---

### 12.6 Optional debug output

可額外輸出：

```text
prompt_preview.csv
```

欄位：

```text
sample_id, setting, prompt_text
```

用途是確認 prompt construction 是否正確。

若 prompt 太長，可只輸出前後片段：

```text
sample_id, setting, prompt_head, prompt_tail
```

---

## 13. 圖表輸出

請至少產生以下三張圖表。

### 13.1 `accuracy_by_setting.png`

用途：

```text
比較 full_kv、hot_only、recent_only 的整體 accuracy。
```

X-axis：

```text
setting
```

Y-axis：

```text
accuracy
```

---

### 13.2 `accuracy_by_type.png`

用途：

```text
比較不同 setting 在 local / long_range request 上的 accuracy。
```

X-axis：

```text
setting
```

Y-axis：

```text
accuracy
```

Group / color：

```text
type
```

---

### 13.3 `accuracy_drop_by_type.png`

用途：

```text
觀察 hot_only / recent_only 相對 full_kv 的 accuracy drop。
```

X-axis：

```text
setting
```

Y-axis：

```text
accuracy_drop
```

Group / color：

```text
type
```

---

## 14. Answer template script

請實作：

```text
prepare_answer_template.py
```

用途：

1. 讀取原始 `samples_pilot_40.jsonl`。
2. 若 sample 缺少 `answer` 欄位，則補上空字串。
3. 若 sample 缺少 `aliases` 欄位，則補上空陣列。
4. 若 sample 缺少 `answer_status`，則補上 `needs_manual_check`。
5. 輸出 `samples_pilot_40_answer_template.jsonl`。

執行範例：

```bash
python prepare_answer_template.py \
  --input data/samples_pilot_40.jsonl \
  --output data/samples_pilot_40_answer_template.jsonl
```

注意：

```text
prepare_answer_template.py 不要自動亂猜答案。
```

`prepare_answer_template.py` 只負責補齊欄位，不負責正式判斷答案是否正確。

---

## 14.1 TinyLlama v3 正式 pilot（canonical）

正式 pilot 輸出位置：

```
outputs/cold_kv_ablation_tinyllama_full40_v3_max32
```

重要說明：

- 正式 `max_new_tokens` 已採用 `32`（原因：初版 `16` tokens 出現 generation truncation，導致部分答案被截斷，因此正式 accuracy 使用 `32`）。
- 初版以 `max_new_tokens = 16` 所產生的結果（outputs/cold_kv_ablation_tinyllama_full40_v2）保留作為 `max_new_tokens` 敏感性檢查（sensitivity check），請勿刪除該資料夾。

Primary / Secondary 定義：

- Primary samples：`local`（10 samples）與 `long_range_recall`（early_recall + middle_recall，共 20 samples），合計 30 samples，用於主實驗的 accuracy 與圖表（`accuracy_summary.csv`、`accuracy_by_type.csv`、`accuracy_drop_by_type.png` 等均只納入 primary samples）。
- Comparison samples（10 samples）：視為 secondary analysis，不納入 primary accuracy 或主要圖表，但可額外報告於 `comparison_accuracy.csv` 或分析附錄。

TinyLlama v3（`outputs/cold_kv_ablation_tinyllama_full40_v3_max32`）主結果摘要（primary）：

- local: `full_kv = 1.0`, `hot_only = 1.0`, `recent_only = 1.0`
- long_range_recall: `full_kv = 1.0`, `hot_only = 0.0`, `recent_only = 0.0`
- overall primary (30 samples): `full_kv = 1.0`, `hot_only = 0.3333`, `recent_only = 0.3333`

備註：v2（`max_new_tokens=16`）保留作為敏感性檢查，以便追蹤 generation-length 對結果的影響。


## 15. 執行範例

### 15.1 產生 answer template

```bash
python prepare_answer_template.py \
  --input data/samples_pilot_40.jsonl \
  --output data/samples_pilot_40_answer_template.jsonl
```

接著人工檢查並填入 `answer` / `aliases`，另存成：

```text
data/samples_pilot_40_with_answers.jsonl
```

---

### 15.2 GPT-2 debug run

```bash
python run_cold_kv_ablation.py \
  --model-name gpt2 \
  --input data/samples_pilot_40_with_answers.jsonl \
  --output-dir outputs/cold_kv_ablation_gpt2 \
  --sink-size 4 \
  --recent-window 128 \
  --max-input-tokens 900 \
  --max-new-tokens 32 \
  --device cuda \
  --limit 5
```

---

### 15.3 TinyLlama sanity check

```bash
python run_cold_kv_ablation.py \
  --model-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --input data/samples_pilot_40_with_answers.jsonl \
  --output-dir outputs/cold_kv_ablation_tinyllama \
  --sink-size 4 \
  --recent-window 128 \
  --max-input-tokens 900 \
  --max-new-tokens 32 \
  --device cuda
```

---

### 15.4 LLaMA-2 7B target run

```bash
python run_cold_kv_ablation.py \
  --model-name meta-llama/Llama-2-7b-hf \
  --input data/samples_pilot_40_with_answers.jsonl \
  --output-dir outputs/cold_kv_ablation_llama2_7b \
  --sink-size 4 \
  --recent-window 128 \
  --max-input-tokens 900 \
  --max-new-tokens 32 \
  --device cuda
```

若 LLaMA-2 7B 因為 gated access 或 VRAM 不足而無法執行，請先完成 GPT-2 debug 和 TinyLlama sanity check。

---

## 16. 完成標準

本實驗完成後，至少需要滿足以下條件：

1. 可以讀取 `samples_pilot_40_with_answers.jsonl`。
2. 可以執行 `full_kv`、`hot_only`、`recent_only` 三種 settings。
3. 可以使用至少一個 Hugging Face causal language model 成功生成答案。
4. 可以正確處理 context token truncation。
5. 可以正確處理短 context，避免 sink / recent overlap 重複。
6. 可以正確排除空答案 sample，避免 `"" in prediction` 誤判。
7. 可以檢查 answer 是否仍在 truncated context 中。
8. 可以輸出 `predictions.csv`。
9. 可以輸出 `accuracy_summary.csv`。
10. 可以輸出 `accuracy_by_type.csv`。
11. 可以輸出 `accuracy_drop.csv` 和 `accuracy_drop_by_type.csv`。
12. 可以產生 accuracy 相關圖表。
13. 程式支援 `--model-name`、`--sink-size`、`--recent-window`、`--max-input-tokens`、`--max-new-tokens` 等參數。
14. 程式碼清楚、可讀，優先確保 correctness，不需要先做效能最佳化。

---

## 17. 結果解讀方式

實驗完成後，請觀察以下問題。

### 17.1 Overall accuracy drop

比較：

```text
full_kv accuracy
hot_only accuracy
recent_only accuracy
```

如果 `hot_only` accuracy 明顯低於 `full_kv`，代表 Cold KV / Cold context 不能直接丟棄。

---

### 17.2 Local vs Long-range

比較不同 request type：

```text
local
long_range
```

預期可能結果：

```text
local request:
    hot_only accuracy 接近 full_kv

long_range request:
    hot_only accuracy 明顯低於 full_kv
```

若出現這個結果，代表不同 request 對 Cold KV 的需求不同，支援 request-aware Cold-KV retrieval。

---

### 17.3 Sink KV 是否有幫助

比較：

```text
hot_only
recent_only
```

若 `hot_only` accuracy 高於 `recent_only`，代表保留 Sink KV 可能有幫助。

若 `hot_only` 和 `recent_only` 差異不大，代表在目前資料與模型設定下，Sink tokens 對 answer accuracy 的影響可能有限。

---

## 18. 最終研究問題對應

本實驗主要用來回答：

```text
移除 Cold KV 之後，模型 accuracy 會下降多少？
```

實驗結果將用來決定後續系統設計：

1. 如果移除 Cold KV 後 accuracy 幾乎不下降，代表在部分 local request 中，Hot KV 可能已足夠。
2. 如果移除 Cold KV 後 accuracy 明顯下降，代表 Cold KV 仍然重要，不能直接丟棄。
3. 如果 local request 和 long_range request 的 accuracy drop 不同，代表 request type 會影響 Cold KV 需求，支援 request-aware Cold-KV retrieval。
4. 若 Cold KV 對 long_range request 很重要，後續可以設計 queryable Cold-KV cache layer，將 Cold KV 放在 CXL-like memory 中，並透過 metadata / index / retrieval policy 選擇性取回。
