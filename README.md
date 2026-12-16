# LFM Distill

End-to-end synthetic dataset generation and LoRA knowledge distillation pipeline
for fine-tuning [`LiquidAI/LFM2.5-1.2B-Instruct`](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
into a fast local CPU coding and tool-calling agent.

The distilled model outputs strict JSON with two keys—`"thought"` (brief
reasoning) and `"tool_call"` (`"name"` and `"arguments"`)—across four coding
agent tools: `read_file`, `search_code`, `edit_file`, and `run_tests`.

## v1 Benchmark Results (`n = 100` Unseen Eval Rows)

Evaluated locally on CPU via `llama-server` (`Q4_K_M` GGUF, `-t 4 -tb 8 -c 2048 -fa on`,
`temperature=0.1`, `top_k=50`, `repeat_penalty=1.05`) on a stratified 100-row
held-out split (`eval.jsonl`):

| Metric | Base `LFM2.5-1.2B` | Distilled v1 | Delta |
| :--- | :---: | :---: | :---: |
| **Valid JSON** | 42.0% | 100.0% | **+58.0%** |
| **Valid Schema** | 35.0% | 100.0% | **+65.0%** |
| **Tool Accuracy** | 10.0% | 59.0% | **+49.0%** |
| **Arg Keys Match** | 2.0% | 59.0% | **+57.0%** |
| **Avg Latency** | 2.47 s | 2.91 s | +0.44 s |
| **Speed (gen t/s)** | 30.2 t/s | 29.2 t/s | -1.0 t/s |

### Per-Tool Accuracy

| Tool | Eval Rows | Base `LFM2.5-1.2B` | Distilled v1 | Delta |
| :--- | :---: | :---: | :---: | :---: |
| `read_file` | 44 | 2.3% | 63.6% | **+61.3%** |
| `search_code` | 30 | 20.0% | 60.0% | **+40.0%** |
| `edit_file` | 16 | 0.0% | 56.2% | **+56.2%** |
| `run_tests` | 10 | 30.0% | 40.0% | **+10.0%** |

## Dataset & v1 Training Summary

- **Dataset (`1,000` rows):** Generated with schema validation (`TrainingRow`)
  and normalized prompt deduplication (`read_file`: 441, `search_code`: 295,
  `edit_file`: 162, `run_tests`: 102).
- **Stratified Split (`prepare_dataset.py`):**
  - `train.jsonl`: `900` ChatML rows (`read_file`: 397, `search_code`: 265,
    `edit_file`: 146, `run_tests`: 92).
  - `eval.jsonl`: `100` unseen rows (`read_file`: 44, `search_code`: 30,
    `edit_file`: 16, `run_tests`: 10).
- **LoRA Fine-Tuning & Export:** 16-bit LoRA via Unsloth (`r=16`,
  `lora_alpha=16`, `q_proj/k_proj/v_proj/out_proj/in_proj/w1/w2/w3`,
  `max_seq_length=1024`, 3 epochs, cosine LR `2e-4`, effective batch size 16)
  on a T4 GPU, merged and quantized to `Q4_K_M` GGUF (~731 MB).

## v2 Pipeline (Dynamic Schemas, Multi-Turn & Abstention)

v2 keeps the v1 dataset/checkpoint files intact and writes new data to
`dataset_v2.jsonl`. Assistant outputs now contain three keys:
`"thought"`, `"tool_call"` (or `null`), and `"response"` (or `null`).
The system prompt is rendered per row from the tool definitions in
`tools_catalog.py`, which defines 20 `train_eval` tools plus 6
`unseen_holdout` tools used only for zero-shot evaluation.

1. **Generate v2 data** (defaults to `dataset_v2.jsonl`; set
   `OPENROUTER_MODELS=model-a,model-b` to rotate teachers):

   ```sh
   python generate_data.py
   ```

2. **Prepare splits** (`train_v2.jsonl`, `eval_v2_known.jsonl`,
   `eval_v2_unseen.jsonl`). Pass `--v1` to reproduce the legacy split from
   `dataset.jsonl`:

   ```sh
   python prepare_dataset.py
   ```

3. **Benchmark v2** on known tools and unseen zero-shot tools:

   ```sh
   python benchmark.py --eval-file eval_v2_known.jsonl --tag "Distilled v2 known" --out bench_v2_known.json
   python benchmark.py --eval-file eval_v2_unseen.jsonl --tag "Distilled v2 unseen" --out bench_v2_unseen.json
   python benchmark.py --compare bench_v2_known.json bench_v2_unseen.json
   ```

   Reports include `valid_json_pct`, `valid_schema_pct`, `tool_accuracy_pct`,
   `full_args_valid_pct`, `abstention_accuracy_pct`, `multi_turn_accuracy_pct`,
   and `per_tool_accuracy_pct`.

## Prepare, Benchmark & Run Locally

1. **Create the stratified 900/100 train/eval split** from `dataset.jsonl`:

   ```sh
   python prepare_dataset.py
   ```

2. **Start `llama-server`** with either the base model or your fine-tuned
   `Q4_K_M` GGUF:

   ```sh
   llama-server -m models/lfm-distill-v1-q4_k_m.gguf -t 4 -tb 8 -c 2048 -fa on --port 8080
   ```

3. **Score and compare models** on `eval.jsonl`:

   ```sh
   python benchmark.py --tag "Distilled v1" --out bench_v1.json
   python benchmark.py --compare bench_base.json bench_v1.json
   ```

## Run Dataset Generator Locally

Install dependencies with `pip install -r requirements.txt`, then set
`OPENROUTER_API_KEY` in `.env` and run `python generate_data.py`. To enable the
FreeLLMAPI fallback, also set `FREELLMAPI_KEY` and `FREELLMAPI_BASE_URL`.
`FREELLMAPI_BASE_URL` must be reachable from the machine running this script.

The script appends rows to `dataset.jsonl` by default. Set `DATASET_PATH` to use
a different output file.

Run the Python test suite with:

```sh
python -m pytest
```

## Deploy on Render

1. Push this repository to a Git provider connected to Render.
2. Create a Blueprint in Render using the repository's `render.yaml`.
3. Add `OPENROUTER_API_KEY` and, to enable the fallback, `FREELLMAPI_KEY` in the
   service's environment. Set `FREELLMAPI_BASE_URL` if the default is not your
   FreeLLMAPI endpoint.
4. Follow the Cloudflare Worker setup below, then set `CLOUDFLARE_WORKER_URL`
   and `CLOUDFLARE_BACKUP_TOKEN` in the Render service environment. The
   Blueprint requires these values so Render cannot silently start without
   recovery enabled.
5. Deploy the web service. It restores the latest checkpoint before generation
   and serves JSON status at `/`, `/health`, and `/status`.

## Cloudflare KV backup and keepalive

The Cloudflare Worker stores the dataset and generator checkpoint in a
Cloudflare KV namespace after each accepted row. Its ten-minute Cron Trigger
also pings Render and repairs the stored snapshot if a previous per-row upload
failed. KV is eventually consistent, so a restore immediately after a write
can briefly return the previous checkpoint. The shared
`CLOUDFLARE_BACKUP_TOKEN` must be a long random secret and must match in both
services.

1. From `cloudflare_worker`, create the KV namespace:

   ```sh
   npx wrangler kv namespace create lfm-distill-state
   ```

   Copy the returned namespace `id` into `kv_namespaces[0].id` in
   `wrangler.jsonc`, replacing `REPLACE_WITH_KV_NAMESPACE_ID`.

2. Generate one long random token and use the same value for both services.
   Leave the `RENDER_BASE_URL` placeholder in `wrangler.jsonc` for now.
3. Deploy the Worker once, then add its secret:

   ```sh
   npx wrangler deploy
   npx wrangler secret put BACKUP_TOKEN
   ```

4. Create the Render service from the Blueprint. Set `CLOUDFLARE_WORKER_URL`
   to the deployed Worker URL, `CLOUDFLARE_BACKUP_TOKEN` to the same token,
   and provide the required provider API key.
5. After Render shows the service URL, replace the `RENDER_BASE_URL`
   placeholder in `wrangler.jsonc` with that URL and redeploy the Worker.

The Worker Cron may log failed keepalive requests until the Render service is
created and `RENDER_BASE_URL` is updated.

The ten-minute Cron request is intended to prevent Render's 15-minute idle
shutdown, but it is best-effort and cannot prevent independent Render restarts
or missed requests. If an immediate per-row upload fails, the Worker logs it
and the next Cron snapshot attempts to repair the checkpoint. A restart before
that repair can lose progress since the last successful KV write. The local
filesystem remains ephemeral; successful KV checkpoints are the durable copy.
Snapshots above 25 MiB are rejected by the Worker to stay within KV's value
size limit and so they cannot silently replace a valid smaller checkpoint.
