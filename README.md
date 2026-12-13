# LFM Distill

Generate validated training rows with OpenRouter and optionally fall back to
FreeLLMAPI.

## Run locally

Install dependencies with `pip install -r requirements.txt`, then set
`OPENROUTER_API_KEY` in `.env` and run `python generate_data.py`. To enable the
FreeLLMAPI fallback, also set `FREELLMAPI_KEY` and `FREELLMAPI_BASE_URL`.
`FREELLMAPI_BASE_URL` must be reachable from the machine running this script.

The script appends rows to `dataset.jsonl` by default. Set `DATASET_PATH` to use
a different output file.

## Deploy on Render

1. Push this repository to a Git provider connected to Render.
2. Create a Blueprint in Render using the repository's `render.yaml`.
3. Enter `OPENROUTER_API_KEY`, `FREELLMAPI_KEY`, and `FREELLMAPI_BASE_URL` when
   prompted. The FreeLLMAPI URL must be reachable from Render; `localhost` only
   works if FreeLLMAPI runs in the same service.
4. Deploy the background worker. It writes the dataset to the attached
   persistent disk at `/var/data/dataset.jsonl`.

The Blueprint uses a paid worker plan because Render persistent disks require a
paid service. The worker runs a batch of up to 1,000 valid new rows and exits;
restart or redeploy it to run another batch.
