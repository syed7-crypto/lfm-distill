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
3. Add `OPENROUTER_API_KEY` and, to enable the fallback, `FREELLMAPI_KEY` in the
   service's environment. Set `FREELLMAPI_BASE_URL` if the default is not your
   FreeLLMAPI endpoint.
4. Deploy the web service. It starts generating up to 1,000 valid new rows and
   serves a JSON status response at `/`, `/health`, and `/status`.

The Render free tier has an ephemeral filesystem, so `dataset.jsonl` can be
lost when the service restarts or redeploys. Download or export the generated
file before then if you need to keep it. Free web services can also spin down
when idle; requests to the status endpoints wake them.
