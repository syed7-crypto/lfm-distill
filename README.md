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
