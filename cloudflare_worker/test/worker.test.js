import assert from "node:assert/strict";
import test from "node:test";
import worker, { SNAPSHOT_KEY, storeSnapshot } from "../src/index.js";

const token = "test-backup-token";

function makeSnapshot(revision = 1) {
  return {
    schema_version: 1,
    dataset: JSON.stringify({
      prompt: "Fix an empty list crash",
      thought: "Inspect the function before editing it.",
      tool_call: { name: "read_file", arguments: { path: "src/app.py" } },
    }) + "\n",
    checkpoint: {
      schema_version: 1,
      batch_id: "batch-test",
      target_valid_rows: 1000,
      saved: 1,
      attempts: 2,
      revision,
      completed: false,
    },
  };
}

function makeEnv(values = {}) {
  const data = new Map();
  return {
    BACKUP_TOKEN: token,
    RENDER_BASE_URL: "https://generator.example",
    DATASET_KV: {
      async get(key) {
        const entry = data.get(key);
        return entry === undefined ? null : entry.value;
      },
      async getWithMetadata(key) {
        const entry = data.get(key);
        return entry === undefined
          ? { value: null, metadata: null }
          : { value: entry.value, metadata: entry.metadata };
      },
      async put(key, value, options = {}) {
        data.set(key, {
          value: String(value),
          metadata: options.metadata || null,
        });
      },
    },
    ...values,
  };
}

test("checkpoint route authenticates and restores a validated snapshot", async () => {
  const env = makeEnv();
  const response = await worker.fetch(
    new Request("https://backup.example/checkpoint", {
      method: "POST",
      headers: {
        authorization: `Bearer ${token}`,
        "content-type": "application/json",
      },
      body: JSON.stringify(makeSnapshot()),
    }),
    env,
  );
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { stored: true });

  const restored = await worker.fetch(
    new Request("https://backup.example/restore", {
      headers: { authorization: `Bearer ${token}` },
    }),
    env,
  );
  assert.deepEqual((await restored.json()).snapshot, makeSnapshot());
  assert.equal(
    await env.DATASET_KV.get(SNAPSHOT_KEY),
    JSON.stringify(makeSnapshot()),
  );
});

test("protected routes reject unauthorized requests", async () => {
  const response = await worker.fetch(
    new Request("https://backup.example/restore"),
    makeEnv(),
  );
  assert.equal(response.status, 401);
});

test("checkpoint route rejects invalid snapshots and stale revisions", async () => {
  const env = makeEnv();
  const newer = makeSnapshot(4);
  await env.DATASET_KV.put(SNAPSHOT_KEY, JSON.stringify(newer), {
    metadata: { revision: "4" },
  });

  const staleResponse = await worker.fetch(
    new Request("https://backup.example/checkpoint", {
      method: "POST",
      headers: { authorization: `Bearer ${token}` },
      body: JSON.stringify(makeSnapshot(3)),
    }),
    env,
  );
  assert.equal(staleResponse.status, 409);

  const invalidResponse = await worker.fetch(
    new Request("https://backup.example/checkpoint", {
      method: "POST",
      headers: { authorization: `Bearer ${token}` },
      body: JSON.stringify({ schema_version: 99 }),
    }),
    env,
  );
  assert.equal(invalidResponse.status, 400);
});

test("KV writes refuse to replace a newer checkpoint", async () => {
  const env = makeEnv();
  await env.DATASET_KV.put(SNAPSHOT_KEY, JSON.stringify(makeSnapshot(3)), {
    metadata: { revision: "3" },
  });

  const result = await storeSnapshot(env, makeSnapshot(2));

  assert.deepEqual(result, {
    stored: false,
    status: 409,
    error: "Refusing to overwrite a newer checkpoint",
  });
  const stored = await env.DATASET_KV.getWithMetadata(SNAPSHOT_KEY);
  assert.equal(stored.metadata.revision, "3");
  assert.deepEqual(JSON.parse(stored.value), makeSnapshot(3));
});

test("scheduled backup pings Render and stores a ready snapshot", async () => {
  const env = makeEnv();
  const originalFetch = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (input) => {
    const url = String(input);
    calls.push(url);
    if (url.endsWith("/health")) {
      return Response.json({ recovery_ready: true });
    }
    if (url.endsWith("/snapshot")) {
      return Response.json(makeSnapshot(2));
    }
    throw new Error(`Unexpected request: ${url}`);
  };
  try {
    await worker.scheduled({}, env);
  } finally {
    globalThis.fetch = originalFetch;
  }

  assert.deepEqual(calls, [
    "https://generator.example/health",
    "https://generator.example/snapshot",
  ]);
  assert.deepEqual(
    JSON.parse(await env.DATASET_KV.get(SNAPSHOT_KEY)),
    makeSnapshot(2),
  );
});
