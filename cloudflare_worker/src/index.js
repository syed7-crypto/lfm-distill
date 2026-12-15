const SNAPSHOT_KEY = "dataset-checkpoint.json";
const MAX_SNAPSHOT_BYTES = 100 * 1024 * 1024;
const encoder = new TextEncoder();

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function isAuthorized(request, env) {
  const expected = `Bearer ${env.BACKUP_TOKEN || ""}`;
  const actual = request.headers.get("authorization") || "";
  return Boolean(env.BACKUP_TOKEN) && actual === expected;
}

function validateSnapshot(snapshot) {
  if (
    !snapshot ||
    snapshot.schema_version !== 1 ||
    typeof snapshot.dataset !== "string" ||
    !snapshot.checkpoint ||
    snapshot.checkpoint.schema_version !== 1
  ) {
    throw new Error("Invalid dataset snapshot shape");
  }

  const checkpoint = snapshot.checkpoint;
  if (
    typeof checkpoint.batch_id !== "string" ||
    !Number.isSafeInteger(checkpoint.target_valid_rows) ||
    checkpoint.target_valid_rows <= 0 ||
    !Number.isSafeInteger(checkpoint.saved) ||
    checkpoint.saved < 0 ||
    checkpoint.saved > checkpoint.target_valid_rows ||
    !Number.isSafeInteger(checkpoint.attempts) ||
    checkpoint.attempts < checkpoint.saved ||
    !Number.isSafeInteger(checkpoint.revision) ||
    checkpoint.revision < 0 ||
    typeof checkpoint.completed !== "boolean"
  ) {
    throw new Error("Invalid checkpoint values");
  }

  for (const [index, line] of snapshot.dataset.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    try {
      const row = JSON.parse(line);
      if (!row || typeof row !== "object" || typeof row.prompt !== "string") {
        throw new Error("Dataset line must contain a prompt");
      }
    } catch (error) {
      throw new Error(`Invalid dataset JSON on line ${index + 1}: ${error.message}`);
    }
  }
}

async function storeSnapshot(env, snapshot, serialized = null) {
  validateSnapshot(snapshot);
  const value = serialized || JSON.stringify(snapshot);
  if (encoder.encode(value).byteLength > MAX_SNAPSHOT_BYTES) {
    return { stored: false, status: 413, error: "Snapshot exceeds the 100 MiB request limit" };
  }
  if (!env.DATASET_BUCKET) {
    throw new Error("DATASET_BUCKET binding is not configured");
  }

  for (let attempt = 0; attempt < 5; attempt += 1) {
    const current = await env.DATASET_BUCKET.head(SNAPSHOT_KEY);
    const currentRevision = Number(current?.customMetadata?.revision);
    if (
      Number.isSafeInteger(currentRevision) &&
      currentRevision > snapshot.checkpoint.revision
    ) {
      return { stored: false, status: 409, error: "Refusing to overwrite a newer checkpoint" };
    }

    const result = await env.DATASET_BUCKET.put(SNAPSHOT_KEY, value, {
      onlyIf: current
        ? { etagMatches: current.etag }
        : { etagDoesNotMatch: "*" },
      httpMetadata: { contentType: "application/json; charset=utf-8" },
      customMetadata: {
        revision: String(snapshot.checkpoint.revision),
        batchId: snapshot.checkpoint.batch_id,
      },
    });
    if (result) {
      return { stored: true, status: 200 };
    }
  }

  return { stored: false, status: 409, error: "Checkpoint changed during the write; retry later" };
}

async function runScheduledBackup(env) {
  const renderBaseUrl = env.RENDER_BASE_URL?.replace(/\/+$/, "");
  if (!renderBaseUrl || !env.BACKUP_TOKEN) {
    throw new Error("RENDER_BASE_URL and BACKUP_TOKEN must be configured");
  }

  const healthResponse = await fetch(`${renderBaseUrl}/health`, {
    signal: AbortSignal.timeout(90_000),
  });
  if (!healthResponse.ok) {
    throw new Error(`Render health request returned HTTP ${healthResponse.status}`);
  }
  const health = await healthResponse.json();
  if (!health.recovery_ready) {
    console.log("Render is restoring its checkpoint; skipping this snapshot.");
    return;
  }

  const snapshotResponse = await fetch(`${renderBaseUrl}/snapshot`, {
    headers: { authorization: `Bearer ${env.BACKUP_TOKEN}` },
    signal: AbortSignal.timeout(90_000),
  });
  if (!snapshotResponse.ok) {
    throw new Error(`Render snapshot request returned HTTP ${snapshotResponse.status}`);
  }

  const serialized = await snapshotResponse.text();
  let snapshot;
  try {
    snapshot = JSON.parse(serialized);
    validateSnapshot(snapshot);
  } catch (error) {
    throw new Error(`Render returned invalid snapshot JSON: ${error.message}`);
  }

  if (!env.DATASET_BUCKET) {
    throw new Error("DATASET_BUCKET binding is not configured");
  }
  const existing = await env.DATASET_BUCKET.head(SNAPSHOT_KEY);
  const currentRevision = Number(existing?.customMetadata?.revision);
  if (
    Number.isSafeInteger(currentRevision) &&
    currentRevision >= snapshot.checkpoint.revision
  ) {
    console.log(`R2 already has checkpoint revision ${currentRevision}.`);
    return;
  }

  const result = await storeSnapshot(env, snapshot, serialized);
  if (!result.stored) {
    if (result.status === 409) {
      console.log(result.error);
      return;
    }
    throw new Error(result.error);
  }
  console.log(`Saved checkpoint revision ${snapshot.checkpoint.revision} to R2.`);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      return jsonResponse({ status: "ok" });
    }

    if (!isAuthorized(request, env)) {
      return jsonResponse({ error: "unauthorized" }, 401);
    }

    if (request.method === "GET" && url.pathname === "/restore") {
      if (!env.DATASET_BUCKET) {
        return jsonResponse({ error: "DATASET_BUCKET binding is not configured" }, 503);
      }
      let snapshot;
      try {
        const object = await env.DATASET_BUCKET.get(SNAPSHOT_KEY);
        if (!object) {
          return jsonResponse({ snapshot: null });
        }
        snapshot = JSON.parse(await object.text());
        validateSnapshot(snapshot);
      } catch (error) {
        console.error(`Stored R2 checkpoint could not be read: ${error.message}`);
        return jsonResponse({ error: "Stored checkpoint could not be read" }, 503);
      }
      return jsonResponse({ snapshot });
    }

    if (request.method === "POST" && url.pathname === "/checkpoint") {
      const contentLength = Number(request.headers.get("content-length"));
      if (Number.isFinite(contentLength) && contentLength > MAX_SNAPSHOT_BYTES) {
        return jsonResponse(
          { error: "Snapshot exceeds the 100 MiB request limit" },
          413,
        );
      }
      const serialized = await request.text();
      if (encoder.encode(serialized).byteLength > MAX_SNAPSHOT_BYTES) {
        return jsonResponse(
          { error: "Snapshot exceeds the 100 MiB request limit" },
          413,
        );
      }
      let snapshot;
      try {
        snapshot = JSON.parse(serialized);
        validateSnapshot(snapshot);
      } catch (error) {
        return jsonResponse({ error: error.message }, 400);
      }

      try {
        const result = await storeSnapshot(env, snapshot, serialized);
        return jsonResponse(
          result.stored ? { stored: true } : { stored: false, error: result.error },
          result.status,
        );
      } catch (error) {
        console.error(`Checkpoint write failed: ${error.message}`);
        return jsonResponse({ error: "Checkpoint write failed" }, 503);
      }
    }

    return jsonResponse({ error: "not found" }, 404);
  },

  async scheduled(_controller, env) {
    try {
      await runScheduledBackup(env);
    } catch (error) {
      console.error(`Scheduled backup failed: ${error.message}`);
    }
  },
};

export { MAX_SNAPSHOT_BYTES, SNAPSHOT_KEY, runScheduledBackup, storeSnapshot, validateSnapshot };
