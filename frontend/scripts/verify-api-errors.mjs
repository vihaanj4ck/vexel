/**
 * Lightweight contract check for API error parsing (no test framework).
 * Run: node frontend/scripts/verify-api-errors.mjs
 */

function errorFromResponseBody(body, status) {
  const structured = body?.error;
  if (structured?.message) {
    return { message: structured.message, code: structured.code };
  }
  const detail = body?.detail;
  if (typeof detail === "string") {
    return { message: detail };
  }
  if (detail?.message) {
    return { message: detail.message, code: detail.code };
  }
  return { message: `Request failed (${status})` };
}

const sample = {
  error: {
    code: "provider_unavailable",
    message: "Cannot reach Ollama at http://localhost:11434/v1.",
    provider: "ollama",
    category: "connection_failed",
  },
};

const parsed = errorFromResponseBody(sample, 503);
if (parsed.code !== "provider_unavailable") {
  console.error("expected provider_unavailable code");
  process.exit(1);
}
if (!parsed.message.includes("Ollama")) {
  console.error("expected Ollama in message");
  process.exit(1);
}
console.log("verify-api-errors: ok");
