export type ApiErrorPayload = {
  code?: string;
  message?: string;
  provider?: string;
  model?: string;
  category?: string;
};

export class VexelApiError extends Error {
  readonly code?: string;
  readonly status: number;
  readonly provider?: string;

  constructor(message: string, status: number, payload?: ApiErrorPayload) {
    super(message);
    this.name = "VexelApiError";
    this.status = status;
    this.code = payload?.code;
    this.provider = payload?.provider;
  }
}

/** Read Vexel FastAPI `{ error: { code, message } }` responses. */
export function errorFromResponseBody(
  body: unknown,
  status: number,
): VexelApiError {
  const root = body as {
    error?: ApiErrorPayload;
    detail?: ApiErrorPayload | string;
  };
  const structured = root.error;
  if (structured?.message) {
    return new VexelApiError(structured.message, status, structured);
  }
  const detail = root.detail;
  if (typeof detail === "string") {
    return new VexelApiError(detail, status);
  }
  if (detail && typeof detail === "object" && "message" in detail) {
    const msg = detail.message;
    if (typeof msg === "string") {
      return new VexelApiError(msg, status, detail as ApiErrorPayload);
    }
  }
  return new VexelApiError(`Request failed (${status})`, status);
}
