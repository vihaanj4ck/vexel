export function apiBaseUrl(): string {
  return (
    (
      process.env.NEXT_PUBLIC_VEXEL_API_URL ??
      process.env.NEXT_PUBLIC_MEMORA_API_URL
    )?.replace(/\/$/, "") ??
    "http://127.0.0.1:8000"
  );
}
