export async function api(path, data) {
  const response = await fetch("/api" + path, data === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Telinha-Request": "1"},
    body: JSON.stringify(data)
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(typeof body.detail === "string" ? body.detail : "Service unavailable.");
    error.status = response.status;
    throw error;
  }
  return response.json();
}
