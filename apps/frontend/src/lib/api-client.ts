import { useAuthStore } from "@/store/auth-store";
import type { TokenPairResponse } from "@/types/api";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
).replace(/\/$/, "");

export class ApiRequestError extends Error {
  status: number;
  code: string;
  retryAfterSeconds?: number;

  constructor(
    message: string,
    status: number,
    code = "api_error",
    retryAfterSeconds?: number
  ) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.code = code;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

let inflightRefresh: Promise<string | null> | null = null;

async function tryRefreshAccessToken(): Promise<string | null> {
  if (inflightRefresh) {
    return inflightRefresh;
  }
  const { refreshToken, setSession, clearSession } = useAuthStore.getState();
  if (!refreshToken) {
    return null;
  }

  inflightRefresh = (async () => {
    try {
      const resp = await fetch(`${API_BASE_URL}/api/v1/auth/refresh`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refreshToken }),
      });
      if (!resp.ok) {
        clearSession();
        return null;
      }
      const data = (await resp.json()) as TokenPairResponse;
      setSession({
        user: data.user,
        accessToken: data.access_token,
        refreshToken: data.refresh_token,
      });
      return data.access_token;
    } catch {
      clearSession();
      return null;
    } finally {
      inflightRefresh = null;
    }
  })();

  return inflightRefresh;
}

export async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  allowTokenRefresh = true
): Promise<T> {
  const { accessToken } = useAuthStore.getState();
  const headers = new Headers(init.headers || {});
  if (!headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }
  if (accessToken && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${accessToken}`);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
    });
  } catch {
    throw new ApiRequestError(
      "Cannot reach API Gateway. Verify the backend service is running.",
      503,
      "gateway_unreachable"
    );
  }

  if (response.status === 401 && allowTokenRefresh && accessToken) {
    const newToken = await tryRefreshAccessToken();
    if (newToken) {
      headers.set("Authorization", `Bearer ${newToken}`);
      return apiFetch<T>(path, { ...init, headers }, false);
    }
  }

  if (response.status === 204) {
    return undefined as T;
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    const errObj =
      body && typeof body === "object" && "error" in body
        ? (body as { error?: { code?: string; message?: string } }).error
        : undefined;
    const retryHeader = response.headers.get("Retry-After");
    throw new ApiRequestError(
      errObj?.message || `Request failed with HTTP ${response.status}`,
      response.status,
      errObj?.code || "http_error",
      retryHeader ? Number(retryHeader) : undefined
    );
  }

  return body as T;
}
