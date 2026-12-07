import { create } from "zustand";
import type { UserResponse } from "@/types/api";

const SESSION_STORAGE_KEY = "geo_platform_session_v1";

export interface AuthState {
  user: UserResponse | null;
  accessToken: string | null;
  refreshToken: string | null;
  hydrated: boolean;
  setSession: (payload: {
    user: UserResponse;
    accessToken: string;
    refreshToken: string;
  }) => void;
  clearSession: () => void;
  hydrateFromSessionStorage: () => void;
}

export function canPublishPublicFeatures(user: UserResponse | null): boolean {
  return user !== null && (user.role === "editor" || user.role === "admin");
}

export function isAdminUser(user: UserResponse | null): boolean {
  return user !== null && user.role === "admin";
}

export const useAuthStore = create<AuthState>()((set) => ({
  user: null,
  accessToken: null,
  refreshToken: null,
  hydrated: false,

  setSession: ({ user, accessToken, refreshToken }) => {
    if (typeof window !== "undefined") {
      try {
        window.sessionStorage.setItem(
          SESSION_STORAGE_KEY,
          JSON.stringify({ user, accessToken, refreshToken })
        );
      } catch {
        // Ignore storage quota errors
      }
    }
    set({ user, accessToken, refreshToken, hydrated: true });
  },

  clearSession: () => {
    if (typeof window !== "undefined") {
      try {
        window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
      } catch {
        // Ignore storage errors
      }
    }
    set({ user: null, accessToken: null, refreshToken: null, hydrated: true });
  },

  hydrateFromSessionStorage: () => {
    if (typeof window === "undefined") {
      set({ hydrated: true });
      return;
    }
    try {
      const raw = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (!raw) {
        set({ hydrated: true });
        return;
      }
      const parsed = JSON.parse(raw) as {
        user?: UserResponse;
        accessToken?: string;
        refreshToken?: string;
      };
      if (parsed.user && parsed.accessToken && parsed.refreshToken) {
        set({
          user: parsed.user,
          accessToken: parsed.accessToken,
          refreshToken: parsed.refreshToken,
          hydrated: true,
        });
        return;
      }
    } catch {
      window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
    }
    set({ hydrated: true });
  },
}));
