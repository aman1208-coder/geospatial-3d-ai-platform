import { beforeEach, describe, expect, it } from "vitest";
import {
  formatDistance,
  isValidBboxTuple,
  isValidLonLat,
  parseLonLatPair,
} from "@/lib/geo-validation";
import {
  canPublishPublicFeatures,
  isAdminUser,
  useAuthStore,
} from "@/store/auth-store";
import { useMapStore } from "@/store/map-store";

describe("WGS84 coordinate and bounding-box validation", () => {
  it("accepts valid coordinates and rejects out-of-bounds or non-finite values", () => {
    expect(isValidLonLat(77.5946, 12.9716)).toBe(true);
    expect(isValidLonLat(-180, -90)).toBe(true);
    expect(isValidLonLat(180.01, 12.97)).toBe(false);
    expect(isValidLonLat(77.59, -91)).toBe(false);
    expect(isValidLonLat(Number.NaN, 12.97)).toBe(false);
  });

  it("validates bounding box min/max ordering", () => {
    expect(isValidBboxTuple([77.5, 12.9, 77.7, 13.1])).toBe(true);
    expect(isValidBboxTuple([77.7, 12.9, 77.5, 13.1])).toBe(false);
    expect(isValidBboxTuple([77.5, 13.2, 77.7, 13.1])).toBe(false);
  });

  it("parses coordinate string inputs safely", () => {
    expect(parseLonLatPair(" 77.5946 ", "12.9716")).toEqual({
      lon: 77.5946,
      lat: 12.9716,
    });
    expect(parseLonLatPair("abc", "12.97")).toBeNull();
    expect(parseLonLatPair("", "12.97")).toBeNull();
    expect(formatDistance(1540)).toBe("1.54 km");
  });
});

describe("Zustand map-store and auth-store state transitions", () => {
  beforeEach(() => {
    useMapStore.getState().clearRoute();
    useMapStore.getState().clearPendingPointDraft();
    useAuthStore.getState().clearSession();
  });

  it("routes map clicks to origin, destination, and point drafts based on interactionMode", () => {
    useMapStore.getState().setInteractionMode("pick_origin");
    useMapStore.getState().handleMapCoordinateClick({ lon: 77.59, lat: 12.97 });

    expect(useMapStore.getState().routeOrigin).toEqual({ lon: 77.59, lat: 12.97 });
    // Advances automatically to pick_destination when destination not set yet
    expect(useMapStore.getState().interactionMode).toBe("pick_destination");

    useMapStore.getState().handleMapCoordinateClick({ lon: 77.62, lat: 12.98 });
    expect(useMapStore.getState().routeDestination).toEqual({ lon: 77.62, lat: 12.98 });
    expect(useMapStore.getState().interactionMode).toBe("browse");
  });

  it("enforces RBAC role helpers and clears session cleanly", () => {
    useAuthStore.getState().setSession({
      user: {
        id: "u-1",
        email: "viewer@example.com",
        full_name: "Viewer",
        role: "viewer",
        is_active: true,
        created_at: new Date().toISOString(),
      },
      accessToken: "tok-a",
      refreshToken: "tok-r",
    });

    expect(canPublishPublicFeatures(useAuthStore.getState().user)).toBe(false);
    expect(isAdminUser(useAuthStore.getState().user)).toBe(false);

    useAuthStore.getState().setSession({
      user: {
        id: "u-2",
        email: "admin@example.com",
        full_name: "Admin",
        role: "admin",
        is_active: true,
        created_at: new Date().toISOString(),
      },
      accessToken: "tok-admin",
      refreshToken: "tok-r-admin",
    });

    expect(canPublishPublicFeatures(useAuthStore.getState().user)).toBe(true);
    expect(isAdminUser(useAuthStore.getState().user)).toBe(true);

    useAuthStore.getState().clearSession();
    expect(useAuthStore.getState().user).toBeNull();
    expect(useAuthStore.getState().accessToken).toBeNull();
  });
});
