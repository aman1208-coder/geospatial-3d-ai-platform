import type { CoordinatePoint } from "@/types/api";

export function isValidLonLat(lon: number, lat: number): boolean {
  return (
    Number.isFinite(lon) &&
    Number.isFinite(lat) &&
    lon >= -180 &&
    lon <= 180 &&
    lat >= -90 &&
    lat <= 90
  );
}

export function isValidBboxTuple(bbox: [number, number, number, number]): boolean {
  const [minLon, minLat, maxLon, maxLat] = bbox;
  return (
    isValidLonLat(minLon, minLat) &&
    isValidLonLat(maxLon, maxLat) &&
    minLon < maxLon &&
    minLat < maxLat
  );
}

export function parseLonLatPair(lonRaw: string, latRaw: string): CoordinatePoint | null {
  const trimmedLon = lonRaw.trim();
  const trimmedLat = latRaw.trim();
  if (!trimmedLon || !trimmedLat) {
    return null;
  }
  const lon = Number(trimmedLon);
  const lat = Number(trimmedLat);
  if (!isValidLonLat(lon, lat)) {
    return null;
  }
  return { lon, lat };
}

export function formatDistance(meters: number): string {
  if (meters < 1000) {
    return `${Math.round(meters)} m`;
  }
  return `${(meters / 1000).toFixed(2)} km`;
}

export function formatDuration(seconds: number): string {
  const mins = Math.round(seconds / 60);
  if (mins < 60) {
    return `${Math.max(1, mins)} min`;
  }
  const hrs = Math.floor(mins / 60);
  const rem = mins % 60;
  return `${hrs}h ${rem}m`;
}
