"use client";

import "maplibre-gl/dist/maplibre-gl.css";
import { Compass, Layers, RotateCcw } from "lucide-react";
import maplibregl, { type StyleSpecification } from "maplibre-gl";
import { useCallback, useEffect, useRef, useState } from "react";
import { useMapStore, type SidebarTab } from "@/store/map-store";
import type { FeatureItem } from "@/types/api";

const DEFAULT_PITCH = 52;
const DEFAULT_BEARING = -18;
const DEFAULT_CENTER: [number, number] = [77.5946, 12.9716];
const DEFAULT_ZOOM = 12;

const DEFAULT_OSM_RASTER_STYLE: StyleSpecification = {
  version: 8,
  sources: {
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      attribution: "&copy; OpenStreetMap contributors",
      maxzoom: 19,
    },
  },
  layers: [
    {
      id: "osm-tiles",
      type: "raster",
      source: "osm",
      minzoom: 0,
      maxzoom: 22,
      paint: {
        "raster-brightness-max": 0.92,
        "raster-contrast": 0.08,
        "raster-saturation": -0.14,
      },
    },
  ],
};

const TAB_CAMERA_PRESETS: Record<SidebarTab, { pitch: number; bearing: number }> = {
  features: { pitch: 52, bearing: -18 },
  search: { pitch: 48, bearing: -12 },
  routing: { pitch: 56, bearing: -24 },
  "3dgs": { pitch: 58, bearing: 16 },
  vision: { pitch: 44, bearing: -8 },
  copilot: { pitch: 50, bearing: -16 },
};

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

interface MapCanvasProps {
  features: FeatureItem[];
}

export function MapCanvas({ features }: MapCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const readoutRef = useRef<HTMLSpanElement | null>(null);
  const lastFlyCenterRef = useRef<string>("");
  const lastRouteKeyRef = useRef<string>("");
  const isFirstTabRef = useRef<boolean>(true);
  const is3DRef = useRef<boolean>(true);

  // Only flips React state when crossing the 2D/3D threshold (zero per-frame re-renders)
  const [is3DView, setIs3DView] = useState(true);

  const activeTab = useMapStore((s) => s.activeTab);
  const center = useMapStore((s) => s.center);
  const zoom = useMapStore((s) => s.zoom);
  const interactionMode = useMapStore((s) => s.interactionMode);
  const routeOrigin = useMapStore((s) => s.routeOrigin);
  const routeDestination = useMapStore((s) => s.routeDestination);
  const activeRoute = useMapStore((s) => s.activeRoute);
  const setViewport = useMapStore((s) => s.setViewport);
  const setSelectedFeatureId = useMapStore((s) => s.setSelectedFeatureId);
  const handleMapCoordinateClick = useMapStore((s) => s.handleMapCoordinateClick);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) {
      return;
    }

    const customStyleUrl = process.env.NEXT_PUBLIC_MAP_STYLE_URL?.trim();
    const map = new maplibregl.Map({
      container: containerRef.current,
      style: customStyleUrl || DEFAULT_OSM_RASTER_STYLE,
      center: [center.lon, center.lat],
      zoom,
      pitch: DEFAULT_PITCH,
      bearing: DEFAULT_BEARING,
      maxPitch: 70,
      fadeDuration: 120,
      antialias: true,
    });
    mapRef.current = map;
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");

    const updateReadout = () => {
      const pitch = Math.round(map.getPitch());
      const bearing = Math.round(map.getBearing());
      if (readoutRef.current) {
        readoutRef.current.textContent = `${pitch}° / ${bearing}°`;
      }
      const next3D = pitch >= 10;
      if (next3D !== is3DRef.current) {
        is3DRef.current = next3D;
        setIs3DView(next3D);
      }
    };

    const syncBounds = () => {
      const b = map.getBounds();
      const c = map.getCenter();
      lastFlyCenterRef.current = `${c.lng.toFixed(5)},${c.lat.toFixed(5)}`;
      setViewport(
        { lon: c.lng, lat: c.lat },
        map.getZoom(),
        [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]
      );
      updateReadout();
    };

    map.on("load", () => {
      map.addSource("geo-features", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });

      // 3D volumetric polygon extrusion
      map.addLayer({
        id: "geo-polygons-extrusion",
        type: "fill-extrusion",
        source: "geo-features",
        filter: ["==", ["geometry-type"], "Polygon"],
        paint: {
          "fill-extrusion-color": "#22d3ee",
          "fill-extrusion-height": 180,
          "fill-extrusion-base": 0,
          "fill-extrusion-opacity": 0.34,
          "fill-extrusion-vertical-gradient": true,
        },
      });

      map.addLayer({
        id: "geo-lines-halo",
        type: "line",
        source: "geo-features",
        filter: ["in", ["geometry-type"], ["literal", ["LineString", "Polygon"]]],
        layout: {
          "line-cap": "round",
          "line-join": "round",
        },
        paint: {
          "line-color": "#38bdf8",
          "line-width": 5.5,
          "line-blur": 3,
          "line-opacity": 0.34,
        },
      });

      map.addLayer({
        id: "geo-lines",
        type: "line",
        source: "geo-features",
        filter: ["in", ["geometry-type"], ["literal", ["LineString", "Polygon"]]],
        layout: {
          "line-cap": "round",
          "line-join": "round",
        },
        paint: {
          "line-color": "#22d3ee",
          "line-width": 2.5,
          "line-opacity": 0.92,
        },
      });

      map.addLayer({
        id: "geo-points-halo",
        type: "circle",
        source: "geo-features",
        filter: ["==", ["geometry-type"], "Point"],
        paint: {
          "circle-radius": 12,
          "circle-color": [
            "case",
            ["==", ["get", "visibility"], "private"],
            "#f59e0b",
            "#22d3ee",
          ],
          "circle-blur": 0.65,
          "circle-opacity": 0.4,
        },
      });

      map.addLayer({
        id: "geo-points",
        type: "circle",
        source: "geo-features",
        filter: ["==", ["geometry-type"], "Point"],
        paint: {
          "circle-radius": 6.5,
          "circle-color": [
            "case",
            ["==", ["get", "visibility"], "private"],
            "#fbbf24",
            "#34d399",
          ],
          "circle-stroke-width": 2,
          "circle-stroke-color": "#020617",
        },
      });

      map.addSource("active-route", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });

      // Tuned glowing neon route corridor (lower overdraw halo + crisp core)
      map.addLayer({
        id: "active-route-halo",
        type: "line",
        source: "active-route",
        layout: {
          "line-cap": "round",
          "line-join": "round",
        },
        paint: {
          "line-color": [
            "case",
            ["==", ["get", "is_mock"], true],
            "#f59e0b",
            "#38bdf8",
          ],
          "line-width": 11,
          "line-blur": 5,
          "line-opacity": 0.42,
        },
      });

      map.addLayer({
        id: "active-route-line",
        type: "line",
        source: "active-route",
        layout: {
          "line-cap": "round",
          "line-join": "round",
        },
        paint: {
          "line-color": [
            "case",
            ["==", ["get", "is_mock"], true],
            "#fbbf24",
            "#818cf8",
          ],
          "line-width": 4.5,
          "line-opacity": 0.96,
        },
      });

      map.addSource("route-pins", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });

      map.addLayer({
        id: "route-pins-halo",
        type: "circle",
        source: "route-pins",
        paint: {
          "circle-radius": 13,
          "circle-color": [
            "case",
            ["==", ["get", "pinType"], "origin"],
            "#22c55e",
            "#f43f5e",
          ],
          "circle-blur": 0.65,
          "circle-opacity": 0.42,
        },
      });

      map.addLayer({
        id: "route-pins-circle",
        type: "circle",
        source: "route-pins",
        paint: {
          "circle-radius": 7.5,
          "circle-color": [
            "case",
            ["==", ["get", "pinType"], "origin"],
            "#4ade80",
            "#fb7185",
          ],
          "circle-stroke-width": 2.5,
          "circle-stroke-color": "#ffffff",
        },
      });

      map.on("click", "geo-points", (ev) => {
        const fid = ev.features?.[0]?.properties?.id;
        if (typeof fid === "string") {
          setSelectedFeatureId(fid);
        }
      });

      syncBounds();
    });

    map.on("move", updateReadout);
    map.on("moveend", syncBounds);
    map.on("click", (ev) => {
      handleMapCoordinateClick({ lon: ev.lngLat.lng, lat: ev.lngLat.lat });
    });

    return () => {
      map.remove();
      mapRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Gentle 3D camera shift when switching HUD tabs
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (isFirstTabRef.current) {
      isFirstTabRef.current = false;
      return;
    }
    const preset = TAB_CAMERA_PRESETS[activeTab];
    map.easeTo({
      pitch: preset.pitch,
      bearing: preset.bearing,
      duration: prefersReducedMotion() ? 0 : 550,
      essential: true,
    });
  }, [activeTab]);

  // Programmatic flyTo when search result or feature item updates center
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const key = `${center.lon.toFixed(5)},${center.lat.toFixed(5)}`;
    if (key !== lastFlyCenterRef.current) {
      lastFlyCenterRef.current = key;
      map.flyTo({
        center: [center.lon, center.lat],
        zoom,
        duration: prefersReducedMotion() ? 0 : 750,
        essential: true,
      });
    }
  }, [center, zoom]);

  // Update GeoJSON feature source
  useEffect(() => {
    const map = mapRef.current;
    const src = map?.getSource("geo-features") as maplibregl.GeoJSONSource | undefined;
    if (!src) return;

    src.setData({
      type: "FeatureCollection",
      features: features.map((f) => ({
        type: "Feature" as const,
        geometry: f.geometry as unknown as GeoJSON.Geometry,
        properties: {
          id: f.id,
          name: f.name,
          category: f.category,
          visibility: f.visibility,
        },
      })),
    });
  }, [features]);

  // Update route geometry & origin/destination pins + smoothly frame new route
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    const routeSrc = map.getSource("active-route") as maplibregl.GeoJSONSource | undefined;
    if (routeSrc) {
      routeSrc.setData({
        type: "FeatureCollection",
        features: activeRoute
          ? [
              {
                type: "Feature" as const,
                geometry: activeRoute.geometry as unknown as GeoJSON.Geometry,
                properties: { is_mock: activeRoute.is_mock },
              },
            ]
          : [],
      });
    }

    if (activeRoute) {
      const routeKey = `${activeRoute.origin.lon},${activeRoute.origin.lat}->${activeRoute.destination.lon},${activeRoute.destination.lat}:${activeRoute.objective}`;
      if (routeKey !== lastRouteKeyRef.current) {
        lastRouteKeyRef.current = routeKey;
        const coords = activeRoute.geometry.coordinates;
        if (coords.length >= 2) {
          const bounds = coords.reduce(
            (b, c) => b.extend([c[0], c[1]] as [number, number]),
            new maplibregl.LngLatBounds([coords[0][0], coords[0][1]], [coords[0][0], coords[0][1]])
          );
          map.fitBounds(bounds, {
            padding: { top: 96, right: 84, bottom: 96, left: 450 },
            pitch: 56,
            bearing: -22,
            maxZoom: 15,
            duration: prefersReducedMotion() ? 0 : 750,
          });
        }
      }
    } else {
      lastRouteKeyRef.current = "";
    }

    const pinsSrc = map.getSource("route-pins") as maplibregl.GeoJSONSource | undefined;
    if (pinsSrc) {
      const pinFeatures: GeoJSON.Feature[] = [];
      if (routeOrigin) {
        pinFeatures.push({
          type: "Feature",
          geometry: { type: "Point", coordinates: [routeOrigin.lon, routeOrigin.lat] },
          properties: { pinType: "origin" },
        });
      }
      if (routeDestination) {
        pinFeatures.push({
          type: "Feature",
          geometry: {
            type: "Point",
            coordinates: [routeDestination.lon, routeDestination.lat],
          },
          properties: { pinType: "destination" },
        });
      }
      pinsSrc.setData({ type: "FeatureCollection", features: pinFeatures });
    }
  }, [activeRoute, routeOrigin, routeDestination]);

  const applyCameraPreset = useCallback((preset: "2d" | "3d" | "reset") => {
    const map = mapRef.current;
    if (!map) return;
    const duration = prefersReducedMotion() ? 0 : 550;
    if (preset === "2d") {
      map.easeTo({ pitch: 0, bearing: 0, duration, essential: true });
    } else if (preset === "3d") {
      map.easeTo({ pitch: DEFAULT_PITCH, bearing: DEFAULT_BEARING, duration, essential: true });
    } else {
      map.flyTo({
        center: DEFAULT_CENTER,
        zoom: DEFAULT_ZOOM,
        pitch: DEFAULT_PITCH,
        bearing: DEFAULT_BEARING,
        duration: prefersReducedMotion() ? 0 : 750,
        essential: true,
      });
    }
  }, []);

  return (
    <div className="relative h-full w-full overflow-hidden">
      <div
        ref={containerRef}
        className={`transform-gpu h-full w-full ${
          interactionMode !== "browse" ? "cursor-crosshair" : ""
        }`}
      />

      {/* Atmospheric spatial edge vignette on promoted GPU layer */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 transform-gpu"
        style={{
          background:
            "radial-gradient(circle at 60% 50%, rgba(2,6,23,0) 48%, rgba(2,6,23,0.42) 86%, rgba(2,6,23,0.78) 100%)",
        }}
      />

      {/* Map interaction prompt banner positioned cleanly in top-right map area */}
      {interactionMode !== "browse" && (
        <div className="glass-hud pointer-events-none absolute right-14 top-20 z-10 rounded-xl border-cyan-400/40 px-3.5 py-2 text-xs font-medium text-cyan-200">
          {interactionMode === "pick_origin" && "Click anywhere on the map to set Route Origin"}
          {interactionMode === "pick_destination" &&
            "Click anywhere on the map to set Route Destination"}
          {interactionMode === "add_point" &&
            "Click anywhere on the map to place a new Geospatial Point"}
        </div>
      )}

      {/* Floating 3D Camera Preset Dock (bottom-right above attribution) */}
      <div className="glass-hud absolute bottom-8 right-3 z-10 flex items-center gap-1 rounded-xl p-1 text-[11px] text-slate-200">
        <span
          ref={readoutRef}
          className="hidden sm:inline-flex items-center gap-1 px-2 text-[10px] font-medium text-slate-400 tabular-nums"
        >
          {DEFAULT_PITCH}° / {DEFAULT_BEARING}°
        </span>
        <button
          type="button"
          onClick={() => applyCameraPreset("2d")}
          title="Top-down 2D ortho view"
          className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 font-medium transition-colors ${
            !is3DView
              ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
              : "text-slate-300 hover:bg-white/10"
          }`}
        >
          <Layers className="h-3 w-3" />
          2D Top
        </button>
        <button
          type="button"
          onClick={() => applyCameraPreset("3d")}
          title="52-degree 3D cinema perspective"
          className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 font-medium transition-colors ${
            is3DView
              ? "bg-cyan-500/20 text-cyan-200 border border-cyan-400/40"
              : "text-slate-300 hover:bg-white/10"
          }`}
        >
          <Compass className="h-3 w-3" />
          3D Tilt
        </button>
        <button
          type="button"
          onClick={() => applyCameraPreset("reset")}
          title="Reset orbit to Bengaluru corridor"
          className="inline-flex items-center gap-1 rounded-lg px-2 py-1 font-medium text-slate-300 transition-colors hover:bg-white/10 hover:text-cyan-200"
        >
          <RotateCcw className="h-3 w-3" />
          Reset Orbit
        </button>
      </div>
    </div>
  );
}
