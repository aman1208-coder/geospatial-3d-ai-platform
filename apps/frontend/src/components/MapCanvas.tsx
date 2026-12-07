"use client";

import "maplibre-gl/dist/maplibre-gl.css";
import maplibregl, { type StyleSpecification } from "maplibre-gl";
import { useEffect, useRef } from "react";
import { useMapStore } from "@/store/map-store";
import type { FeatureItem } from "@/types/api";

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
    },
  ],
};

interface MapCanvasProps {
  features: FeatureItem[];
}

export function MapCanvas({ features }: MapCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const lastFlyCenterRef = useRef<string>("");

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
    });
    mapRef.current = map;
    map.addControl(new maplibregl.NavigationControl(), "top-right");

    const syncBounds = () => {
      const b = map.getBounds();
      const c = map.getCenter();
      lastFlyCenterRef.current = `${c.lng.toFixed(5)},${c.lat.toFixed(5)}`;
      setViewport(
        { lon: c.lng, lat: c.lat },
        map.getZoom(),
        [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]
      );
    };

    map.on("load", () => {
      map.addSource("geo-features", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });

      map.addLayer({
        id: "geo-polygons-fill",
        type: "fill",
        source: "geo-features",
        filter: ["==", ["geometry-type"], "Polygon"],
        paint: {
          "fill-color": "#0ea5e9",
          "fill-opacity": 0.28,
        },
      });

      map.addLayer({
        id: "geo-lines",
        type: "line",
        source: "geo-features",
        filter: ["in", ["geometry-type"], ["literal", ["LineString", "Polygon"]]],
        paint: {
          "line-color": "#0284c7",
          "line-width": 2.5,
        },
      });

      map.addLayer({
        id: "geo-points",
        type: "circle",
        source: "geo-features",
        filter: ["==", ["geometry-type"], "Point"],
        paint: {
          "circle-radius": 7,
          "circle-color": [
            "case",
            ["==", ["get", "visibility"], "private"],
            "#f59e0b",
            "#10b981",
          ],
          "circle-stroke-width": 2,
          "circle-stroke-color": "#0f172a",
        },
      });

      map.addSource("active-route", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });

      map.addLayer({
        id: "active-route-line",
        type: "line",
        source: "active-route",
        paint: {
          "line-color": [
            "case",
            ["==", ["get", "is_mock"], true],
            "#f59e0b",
            "#6366f1",
          ],
          "line-width": 5,
        },
      });

      map.addSource("route-pins", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });

      map.addLayer({
        id: "route-pins-circle",
        type: "circle",
        source: "route-pins",
        paint: {
          "circle-radius": 8,
          "circle-color": [
            "case",
            ["==", ["get", "pinType"], "origin"],
            "#22c55e",
            "#ef4444",
          ],
          "circle-stroke-width": 2,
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

  // Programmatic flyTo when search result or feature item updates center
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const key = `${center.lon.toFixed(5)},${center.lat.toFixed(5)}`;
    if (key !== lastFlyCenterRef.current) {
      lastFlyCenterRef.current = key;
      map.flyTo({ center: [center.lon, center.lat], zoom, essential: true });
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

  // Update route geometry & origin/destination pins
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

  return (
    <div className="relative h-full w-full">
      <div
        ref={containerRef}
        className={`h-full w-full ${
          interactionMode !== "browse" ? "cursor-crosshair" : ""
        }`}
      />
      {interactionMode !== "browse" && (
        <div className="pointer-events-none absolute left-4 top-4 rounded-md border border-sky-500/60 bg-slate-900/90 px-3 py-1.5 text-xs font-medium text-sky-200 shadow-lg">
          {interactionMode === "pick_origin" && "Click anywhere on the map to set Route Origin"}
          {interactionMode === "pick_destination" &&
            "Click anywhere on the map to set Route Destination"}
          {interactionMode === "add_point" &&
            "Click anywhere on the map to place a new Geospatial Point"}
        </div>
      )}
    </div>
  );
}
