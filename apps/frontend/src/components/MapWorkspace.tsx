"use client";

import {
  Box,
  Crosshair,
  Eye,
  Filter,
  MapPin,
  Navigation,
  PlusCircle,
  RotateCcw,
  Route,
  Search,
  Sparkles,
  Trash2,
} from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import {
  useAdminReindexMutation,
  useComputeRouteMutation,
  useCreateFeatureMutation,
  useDeleteFeatureMutation,
  useDeleteSavedRouteMutation,
  useFeaturesQuery,
  useReadinessQuery,
  useSavedRoutesQuery,
  useSaveRouteMutation,
  useSearchQuery,
} from "@/hooks/use-geospatial-queries";
import { ApiRequestError } from "@/lib/api-client";
import { formatDistance, formatDuration, parseLonLatPair } from "@/lib/geo-validation";
import { clampRiskWeight, describeSmartRouteStatus } from "@/lib/smart-routing-utils";
import {
  canPublishPublicFeatures,
  isAdminUser,
  useAuthStore,
} from "@/store/auth-store";
import { useMapStore, type SidebarTab } from "@/store/map-store";
import type { FeatureVisibility, RouteObjective, TravelProfile } from "@/types/api";
import { AgentPanel } from "./AgentPanel";
import { AuthHeaderBar } from "./AuthHeaderBar";
import { MapCanvas } from "./MapCanvas";
import { ReconstructionPanel } from "./ReconstructionPanel";
import { VisionPanel } from "./VisionPanel";

const HUD_TABS: ReadonlyArray<{
  id: SidebarTab;
  label: string;
  Icon: typeof MapPin;
}> = [
  { id: "features", label: "Features", Icon: MapPin },
  { id: "search", label: "Search", Icon: Search },
  { id: "routing", label: "Routing", Icon: Route },
  { id: "3dgs", label: "3DGS", Icon: Box },
  { id: "vision", label: "Vision", Icon: Eye },
  { id: "copilot", label: "Copilot", Icon: Sparkles },
];

export function MapWorkspace() {
  const hydrateSession = useAuthStore((s) => s.hydrateFromSessionStorage);
  const user = useAuthStore((s) => s.user);

  const activeTab = useMapStore((s) => s.activeTab);
  const setActiveTab = useMapStore((s) => s.setActiveTab);
  const viewportBbox = useMapStore((s) => s.viewportBbox);
  const categoryFilter = useMapStore((s) => s.categoryFilter);
  const setCategoryFilter = useMapStore((s) => s.setCategoryFilter);
  const visibilityFilter = useMapStore((s) => s.visibilityFilter);
  const setVisibilityFilter = useMapStore((s) => s.setVisibilityFilter);
  const selectedFeatureId = useMapStore((s) => s.selectedFeatureId);
  const setSelectedFeatureId = useMapStore((s) => s.setSelectedFeatureId);
  const setInteractionMode = useMapStore((s) => s.setInteractionMode);
  const pendingPointDraft = useMapStore((s) => s.pendingPointDraft);
  const clearPendingPointDraft = useMapStore((s) => s.clearPendingPointDraft);
  const flyToLocation = useMapStore((s) => s.flyToLocation);

  const routeOrigin = useMapStore((s) => s.routeOrigin);
  const routeDestination = useMapStore((s) => s.routeDestination);
  const routeProfile = useMapStore((s) => s.routeProfile);
  const routeObjective = useMapStore((s) => s.routeObjective);
  const activeRoute = useMapStore((s) => s.activeRoute);
  const setRouteOrigin = useMapStore((s) => s.setRouteOrigin);
  const setRouteDestination = useMapStore((s) => s.setRouteDestination);
  const setRouteProfile = useMapStore((s) => s.setRouteProfile);
  const setRouteObjective = useMapStore((s) => s.setRouteObjective);
  const setActiveRoute = useMapStore((s) => s.setActiveRoute);
  const clearRoute = useMapStore((s) => s.clearRoute);

  // Feature form local state
  const [featName, setFeatName] = useState("");
  const [featCategory, setFeatCategory] = useState("sensor");
  const [featVisibility, setFeatVisibility] = useState<FeatureVisibility>("private");
  const [lonInput, setLonInput] = useState("77.5946");
  const [latInput, setLatInput] = useState("12.9716");
  const [featureFormError, setFeatureFormError] = useState<string | null>(null);

  // Search form local state
  const [searchText, setSearchText] = useState("");
  const [searchCategory, setSearchCategory] = useState("");
  const [boundToViewport, setBoundToViewport] = useState(false);

  // Routing form local state
  const [origLon, setOrigLon] = useState("");
  const [origLat, setOrigLat] = useState("");
  const [destLon, setDestLon] = useState("");
  const [destLat, setDestLat] = useState("");
  const [riskWeightInput, setRiskWeightInput] = useState("0.35");
  const [saveRouteName, setSaveRouteName] = useState("");
  const [routingError, setRoutingError] = useState<string | null>(null);

  useEffect(() => {
    hydrateSession();
  }, [hydrateSession]);

  useEffect(() => {
    if (pendingPointDraft) {
      setLonInput(pendingPointDraft.lon.toFixed(6));
      setLatInput(pendingPointDraft.lat.toFixed(6));
    }
  }, [pendingPointDraft]);

  useEffect(() => {
    if (routeOrigin) {
      setOrigLon(routeOrigin.lon.toFixed(6));
      setOrigLat(routeOrigin.lat.toFixed(6));
    }
  }, [routeOrigin]);

  useEffect(() => {
    if (routeDestination) {
      setDestLon(routeDestination.lon.toFixed(6));
      setDestLat(routeDestination.lat.toFixed(6));
    }
  }, [routeDestination]);

  const readinessQuery = useReadinessQuery();
  const featuresQuery = useFeaturesQuery({
    bbox: viewportBbox,
    category: categoryFilter,
    visibility: visibilityFilter,
  });
  const searchQuery = useSearchQuery({
    q: searchText,
    category: searchCategory,
    useViewportBbox: boundToViewport,
    bbox: viewportBbox,
  });

  const createFeatureMutation = useCreateFeatureMutation();
  const deleteFeatureMutation = useDeleteFeatureMutation();
  const computeRouteMutation = useComputeRouteMutation();
  const savedRoutesQuery = useSavedRoutesQuery();
  const saveRouteMutation = useSaveRouteMutation();
  const deleteSavedRouteMutation = useDeleteSavedRouteMutation();
  const reindexMutation = useAdminReindexMutation();

  const featureItems = featuresQuery.data?.items ?? [];

  async function handleCreatePointFeature(ev: FormEvent) {
    ev.preventDefault();
    setFeatureFormError(null);
    const parsed = parseLonLatPair(lonInput, latInput);
    if (!parsed) {
      setFeatureFormError(
        "Enter valid WGS84 coordinates: longitude [-180, 180], latitude [-90, 90]."
      );
      return;
    }
    try {
      await createFeatureMutation.mutateAsync({
        name: featName,
        category: featCategory,
        visibility: canPublishPublicFeatures(user) ? featVisibility : "private",
        geometry: { type: "Point", coordinates: [parsed.lon, parsed.lat] },
      });
      setFeatName("");
      clearPendingPointDraft();
    } catch (err) {
      setFeatureFormError(
        err instanceof ApiRequestError ? err.message : "Failed to save feature."
      );
    }
  }

  async function handleComputeRoute(ev: FormEvent) {
    ev.preventDefault();
    setRoutingError(null);
    const o = parseLonLatPair(origLon, origLat);
    const d = parseLonLatPair(destLon, destLat);
    if (!o || !d) {
      setRoutingError(
        "Origin and destination must be valid WGS84 coordinates (lon [-180,180], lat [-90,90])."
      );
      return;
    }
    setRouteOrigin(o);
    setRouteDestination(d);
    try {
      const parsedRisk =
        routeObjective === "balanced_eta_risk"
          ? clampRiskWeight(Number.parseFloat(riskWeightInput))
          : undefined;
      const result = await computeRouteMutation.mutateAsync({
        origin: o,
        destination: d,
        profile: routeProfile,
        objective: routeObjective,
        risk_weight: parsedRisk,
      });
      setActiveRoute(result);
    } catch (err) {
      setRoutingError(
        err instanceof ApiRequestError ? err.message : "Route computation failed."
      );
    }
  }

  async function handleSaveRoute() {
    if (!routeOrigin || !routeDestination || !saveRouteName.trim()) {
      return;
    }
    try {
      await saveRouteMutation.mutateAsync({
        name: saveRouteName.trim(),
        route_request: {
          origin: routeOrigin,
          destination: routeDestination,
          profile: routeProfile,
          objective: routeObjective,
        },
      });
      setSaveRouteName("");
    } catch (err) {
      setRoutingError(
        err instanceof ApiRequestError ? err.message : "Unable to save route."
      );
    }
  }

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-slate-950 text-slate-100">
      {/* Full-bleed 3D Cinema MapLibre Canvas */}
      <section className="absolute inset-0 z-0">
        <MapCanvas features={featureItems} />
      </section>

      {/* Floating Top Spatial Glass Header */}
      <div className="pointer-events-none absolute left-3 right-3 top-3 z-20 transform-gpu space-y-2">
        <div className="pointer-events-auto">
          <AuthHeaderBar readinessStatus={readinessQuery.data?.status} />
        </div>

        {featuresQuery.error instanceof ApiRequestError &&
          featuresQuery.error.status === 503 && (
            <div className="glass-hud pointer-events-auto rounded-xl border-amber-500/40 bg-amber-950/70 px-4 py-1.5 text-xs text-amber-200">
              Service Degraded (503): {featuresQuery.error.message}
            </div>
          )}
      </div>

      {/* Floating Left Tactile Spatial Dock & Glass Inspector HUD */}
      <aside className="pointer-events-none absolute bottom-3 left-3 top-[4.5rem] z-10 flex w-[410px] max-w-[calc(100vw-1.5rem)] transform-gpu flex-col gap-2.5">
        {/* Tactile 6-Tab Dock */}
        <nav className="glass-hud pointer-events-auto grid grid-cols-6 gap-1 rounded-2xl p-1.5">
          {HUD_TABS.map(({ id, label, Icon }) => {
            const isActive = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`group flex flex-col items-center justify-center gap-0.5 rounded-xl py-1.5 transition-colors duration-150 ${
                  isActive
                    ? "border border-cyan-400/40 bg-gradient-to-b from-cyan-500/20 to-indigo-500/15 text-cyan-200 shadow-[0_0_18px_-6px_rgba(34,211,238,0.65)]"
                    : "border border-transparent text-slate-400 hover:bg-white/5 hover:text-slate-100"
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 transition-transform duration-200 ${
                    isActive ? "text-cyan-300 scale-105" : "group-hover:scale-105"
                  }`}
                />
                <span className="text-[9px] font-semibold uppercase tracking-wider">
                  {label}
                </span>
              </button>
            );
          })}
        </nav>

        {/* Scrollable Frosted Glass Inspector Drawer */}
        <div className="glass-hud spatial-scroll pointer-events-auto flex-1 min-h-0 space-y-3 overflow-y-auto rounded-2xl p-3.5 text-xs">
          {/* TAB 1: FEATURES */}
          {activeTab === "features" && (
            <>
              <div className="glass-card space-y-2 rounded-xl p-3">
                <div className="flex items-center gap-1.5">
                  <Filter className="h-3.5 w-3.5 text-cyan-300" />
                  <h3 className="font-semibold tracking-tight text-slate-100">
                    Spatial Viewport Filters
                  </h3>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <input
                    placeholder="Category filter..."
                    value={categoryFilter}
                    onChange={(e) => setCategoryFilter(e.target.value)}
                    className="glass-input text-xs"
                  />
                  <select
                    value={visibilityFilter}
                    onChange={(e) =>
                      setVisibilityFilter(
                        e.target.value as "all" | "public" | "private"
                      )
                    }
                    disabled={!user}
                    className="glass-input text-xs disabled:opacity-50"
                  >
                    <option value="all">Public + My Private</option>
                    <option value="public">Public Only</option>
                    <option value="private">My Private Only</option>
                  </select>
                </div>
              </div>

              {user ? (
                <form
                  onSubmit={(e) => void handleCreatePointFeature(e)}
                  className="glass-card space-y-2 rounded-xl p-3"
                >
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 font-semibold tracking-tight text-slate-100">
                      <PlusCircle className="h-3.5 w-3.5 text-emerald-400" />
                      Add Geospatial Point
                    </span>
                    <button
                      type="button"
                      onClick={() => setInteractionMode("add_point")}
                      className="inline-flex items-center gap-1 rounded-lg border border-cyan-400/25 bg-cyan-500/10 px-2 py-0.5 text-[11px] font-medium text-cyan-300 transition-colors hover:bg-cyan-500/20"
                    >
                      <Crosshair className="h-3 w-3" />
                      Pick on Map
                    </button>
                  </div>

                  {featureFormError && (
                    <p className="rounded-lg border border-rose-500/40 bg-rose-950/60 p-2 text-rose-200">
                      {featureFormError}
                    </p>
                  )}

                  <input
                    required
                    placeholder="Feature name"
                    value={featName}
                    onChange={(e) => setFeatName(e.target.value)}
                    className="glass-input w-full text-xs"
                  />
                  <div className="grid grid-cols-2 gap-2">
                    <input
                      required
                      placeholder="Category"
                      value={featCategory}
                      onChange={(e) => setFeatCategory(e.target.value)}
                      className="glass-input text-xs"
                    />
                    <select
                      value={canPublishPublicFeatures(user) ? featVisibility : "private"}
                      disabled={!canPublishPublicFeatures(user)}
                      onChange={(e) =>
                        setFeatVisibility(e.target.value as FeatureVisibility)
                      }
                      className="glass-input text-xs disabled:opacity-60"
                    >
                      <option value="private">Private (only me)</option>
                      <option value="public">Public (editor/admin)</option>
                    </select>
                  </div>
                  <div className="grid grid-cols-2 gap-2">
                    <input
                      required
                      placeholder="Longitude"
                      value={lonInput}
                      onChange={(e) => setLonInput(e.target.value)}
                      className="glass-input text-xs tabular-nums"
                    />
                    <input
                      required
                      placeholder="Latitude"
                      value={latInput}
                      onChange={(e) => setLatInput(e.target.value)}
                      className="glass-input text-xs tabular-nums"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={createFeatureMutation.isPending}
                    className="w-full rounded-lg bg-gradient-to-r from-emerald-500 to-teal-500 py-1.5 font-medium text-white shadow-[0_6px_18px_-6px_rgba(16,185,129,0.55)] transition-all hover:brightness-110 disabled:opacity-50"
                  >
                    {createFeatureMutation.isPending ? "Saving..." : "Save Feature"}
                  </button>
                </form>
              ) : (
                <p className="glass-card rounded-xl p-3 text-slate-400">
                  Sign in to create private or role-authorized public features.
                </p>
              )}

              <div className="space-y-2">
                <div className="flex items-center justify-between px-0.5 text-slate-400">
                  <span className="font-medium tracking-tight tabular-nums">
                    Features in View ({featuresQuery.data?.total ?? 0})
                  </span>
                  {featuresQuery.data?.cached && (
                    <span className="rounded-full border border-emerald-500/30 bg-emerald-950/60 px-2 py-0.5 text-[10px] text-emerald-300">
                      Redis Cached
                    </span>
                  )}
                </div>
                {featureItems.map((item) => (
                  <div
                    key={item.id}
                    className={`glass-card spatial-card-hover rounded-xl p-2.5 ${
                      selectedFeatureId === item.id
                        ? "!border-cyan-400/60 bg-cyan-950/35"
                        : ""
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedFeatureId(item.id);
                          if (
                            item.geom_type === "Point" &&
                            Array.isArray(item.geometry.coordinates)
                          ) {
                            const coords = item.geometry.coordinates as number[];
                            flyToLocation({ lon: coords[0], lat: coords[1] }, 15);
                          }
                        }}
                        className="text-left font-medium text-slate-100 transition-colors hover:text-cyan-300"
                      >
                        {item.name}
                      </button>
                      <span className="shrink-0 rounded-md border border-white/10 bg-white/5 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {item.visibility} · {item.geom_type}
                      </span>
                    </div>
                    <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
                      <span>Category: {item.category}</span>
                      {user &&
                        (user.id === item.owner_id || user.role === "admin") && (
                          <button
                            type="button"
                            onClick={() => deleteFeatureMutation.mutate(item.id)}
                            className="inline-flex items-center gap-1 text-rose-400 hover:text-rose-300 hover:underline"
                          >
                            <Trash2 className="h-3 w-3" />
                            Delete
                          </button>
                        )}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}

          {/* TAB 2: ELASTICSEARCH SEARCH */}
          {activeTab === "search" && (
            <div className="space-y-3">
              <div className="glass-card space-y-2.5 rounded-xl p-3">
                <div className="flex items-center gap-1.5">
                  <Search className="h-3.5 w-3.5 text-cyan-300" />
                  <h3 className="font-semibold tracking-tight text-slate-100">
                    Elasticsearch Text + Geo Search
                  </h3>
                </div>
                <input
                  placeholder="Search places, sensors, corridors (min 2 chars)..."
                  value={searchText}
                  onChange={(e) => setSearchText(e.target.value)}
                  className="glass-input w-full text-xs"
                />
                <input
                  placeholder="Optional category..."
                  value={searchCategory}
                  onChange={(e) => setSearchCategory(e.target.value)}
                  className="glass-input w-full text-xs"
                />
                <label className="flex items-center gap-2 text-slate-300">
                  <input
                    type="checkbox"
                    checked={boundToViewport}
                    onChange={(e) => setBoundToViewport(e.target.checked)}
                    className="rounded border-white/20 bg-slate-900 text-cyan-400 focus:ring-cyan-400"
                  />
                  Restrict to current map bounding box
                </label>
              </div>

              {isAdminUser(user) && (
                <div className="glass-card space-y-2 rounded-xl p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-200">
                      Admin Index Maintenance
                    </span>
                    <button
                      type="button"
                      disabled={reindexMutation.isPending}
                      onClick={() => reindexMutation.mutate()}
                      className="btn-spatial-primary px-2.5 py-1 text-xs"
                    >
                      {reindexMutation.isPending
                        ? "Re-indexing..."
                        : "Rebuild ES from PostGIS"}
                    </button>
                  </div>
                  {reindexMutation.data && (
                    <p className="text-[11px] text-emerald-300 tabular-nums">
                      Re-indexed {reindexMutation.data.indexed_count} features into{" "}
                      {reindexMutation.data.new_index}.
                    </p>
                  )}
                </div>
              )}

              {searchQuery.error instanceof ApiRequestError && (
                <div className="glass-card rounded-xl border-amber-500/40 bg-amber-950/60 p-2.5 text-amber-200">
                  Search Unavailable ({searchQuery.error.status}):{" "}
                  {searchQuery.error.message}
                </div>
              )}

              {searchQuery.data && (
                <div className="space-y-2">
                  <p className="px-0.5 text-slate-400 tabular-nums">
                    Results: {searchQuery.data.total}
                    {searchQuery.data.cached ? " (Cached)" : ""}
                  </p>
                  {searchQuery.data.hits.map((hit) => (
                    <button
                      key={hit.id}
                      type="button"
                      onClick={() => {
                        setSelectedFeatureId(hit.id);
                        flyToLocation(hit.centroid, 15);
                      }}
                      className="glass-card spatial-card-hover block w-full rounded-xl p-2.5 text-left"
                    >
                      <div className="font-medium text-slate-100">{hit.name}</div>
                      <div className="mt-0.5 text-[11px] text-slate-400 tabular-nums">
                        {hit.category} · {hit.geom_type} · ({hit.centroid.lat.toFixed(4)},{" "}
                        {hit.centroid.lon.toFixed(4)})
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* TAB 3: OSRM + ML SMART ROUTING */}
          {activeTab === "routing" && (
            <div className="space-y-3">
              <form
                onSubmit={(e) => void handleComputeRoute(e)}
                className="glass-card space-y-2.5 rounded-xl p-3"
              >
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 font-semibold tracking-tight text-slate-100">
                    <Navigation className="h-3.5 w-3.5 text-cyan-300" />
                    OSRM Route Planner
                  </span>
                  <button
                    type="button"
                    onClick={clearRoute}
                    className="inline-flex items-center gap-1 text-[11px] text-slate-400 transition-colors hover:text-slate-100"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Reset
                  </button>
                </div>

                {routingError && (
                  <p className="rounded-lg border border-rose-500/40 bg-rose-950/60 p-2 text-rose-200">
                    {routingError}
                  </p>
                )}

                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Origin (lon, lat)</span>
                    <button
                      type="button"
                      onClick={() => setInteractionMode("pick_origin")}
                      className="text-[11px] text-emerald-400 hover:text-emerald-300 hover:underline"
                    >
                      Click on Map
                    </button>
                  </div>
                  <div className="mt-1 grid grid-cols-2 gap-2">
                    <input
                      required
                      placeholder="Origin lon"
                      value={origLon}
                      onChange={(e) => setOrigLon(e.target.value)}
                      className="glass-input text-xs tabular-nums"
                    />
                    <input
                      required
                      placeholder="Origin lat"
                      value={origLat}
                      onChange={(e) => setOrigLat(e.target.value)}
                      className="glass-input text-xs tabular-nums"
                    />
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">Destination (lon, lat)</span>
                    <button
                      type="button"
                      onClick={() => setInteractionMode("pick_destination")}
                      className="text-[11px] text-rose-400 hover:text-rose-300 hover:underline"
                    >
                      Click on Map
                    </button>
                  </div>
                  <div className="mt-1 grid grid-cols-2 gap-2">
                    <input
                      required
                      placeholder="Dest lon"
                      value={destLon}
                      onChange={(e) => setDestLon(e.target.value)}
                      className="glass-input text-xs tabular-nums"
                    />
                    <input
                      required
                      placeholder="Dest lat"
                      value={destLat}
                      onChange={(e) => setDestLat(e.target.value)}
                      className="glass-input text-xs tabular-nums"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  <select
                    value={routeProfile}
                    onChange={(e) =>
                      setRouteProfile(e.target.value as TravelProfile)
                    }
                    className="glass-input text-xs"
                  >
                    <option value="driving">Driving</option>
                    <option value="cycling">Cycling</option>
                    <option value="walking">Walking</option>
                  </select>
                  <select
                    value={routeObjective}
                    onChange={(e) =>
                      setRouteObjective(e.target.value as RouteObjective)
                    }
                    className="glass-input text-xs"
                  >
                    <option value="fastest">Fastest (Baseline)</option>
                    <option value="shortest">Shortest Distance</option>
                    <option value="lowest_predicted_eta">
                      Smart: Lowest Predicted ETA (+15m)
                    </option>
                    <option value="balanced_eta_risk">
                      Smart: Balanced ETA + Hazard Risk
                    </option>
                  </select>
                </div>

                {routeObjective === "balanced_eta_risk" && (
                  <div className="flex items-center justify-between gap-2 text-[11px] text-slate-300">
                    <span>Hazard Risk Weight (0–5):</span>
                    <input
                      type="number"
                      min="0"
                      max="5"
                      step="0.05"
                      value={riskWeightInput}
                      onChange={(e) => setRiskWeightInput(e.target.value)}
                      className="glass-input w-20 py-0.5 text-right text-xs tabular-nums"
                    />
                  </div>
                )}

                <button
                  type="submit"
                  disabled={computeRouteMutation.isPending}
                  className="btn-spatial-primary w-full py-1.5"
                >
                  {computeRouteMutation.isPending ? "Computing..." : "Compute Route"}
                </button>
              </form>

              {activeRoute && (
                <div className="glass-card spatial-card-hover space-y-2.5 rounded-xl p-3">
                  {(activeRoute.is_mock || activeRoute.fallback_used) && (
                    <div className="rounded-lg border border-amber-500/45 bg-amber-950/65 p-2 text-[11px] text-amber-200">
                      {activeRoute.warning ?? describeSmartRouteStatus(activeRoute).summary}
                    </div>
                  )}

                  {activeRoute.prediction_trace && (
                    <div className="space-y-1 rounded-lg border border-indigo-400/35 bg-indigo-950/45 p-2.5 text-[11px] text-indigo-100">
                      <div className="flex items-center justify-between font-medium">
                        <span className="tabular-nums">
                          Predictive Trace (+{activeRoute.prediction_trace.horizon_minutes}m)
                        </span>
                        {activeRoute.prediction_trace.is_synthetic_data && (
                          <span className="rounded-md border border-amber-500/40 bg-amber-900/60 px-1.5 py-0.5 text-[9px] uppercase text-amber-100">
                            Synthetic Sample Model
                          </span>
                        )}
                      </div>
                      <div className="text-[10px] text-indigo-200 tabular-nums">
                        {describeSmartRouteStatus(activeRoute).summary} · Hazard{" "}
                        {(activeRoute.prediction_trace.mean_hazard_risk * 100).toFixed(0)}%
                      </div>
                      {activeRoute.baseline_duration_seconds != null && (
                        <div className="text-[10px] text-slate-300 tabular-nums">
                          Baseline Free-Flow/OSRM:{" "}
                          {formatDuration(activeRoute.baseline_duration_seconds)} → Predicted:{" "}
                          {formatDuration(activeRoute.duration_seconds)}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="flex items-center justify-between text-sm font-semibold tracking-tight text-slate-50 tabular-nums">
                    <span>{formatDistance(activeRoute.distance_meters)}</span>
                    <span className="text-cyan-300">
                      {formatDuration(activeRoute.duration_seconds)}
                    </span>
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Provider: {activeRoute.provider} · {activeRoute.profile} (
                    {activeRoute.objective})
                  </div>

                  {user && (
                    <div className="flex gap-2 pt-1">
                      <input
                        placeholder="Name to save route..."
                        value={saveRouteName}
                        onChange={(e) => setSaveRouteName(e.target.value)}
                        className="glass-input flex-1 text-xs"
                      />
                      <button
                        type="button"
                        onClick={() => void handleSaveRoute()}
                        disabled={!saveRouteName.trim() || saveRouteMutation.isPending}
                        className="btn-spatial-primary px-3 py-1 text-xs"
                      >
                        Save
                      </button>
                    </div>
                  )}

                  {activeRoute.steps.length > 0 && (
                    <ul className="spatial-scroll max-h-36 space-y-1 overflow-y-auto border-t border-white/10 pt-2 text-[11px] text-slate-300 tabular-nums">
                      {activeRoute.steps.map((st, idx) => (
                        <li key={idx}>
                          {idx + 1}. {st.instruction} (
                          {formatDistance(st.distance_meters)})
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              )}

              {user && savedRoutesQuery.data && savedRoutesQuery.data.length > 0 && (
                <div className="space-y-2">
                  <h4 className="px-0.5 font-medium text-slate-300">My Saved Routes</h4>
                  {savedRoutesQuery.data.map((sr) => (
                    <div
                      key={sr.id}
                      className="glass-card spatial-card-hover flex items-center justify-between rounded-xl p-2.5"
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setRouteOrigin(sr.origin);
                          setRouteDestination(sr.destination);
                          setActiveRoute({
                            profile: sr.profile,
                            objective: sr.objective,
                            origin: sr.origin,
                            destination: sr.destination,
                            waypoints: sr.waypoints,
                            geometry: sr.geometry,
                            distance_meters: sr.distance_meters,
                            duration_seconds: sr.duration_seconds,
                            steps: [],
                            provider: sr.provider,
                            is_mock: sr.is_mock,
                            warning: sr.is_mock
                              ? "Saved from local dev geodesic mock adapter."
                              : null,
                            cached: false,
                          });
                          flyToLocation(sr.origin, 13);
                        }}
                        className="text-left text-slate-200 hover:text-cyan-300"
                      >
                        <div className="font-medium">{sr.name}</div>
                        <div className="text-[10px] text-slate-400 tabular-nums">
                          {formatDistance(sr.distance_meters)} · {sr.provider}
                        </div>
                      </button>
                      <button
                        type="button"
                        onClick={() => deleteSavedRouteMutation.mutate(sr.id)}
                        className="text-[11px] text-rose-400 hover:underline"
                      >
                        Delete
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* TAB 4: 3D GAUSSIAN SPLATTING */}
          {activeTab === "3dgs" && <ReconstructionPanel />}

          {/* TAB 5: COMPUTER VISION */}
          {activeTab === "vision" && <VisionPanel />}

          {/* TAB 6: AI COPILOT / MCP AGENT */}
          {activeTab === "copilot" && <AgentPanel />}
        </div>
      </aside>
    </div>
  );
}
