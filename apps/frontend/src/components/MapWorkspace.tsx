"use client";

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
import { useMapStore } from "@/store/map-store";
import type { FeatureVisibility, RouteObjective, TravelProfile } from "@/types/api";
import { AgentPanel } from "./AgentPanel";
import { AuthHeaderBar } from "./AuthHeaderBar";
import { MapCanvas } from "./MapCanvas";
import { ReconstructionPanel } from "./ReconstructionPanel";
import { VisionPanel } from "./VisionPanel";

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
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100">
      <AuthHeaderBar readinessStatus={readinessQuery.data?.status} />

      {featuresQuery.error instanceof ApiRequestError &&
        featuresQuery.error.status === 503 && (
          <div className="border-b border-amber-700/60 bg-amber-950/70 px-4 py-1.5 text-xs text-amber-200">
            Service Degraded (503): {featuresQuery.error.message}
          </div>
        )}

      <div className="flex min-h-0 flex-1">
        {/* Left Control Panel */}
        <aside className="flex w-96 flex-col border-r border-slate-800 bg-slate-900">
          <nav className="grid grid-cols-6 border-b border-slate-800 text-xs font-medium">
            {(["features", "search", "routing", "3dgs", "vision", "copilot"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setActiveTab(tab)}
                className={`py-2.5 uppercase tracking-wide text-[9px] ${
                  activeTab === tab
                    ? "border-b-2 border-sky-500 text-sky-300 bg-slate-800/50"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {tab}
              </button>
            ))}
          </nav>

          <div className="flex-1 overflow-y-auto p-4 space-y-4 text-xs">
            {/* TAB 1: FEATURES */}
            {activeTab === "features" && (
              <>
                <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
                  <h3 className="font-semibold text-slate-200">Spatial Viewport Filters</h3>
                  <div className="grid grid-cols-2 gap-2">
                    <input
                      placeholder="Category filter..."
                      value={categoryFilter}
                      onChange={(e) => setCategoryFilter(e.target.value)}
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                    />
                    <select
                      value={visibilityFilter}
                      onChange={(e) =>
                        setVisibilityFilter(
                          e.target.value as "all" | "public" | "private"
                        )
                      }
                      disabled={!user}
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100 disabled:opacity-50"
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
                    className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3"
                  >
                    <div className="flex items-center justify-between">
                      <h3 className="font-semibold text-slate-200">Add Geospatial Point</h3>
                      <button
                        type="button"
                        onClick={() => setInteractionMode("add_point")}
                        className="rounded bg-slate-800 px-2 py-0.5 text-[11px] text-sky-300 hover:bg-slate-700"
                      >
                        Pick on Map
                      </button>
                    </div>

                    {featureFormError && (
                      <p className="text-red-300">{featureFormError}</p>
                    )}

                    <input
                      required
                      placeholder="Feature name"
                      value={featName}
                      onChange={(e) => setFeatName(e.target.value)}
                      className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1"
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        required
                        placeholder="Category"
                        value={featCategory}
                        onChange={(e) => setFeatCategory(e.target.value)}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                      <select
                        value={canPublishPublicFeatures(user) ? featVisibility : "private"}
                        disabled={!canPublishPublicFeatures(user)}
                        onChange={(e) =>
                          setFeatVisibility(e.target.value as FeatureVisibility)
                        }
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1 disabled:opacity-60"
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
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                      <input
                        required
                        placeholder="Latitude"
                        value={latInput}
                        onChange={(e) => setLatInput(e.target.value)}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                    </div>
                    <button
                      type="submit"
                      disabled={createFeatureMutation.isPending}
                      className="w-full rounded bg-emerald-600 py-1.5 font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
                    >
                      {createFeatureMutation.isPending ? "Saving..." : "Save Feature"}
                    </button>
                  </form>
                ) : (
                  <p className="rounded border border-slate-800 bg-slate-950 p-3 text-slate-400">
                    Sign in to create private or role-authorized public features.
                  </p>
                )}

                <div className="space-y-2">
                  <div className="flex items-center justify-between text-slate-400">
                    <span>Features in View ({featuresQuery.data?.total ?? 0})</span>
                    {featuresQuery.data?.cached && (
                      <span className="text-[10px] text-emerald-400">Redis Cached</span>
                    )}
                  </div>
                  {featureItems.map((item) => (
                    <div
                      key={item.id}
                      className={`rounded border p-2.5 ${
                        selectedFeatureId === item.id
                          ? "border-sky-500 bg-slate-800/80"
                          : "border-slate-800 bg-slate-950"
                      }`}
                    >
                      <div className="flex items-center justify-between">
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
                          className="text-left font-medium text-slate-100 hover:text-sky-300"
                        >
                          {item.name}
                        </button>
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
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
                              className="text-red-400 hover:underline"
                            >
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
                <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
                  <h3 className="font-semibold text-slate-200">
                    Elasticsearch Text + Geo Search
                  </h3>
                  <input
                    placeholder="Search places, sensors, corridors (min 2 chars)..."
                    value={searchText}
                    onChange={(e) => setSearchText(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
                  />
                  <input
                    placeholder="Optional category..."
                    value={searchCategory}
                    onChange={(e) => setSearchCategory(e.target.value)}
                    className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5"
                  />
                  <label className="flex items-center gap-2 text-slate-300">
                    <input
                      type="checkbox"
                      checked={boundToViewport}
                      onChange={(e) => setBoundToViewport(e.target.checked)}
                    />
                    Restrict to current map bounding box
                  </label>
                </div>

                {isAdminUser(user) && (
                  <div className="rounded border border-slate-800 bg-slate-950 p-3 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-medium text-slate-200">
                        Admin Index Maintenance
                      </span>
                      <button
                        type="button"
                        disabled={reindexMutation.isPending}
                        onClick={() => reindexMutation.mutate()}
                        className="rounded bg-indigo-600 px-2.5 py-1 text-white hover:bg-indigo-500 disabled:opacity-50"
                      >
                        {reindexMutation.isPending
                          ? "Re-indexing..."
                          : "Rebuild ES from PostGIS"}
                      </button>
                    </div>
                    {reindexMutation.data && (
                      <p className="text-[11px] text-emerald-300">
                        Re-indexed {reindexMutation.data.indexed_count} features into{" "}
                        {reindexMutation.data.new_index}.
                      </p>
                    )}
                  </div>
                )}

                {searchQuery.error instanceof ApiRequestError && (
                  <div className="rounded border border-amber-700 bg-amber-950/60 p-2.5 text-amber-200">
                    Search Unavailable ({searchQuery.error.status}):{" "}
                    {searchQuery.error.message}
                  </div>
                )}

                {searchQuery.data && (
                  <div className="space-y-2">
                    <p className="text-slate-400">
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
                        className="block w-full rounded border border-slate-800 bg-slate-950 p-2.5 text-left hover:border-sky-600"
                      >
                        <div className="font-medium text-slate-100">{hit.name}</div>
                        <div className="text-[11px] text-slate-400">
                          {hit.category} · {hit.geom_type} · ({hit.centroid.lat.toFixed(4)},{" "}
                          {hit.centroid.lon.toFixed(4)})
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* TAB 3: OSRM ROUTING */}
            {activeTab === "routing" && (
              <div className="space-y-3">
                <form
                  onSubmit={(e) => void handleComputeRoute(e)}
                  className="space-y-2.5 rounded border border-slate-800 bg-slate-950 p-3"
                >
                  <div className="flex items-center justify-between">
                    <h3 className="font-semibold text-slate-200">OSRM Route Planner</h3>
                    <button
                      type="button"
                      onClick={clearRoute}
                      className="text-[11px] text-slate-400 hover:text-slate-200"
                    >
                      Reset
                    </button>
                  </div>

                  {routingError && (
                    <p className="rounded border border-red-800 bg-red-950/60 p-2 text-red-200">
                      {routingError}
                    </p>
                  )}

                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">Origin (lon, lat)</span>
                      <button
                        type="button"
                        onClick={() => setInteractionMode("pick_origin")}
                        className="text-[11px] text-emerald-400 hover:underline"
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
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                      <input
                        required
                        placeholder="Origin lat"
                        value={origLat}
                        onChange={(e) => setOrigLat(e.target.value)}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between">
                      <span className="text-slate-400">Destination (lon, lat)</span>
                      <button
                        type="button"
                        onClick={() => setInteractionMode("pick_destination")}
                        className="text-[11px] text-rose-400 hover:underline"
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
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                      <input
                        required
                        placeholder="Dest lat"
                        value={destLat}
                        onChange={(e) => setDestLat(e.target.value)}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <select
                      value={routeProfile}
                      onChange={(e) =>
                        setRouteProfile(e.target.value as TravelProfile)
                      }
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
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
                      className="rounded border border-slate-700 bg-slate-900 px-2 py-1"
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
                        className="w-20 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-right"
                      />
                    </div>
                  )}

                  <button
                    type="submit"
                    disabled={computeRouteMutation.isPending}
                    className="w-full rounded bg-indigo-600 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
                  >
                    {computeRouteMutation.isPending ? "Computing..." : "Compute Route"}
                  </button>
                </form>

                {activeRoute && (
                  <div className="space-y-2 rounded border border-slate-800 bg-slate-950 p-3">
                    {(activeRoute.is_mock || activeRoute.fallback_used) && (
                      <div className="rounded border border-amber-600/80 bg-amber-950/80 p-2 text-[11px] text-amber-200">
                        {activeRoute.warning ?? describeSmartRouteStatus(activeRoute).summary}
                      </div>
                    )}

                    {activeRoute.prediction_trace && (
                      <div className="space-y-1 rounded border border-indigo-700/70 bg-indigo-950/50 p-2 text-[11px] text-indigo-100">
                        <div className="flex items-center justify-between font-medium">
                          <span>Predictive Trace (+{activeRoute.prediction_trace.horizon_minutes}m)</span>
                          {activeRoute.prediction_trace.is_synthetic_data && (
                            <span className="rounded bg-amber-800/80 px-1.5 py-0.5 text-[9px] uppercase text-amber-100">
                              Synthetic Sample Model
                            </span>
                          )}
                        </div>
                        <div className="text-[10px] text-indigo-200">
                          {describeSmartRouteStatus(activeRoute).summary} · Hazard{" "}
                          {(activeRoute.prediction_trace.mean_hazard_risk * 100).toFixed(0)}%
                        </div>
                        {activeRoute.baseline_duration_seconds != null && (
                          <div className="text-[10px] text-slate-300">
                            Baseline Free-Flow/OSRM:{" "}
                            {formatDuration(activeRoute.baseline_duration_seconds)} → Predicted:{" "}
                            {formatDuration(activeRoute.duration_seconds)}
                          </div>
                        )}
                      </div>
                    )}

                    <div className="flex items-center justify-between font-medium">
                      <span>{formatDistance(activeRoute.distance_meters)}</span>
                      <span>{formatDuration(activeRoute.duration_seconds)}</span>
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
                          className="flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1"
                        />
                        <button
                          type="button"
                          onClick={() => void handleSaveRoute()}
                          disabled={!saveRouteName.trim() || saveRouteMutation.isPending}
                          className="rounded bg-sky-600 px-2.5 py-1 text-white hover:bg-sky-500 disabled:opacity-50"
                        >
                          Save
                        </button>
                      </div>
                    )}

                    {activeRoute.steps.length > 0 && (
                      <ul className="max-h-36 space-y-1 overflow-y-auto border-t border-slate-800 pt-2 text-[11px] text-slate-300">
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
                    <h4 className="font-medium text-slate-300">My Saved Routes</h4>
                    {savedRoutesQuery.data.map((sr) => (
                      <div
                        key={sr.id}
                        className="flex items-center justify-between rounded border border-slate-800 bg-slate-950 p-2"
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
                          className="text-left text-slate-200 hover:text-sky-300"
                        >
                          <div>{sr.name}</div>
                          <div className="text-[10px] text-slate-400">
                            {formatDistance(sr.distance_meters)} · {sr.provider}
                          </div>
                        </button>
                        <button
                          type="button"
                          onClick={() => deleteSavedRouteMutation.mutate(sr.id)}
                          className="text-[11px] text-red-400 hover:underline"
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

        {/* Main Interactive MapLibre Canvas */}
        <section className="min-w-0 flex-1">
          <MapCanvas features={featureItems} />
        </section>
      </div>
    </div>
  );
}
