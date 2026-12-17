import { create } from "zustand";
import { isValidBboxTuple, isValidLonLat } from "@/lib/geo-validation";
import type {
  CoordinatePoint,
  RouteComputeResponse,
  RouteObjective,
  TravelProfile,
} from "@/types/api";

export type MapInteractionMode =
  | "browse"
  | "pick_origin"
  | "pick_destination"
  | "add_point";

export type SidebarTab =
  | "features"
  | "search"
  | "routing"
  | "3dgs"
  | "vision"
  | "copilot";

export interface MapWorkspaceState {
  activeTab: SidebarTab;
  center: CoordinatePoint;
  zoom: number;
  viewportBbox: [number, number, number, number] | null;
  categoryFilter: string;
  visibilityFilter: "all" | "public" | "private";
  selectedFeatureId: string | null;
  interactionMode: MapInteractionMode;
  pendingPointDraft: CoordinatePoint | null;

  routeOrigin: CoordinatePoint | null;
  routeDestination: CoordinatePoint | null;
  routeProfile: TravelProfile;
  routeObjective: RouteObjective;
  activeRoute: RouteComputeResponse | null;

  setActiveTab: (tab: SidebarTab) => void;
  setViewport: (
    center: CoordinatePoint,
    zoom: number,
    bbox?: [number, number, number, number] | null
  ) => void;
  flyToLocation: (target: CoordinatePoint, zoom?: number) => void;
  setCategoryFilter: (category: string) => void;
  setVisibilityFilter: (vis: "all" | "public" | "private") => void;
  setSelectedFeatureId: (id: string | null) => void;
  setInteractionMode: (mode: MapInteractionMode) => void;
  handleMapCoordinateClick: (pt: CoordinatePoint) => void;
  setRouteOrigin: (pt: CoordinatePoint | null) => void;
  setRouteDestination: (pt: CoordinatePoint | null) => void;
  setRouteProfile: (profile: TravelProfile) => void;
  setRouteObjective: (objective: RouteObjective) => void;
  setActiveRoute: (route: RouteComputeResponse | null) => void;
  clearRoute: () => void;
  clearPendingPointDraft: () => void;
}

const DEFAULT_CENTER: CoordinatePoint = { lon: 77.5946, lat: 12.9716 };

export const useMapStore = create<MapWorkspaceState>()((set, get) => ({
  activeTab: "features",
  center: DEFAULT_CENTER,
  zoom: 12,
  viewportBbox: null,
  categoryFilter: "",
  visibilityFilter: "all",
  selectedFeatureId: null,
  interactionMode: "browse",
  pendingPointDraft: null,

  routeOrigin: null,
  routeDestination: null,
  routeProfile: "driving",
  routeObjective: "fastest",
  activeRoute: null,

  setActiveTab: (tab) => set({ activeTab: tab }),

  setViewport: (center, zoom, bbox) => {
    if (!isValidLonLat(center.lon, center.lat)) {
      return;
    }
    const validBbox = bbox && isValidBboxTuple(bbox) ? bbox : get().viewportBbox;
    set({ center, zoom, viewportBbox: validBbox });
  },

  flyToLocation: (target, zoom = 14) => {
    if (!isValidLonLat(target.lon, target.lat)) {
      return;
    }
    set({ center: target, zoom });
  },

  setCategoryFilter: (category) => set({ categoryFilter: category }),
  setVisibilityFilter: (vis) => set({ visibilityFilter: vis }),
  setSelectedFeatureId: (id) => set({ selectedFeatureId: id }),
  setInteractionMode: (mode) => set({ interactionMode: mode }),

  handleMapCoordinateClick: (pt) => {
    if (!isValidLonLat(pt.lon, pt.lat)) {
      return;
    }
    const mode = get().interactionMode;
    if (mode === "pick_origin") {
      set({
        routeOrigin: pt,
        interactionMode: get().routeDestination ? "browse" : "pick_destination",
        activeTab: "routing",
      });
    } else if (mode === "pick_destination") {
      set({
        routeDestination: pt,
        interactionMode: "browse",
        activeTab: "routing",
      });
    } else if (mode === "add_point") {
      set({
        pendingPointDraft: pt,
        interactionMode: "browse",
        activeTab: "features",
      });
    }
  },

  setRouteOrigin: (pt) => set({ routeOrigin: pt }),
  setRouteDestination: (pt) => set({ routeDestination: pt }),
  setRouteProfile: (profile) => set({ routeProfile: profile }),
  setRouteObjective: (objective) => set({ routeObjective: objective }),
  setActiveRoute: (route) => set({ activeRoute: route }),
  clearRoute: () =>
    set({
      routeOrigin: null,
      routeDestination: null,
      activeRoute: null,
      interactionMode: "browse",
    }),
  clearPendingPointDraft: () => set({ pendingPointDraft: null }),
}));
