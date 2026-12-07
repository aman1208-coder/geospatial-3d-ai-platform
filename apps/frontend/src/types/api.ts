export type UserRole = "viewer" | "editor" | "admin";
export type FeatureVisibility = "public" | "private";
export type GeomType = "Point" | "LineString" | "Polygon";
export type TravelProfile = "driving" | "walking" | "cycling";
export type RouteObjective = "fastest" | "shortest";

export interface CoordinatePoint {
  lon: number;
  lat: number;
}

export interface UserResponse {
  id: string;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface TokenPairResponse {
  access_token: string;
  refresh_token: string;
  token_type: "bearer";
  expires_in: number;
  user: UserResponse;
}

export interface GeoJSONGeometry {
  type: GeomType;
  coordinates: unknown;
}

export interface FeatureItem {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  category: string;
  visibility: FeatureVisibility;
  geom_type: GeomType;
  geometry: GeoJSONGeometry;
  properties: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface FeatureCollectionResponse {
  type: "FeatureCollection";
  total: number;
  items: FeatureItem[];
  cached: boolean;
}

export interface FeatureCreatePayload {
  name: string;
  description?: string | null;
  category: string;
  visibility: FeatureVisibility;
  geometry: GeoJSONGeometry;
  properties?: Record<string, unknown>;
}

export interface SearchHitItem {
  id: string;
  owner_id: string;
  name: string;
  description: string | null;
  category: string;
  visibility: FeatureVisibility;
  geom_type: GeomType;
  centroid: CoordinatePoint;
  geometry: GeoJSONGeometry;
  properties: Record<string, unknown>;
  score: number | null;
  distance_meters: number | null;
}

export interface SearchResponse {
  query: string | null;
  total: number;
  hits: SearchHitItem[];
  cached: boolean;
}

export interface RouteStep {
  instruction: string;
  distance_meters: number;
  duration_seconds: number;
}

export interface RouteComputeRequest {
  origin: CoordinatePoint;
  destination: CoordinatePoint;
  waypoints?: CoordinatePoint[];
  profile: TravelProfile;
  objective: RouteObjective;
}

export interface RouteComputeResponse {
  profile: TravelProfile;
  objective: RouteObjective;
  origin: CoordinatePoint;
  destination: CoordinatePoint;
  waypoints: CoordinatePoint[];
  geometry: {
    type: "LineString";
    coordinates: number[][];
  };
  distance_meters: number;
  duration_seconds: number;
  steps: RouteStep[];
  provider: string;
  is_mock: boolean;
  warning: string | null;
  cached: boolean;
}

export interface SavedRouteItem {
  id: string;
  user_id: string;
  name: string;
  profile: TravelProfile;
  objective: RouteObjective;
  origin: CoordinatePoint;
  destination: CoordinatePoint;
  waypoints: CoordinatePoint[];
  geometry: {
    type: "LineString";
    coordinates: number[][];
  };
  distance_meters: number;
  duration_seconds: number;
  provider: string;
  is_mock: boolean;
  created_at: string;
}

export interface ReindexSummaryResponse {
  status: "completed";
  alias: string;
  new_index: string;
  indexed_count: number;
  removed_indices: string[];
}

export interface ReadinessResponse {
  status: "ready" | "degraded";
  service: string;
  version: string;
  checks: Record<string, string>;
  circuit_breakers: Array<{
    service: string;
    state: string;
    failure_count: number;
    retry_after_seconds: number;
  }>;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export type ArtifactType = "ply" | "splat" | "cameras_json" | "preview";

export interface ArtifactMetadataItem {
  id: string;
  artifact_type: ArtifactType;
  content_type: string;
  size_bytes: number;
  sha256: string;
  gaussian_count: number | null;
  pipeline_engine: string;
  pipeline_version: string;
  is_mock: boolean;
  created_at: string;
}

export interface ArtifactSignedDownloadItem extends ArtifactMetadataItem {
  download_url: string;
  expires_in_seconds: number | null;
  cache_control: string;
  delivery_mode: string;
}

export interface ReconstructionJobItem {
  id: string;
  owner_id: string;
  feature_id: string | null;
  name: string;
  visibility: FeatureVisibility;
  status: JobStatus;
  stage: string;
  progress_percent: number;
  input_format: string;
  image_count: number;
  has_colmap_poses: boolean;
  source_size_bytes: number;
  pipeline_engine: string;
  pipeline_version: string;
  is_mock: boolean;
  attempt_count: number;
  max_retries: number;
  timeout_seconds: number;
  cancel_requested: boolean;
  error_code: string | null;
  error_message: string | null;
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  artifacts: ArtifactMetadataItem[];
  idempotent_replay: boolean;
  warning: string | null;
  queued_at: string;
  started_at: string | null;
  completed_at: string | null;
  updated_at: string;
}

export interface JobListResponse {
  total: number;
  items: ReconstructionJobItem[];
}

export interface JobAssetDeliveryResponse {
  job_id: string;
  visibility: FeatureVisibility;
  pipeline_engine: string;
  pipeline_version: string;
  is_mock: boolean;
  warning: string | null;
  assets: ArtifactSignedDownloadItem[];
}

export interface WsTicketResponse {
  ticket: string;
  expires_in_seconds: number;
}

export interface JobProgressWsEvent {
  event: "snapshot" | "progress" | "terminal";
  job_id: string;
  status: JobStatus;
  stage: string;
  progress_percent: number;
  attempt_count: number;
  pipeline_engine: string;
  pipeline_version: string;
  is_mock: boolean;
  error_code: string | null;
  error_message: string | null;
  updated_at: string;
}
