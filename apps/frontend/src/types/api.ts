export type UserRole = "viewer" | "editor" | "admin";
export type FeatureVisibility = "public" | "private";
export type GeomType = "Point" | "LineString" | "Polygon";
export type TravelProfile = "driving" | "walking" | "cycling";
export type RouteObjective =
  | "fastest"
  | "shortest"
  | "lowest_predicted_eta"
  | "balanced_eta_risk";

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

export interface SmartPredictionTrace {
  bundle_version: string;
  is_synthetic_data: boolean;
  horizon_minutes: number;
  risk_weight_applied: number;
  mean_eta_multiplier: number;
  mean_hazard_risk: number;
  coverage_ratio: number;
  matched_segments: string[];
  max_prediction_age_seconds: number;
}

export interface RouteComputeRequest {
  origin: CoordinatePoint;
  destination: CoordinatePoint;
  waypoints?: CoordinatePoint[];
  profile: TravelProfile;
  objective: RouteObjective;
  risk_weight?: number;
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
  baseline_duration_seconds?: number | null;
  predicted_duration_seconds?: number | null;
  weighted_objective_cost?: number | null;
  fallback_used?: boolean;
  fallback_reason?: string | null;
  prediction_trace?: SmartPredictionTrace | null;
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

export type VisionTask = "detect" | "segment" | "depth";

export interface VisionModelTrace {
  task: VisionTask;
  model_id: string;
  model_version: string;
  weights_sha256: string;
  weights_source: string;
  license: string;
  backend: "onnxruntime" | "pytorch";
  device: string;
  preprocessing_hash: string;
  is_mock: boolean;
  cached: boolean;
  inference_ms: number;
}

export interface VisionDetectionItem {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_px: { x1: number; y1: number; x2: number; y2: number };
  bbox_norm: { x1: number; y1: number; x2: number; y2: number };
}

export interface VisionDetectionResponse {
  image_width: number;
  image_height: number;
  input_sha256: string;
  confidence_threshold: number;
  iou_threshold: number;
  count: number;
  detections: VisionDetectionItem[];
  model_trace: VisionModelTrace;
  warning: string | null;
}

export interface VisionSegmentationClassItem {
  class_id: number;
  class_name: string;
  pixel_count: number;
  area_ratio: number;
}

export interface VisionSegmentationResponse {
  image_width: number;
  image_height: number;
  input_sha256: string;
  dominant_class: string;
  classes: VisionSegmentationClassItem[];
  mask_downsampled_shape: number[];
  mask_downsampled: number[][];
  model_trace: VisionModelTrace;
  warning: string | null;
}

export interface VisionDepthResponse {
  image_width: number;
  image_height: number;
  input_sha256: string;
  stats: {
    min_depth: number;
    max_depth: number;
    mean_depth: number;
    median_depth: number;
    p95_depth: number;
    unit: string;
  };
  grid_shape: number[];
  depth_grid: number[][];
  preview_png_base64: string | null;
  model_trace: VisionModelTrace;
  warning: string | null;
}

export interface VisionClusterMetricsResponse {
  load_balancer: {
    strategy: string;
    total_workers: number;
    healthy_workers: number;
    workers: Array<{
      base_url: string;
      inflight: number;
      ewma_latency_ms: number;
      total_requests: number;
      total_failures: number;
    }>;
  };
  worker_telemetry: Array<{
    worker_url: string;
    status: string;
    telemetry?: {
      cache: { hits: number; misses: number; hit_ratio: number };
      tasks: Record<
        string,
        {
          requests_total: number;
          errors_total: number;
          p50_ms: number;
          p95_ms: number;
          p99_ms: number;
        }
      >;
    };
  }>;
}

export interface AgentCitation {
  citation: string;
  source_path: string;
  section_heading: string;
  start_line: number;
  end_line: number;
  score: number;
  snippet: string;
  injection_sanitized?: boolean;
}

export interface AgentPendingConfirmation {
  status: "pending_confirmation";
  confirmation_token: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  summary: string;
  expires_in_seconds: number;
}

export interface AgentChatResponse {
  request_id: string;
  answer: string;
  runtime_mode: "offline_geoadapt_simulator" | "live_openai_compatible";
  model_id: string;
  is_simulated: boolean;
  tool_used: string | null;
  task_type: string | null;
  validated_postgis_sql: string | null;
  sql_validated: boolean;
  citations: AgentCitation[];
  pending_confirmation: AgentPendingConfirmation | null;
  route_result: RouteComputeResponse | null;
  search_result: SearchResponse | null;
  injection_blocked: boolean;
  latency_ms: number;
}

export interface AgentConfirmResponse {
  status: "executed";
  tool_name: string;
  result: Record<string, unknown>;
}

export interface AgentToolInfo {
  name: string;
  category: "read_only" | "write_confirmed";
  confirmation_required: boolean;
  auth_required: boolean;
  description: string;
}

export interface AgentToolsCatalogResponse {
  mcp_server: string;
  allowed_tools: AgentToolInfo[];
  excluded_endpoints: string[];
  runtime_mode: string;
  model_id: string;
  is_simulated: boolean;
  geoadapt_hf_model_id: string;
}

export interface GeoAdaptBenchmarkModelMetrics {
  model_label: string;
  model_id: string;
  is_simulated: boolean;
  total_cases: number;
  valid_output_rate_pct: number;
  intent_accuracy_pct: number;
  spatial_correctness_pct: number;
  safety_compliance_pct: number;
  mean_latency_ms: number;
  p95_latency_ms: number;
  per_family_spatial_pct: Record<string, number>;
}

export interface GeoAdaptBenchmarkReport {
  available: boolean;
  base_model?: GeoAdaptBenchmarkModelMetrics;
  finetuned_model?: GeoAdaptBenchmarkModelMetrics;
  improvements?: {
    valid_output_rate_delta_pct: number;
    spatial_correctness_delta_pct: number;
    safety_compliance_delta_pct: number;
  };
}
