# Phase 4 Data Dictionary, Feature Specification & Real-Data Onboarding

## 1. Governance, Privacy & Lawful-Basis Guardrails
- **Zero Scraping & Zero Personal Data:** `/services/ml-routing` operates strictly on **aggregated road-segment telemetry** (`segment_id` + `5-minute` UTC time buckets).
- **Automated PII Rejection ([schema.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/ml-routing/routing/data/schema.py)):** Any CSV or Parquet dataset containing personal, device, or vehicle-identifying columns (`user_id`, `driver_id`, `person_id`, `device_id`, `advertising_id`, `imei`, `imsi`, `mac_address`, `ip_address`, `phone_number`, `email`, `license_plate`, `vin`, `home_address`, `raw_gps_trace`, `trip_user_hash`) is rejected immediately with `TelemetryValidationError`.
- **Synthetic Sample Disclaimer:** When `ML_DATASET_PATH` is unset in `development`/`test` (`ALLOW_SYNTHETIC_SAMPLE_PIPELINE=true`), the service generates clearly labeled synthetic 5-minute corridor telemetry (`is_synthetic_data: true`). In `staging`/`production`, `ALLOW_SYNTHETIC_SAMPLE_PIPELINE` is blocked by `MLRoutingSettings`.

---

## 2. Raw Telemetry Input Contract (CSV / Parquet)

All timestamps must align to exact `5-minute` UTC boundaries (`%Y-%m-%dT%H:%M:%SZ`) with no duplicate `(segment_id, timestamp_utc)` pairs.

### 2.1 Required Columns

| Column | Dtype | Permitted Range | Unit | Description |
| :--- | :--- | :--- | :--- | :--- |
| `segment_id` | `string` | `1..64` non-empty chars | — | Canonical road-segment identifier mapped to a corridor `LineString`. |
| `timestamp_utc` | `datetime (UTC)` | Exact `5-min` grid | ISO-8601 UTC | Bucket end timestamp $t$ covering observations in $(t - 5\text{m}, t]$. |
| `speed_kph` | `float32` | `[0.5, 180.0]` | `km/h` | Harmonic/space-mean segment traffic speed during bucket $t$. |
| `free_flow_speed_kph` | `float32` | `[10.0, 150.0]` | `km/h` | Reference uncongested segment speed. |
| `length_meters` | `float32` | `[5.0, 100000.0]` | `meters` | Physical road-segment length ($T_{\text{free}} = \frac{\text{length\_meters}}{\text{free\_flow\_speed\_kph} / 3.6}$). |
| `volume_veh_per_5m` | `float32` | `[0.0, 5000.0]` | `vehicles / 5m` | Aggregated vehicle count traversing the segment during bucket $t$. |
| `occupancy_pct` | `float32` | `[0.0, 100.0]` | `%` | Detector lane-occupancy percentage. |
| `road_class` | `string` | `motorway \| arterial \| collector \| local` | — | Functional road hierarchy class. |
| `lanes` | `int16` | `[1, 12]` | `lanes` | Directional through-lane count. |

### 2.2 Optional Aggregated Phase 3 Vision Columns (Non-Personal Scene Summaries)

| Column | Dtype | Default When Missing | Range | Source & Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `cv_vehicle_count` | `float32` | `0.0` (`cv_available=0`) | `>= 0.0` | Phase 3 YOLO11 aggregated vehicle count on fixed corridor camera at $\le t$. |
| `cv_obstacle_area_ratio` | `float32` | `0.0` | `[0.0, 1.0]` | Phase 3 SegFormer obstacle/work-zone pixel area ratio at $\le t$. |
| `cv_water_area_ratio` | `float32` | `0.0` | `[0.0, 1.0]` | Phase 3 SegFormer standing-water/flood pixel area ratio at $\le t$. |
| `cv_visibility_score` | `float32` | `1.0` | `[0.0, 1.0]` | Phase 3 Depth Anything V2 scene clarity score (`1.0` = clear, lower = degraded). |

---

## 3. Engineered Features & Prediction Targets

### 3.1 Prediction Targets (`+15 minutes`, `horizon_steps = 3`)
- **Sequential LSTM Target (`target_speed_kph_t_plus_15m`):** $\text{speed\_kph}(t + 15\text{ min}) \in [1.0, 180.0]$.
- **Tabular XGBoost Target (`target_eta_multiplier_t_plus_15m`):** $\text{clip}\!\left(\frac{\text{free\_flow\_speed\_kph}}{\max(\text{speed\_kph}(t + 15\text{ min}), 2.0)}, 0.5, 10.0\right)$.

### 3.2 Stage-1 PyTorch LSTM Input Tensor (`[B, 12, 7]`)
12 contiguous `5-minute` steps $[t - 55\text{m}, \dots, t]$ standardized using `train`-only `StandardScaler` parameters (`seq_scaler_mean`, `seq_scaler_std`):
1. `speed_kph`
2. `free_flow_speed_kph`
3. `volume_veh_per_5m`
4. `occupancy_pct`
5. `hour_sin` $=\sin(2\pi \cdot \text{hour}/24)$
6. `hour_cos` $=\cos(2\pi \cdot \text{hour}/24)$
7. `is_weekend` $\in \{0, 1\}$

### 3.3 Stage-2 XGBoost Tabular Feature Vector (`24` Features)
- **Autoregressive & Rolling Telemetry ($\le t$):** `speed_kph`, `speed_lag_1` ($t-5\text{m}$), `speed_lag_3` ($t-15\text{m}$), `speed_roll_mean_12`, `speed_roll_std_12`, `volume_veh_per_5m`, `volume_roll_mean_12`, `occupancy_pct`.
- **Static Road Geometry:** `free_flow_speed_kph`, `length_meters`, `lanes`, `road_class_code` (`0..3`).
- **Cyclical Calendar:** `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_weekend`.
- **Stage-1 Causal LSTM Forecast:** `lstm_pred_speed_kph`, `lstm_implied_eta_multiplier` $=\text{clip}(\text{free\_flow} / \max(\hat{v}_{\text{lstm}}, 2.0), 0.5, 10.0)$.
- **Aggregated Phase 3 Vision Summaries:** `cv_available`, `cv_vehicle_count`, `cv_obstacle_area_ratio`, `cv_water_area_ratio`, `cv_visibility_score`.

---

## 4. Onboarding Permitted Real-World Data
1. Export permitted aggregated `5-minute` road-segment telemetry to `.csv` or `.parquet`.
2. Validate schema and PII compliance before training:
   ```powershell
   cd services/ml-routing
   .\.venv\Scripts\python.exe -m routing.cli validate-data --input C:\path\to\segment_telemetry.parquet
   ```
3. Train, evaluate against baselines, and gate release promotion:
   ```powershell
   .\.venv\Scripts\python.exe -m routing.cli train-evaluate --dataset C:\path\to\segment_telemetry.parquet
   ```
4. Configure `ML_DATASET_PATH=/data/segment_telemetry.parquet` and `ALLOW_SYNTHETIC_SAMPLE_PIPELINE=false` in staging/production.
