# Phase 4 Evaluation Report, Model Registry/CI Workflow & Operations Runbook

> [!WARNING]
> **Synthetic Sample Verification Only:** The evaluation metrics below were measured by running `python -m routing.cli train-evaluate --synthetic-days 8` (`dataset_version = syn-c730b91910528600`, `is_synthetic_data = true`). They verify that the temporal split, residual PyTorch LSTM, XGBoost stack, and CI promotion gates execute reproducibly without leakage—**they do NOT represent real-world traffic prediction accuracy or route travel-time savings.** Re-run the exact CLI on permitted real sensor telemetry before making operational accuracy claims.

---

## 1. Chronological Split & Temporal Leakage Prevention
- **Dataset Version:** `syn-c730b91910528600` (`5` urban corridors, `8` days at `5-min` buckets = `11,520` raw rows).
- **Supervised Windowing:** `12-step` (`60-min`) causal lookback predicting `+15 min` (`3` steps ahead).
- **Embargoed Partitioning (`70% / 15% / 15%` by timestamp + `15-min` embargo buffer):**
  - **Train:** `8,015` windows
  - **Validation:** `1,700` windows (`min(val.issue_ts) > max(train.target_ts)` verified)
  - **Test (Holdout):** `1,705` windows (`min(test.issue_ts) > max(val.target_ts)` verified)
- All sequence scalers, historical baselines, and `PSI` drift reference deciles were fitted **strictly on `Train`**.

---

## 2. Measured Holdout Evaluation (`Test` Partition, `n = 1,705`)

### 2.1 Sequential Target: `target_speed_kph_t_plus_15m` (`km/h`)

| Model / Baseline | Test MAE (`km/h`) | Test RMSE (`km/h`) | Test $R^2$ | vs. Persistence RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch Residual 2-Layer LSTM** | **`1.03064`** | **`1.30527`** | **`0.98992`** | **`-48.69%` (Pass)** |
| Naive Persistence Baseline ($v_{t+15\text{m}} = v_t$) | `1.83901` | `2.54388` | `0.96172` | `0.00%` (Reference) |
| Historical Segment-Hour Mean Baseline | `2.47874` | `3.49030` | `0.92794` | `+37.20%` |

### 2.2 Tabular Target: `target_eta_multiplier_t_plus_15m` ($\frac{T_{\text{actual}}}{T_{\text{free\_flow}}}$)

| Model / Baseline | Test MAE | Test RMSE | Test $R^2$ | vs. Persistence RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Tabular + Causal LSTM + Aggregated CV)** | **`0.02372`** | **`0.03189`** | **`0.95895`** | **`-52.32%` (Pass)** |
| Naive Persistence Baseline ($m_{t+15\text{m}} = m_t$) | `0.04544` | `0.06688` | `0.81941` | `0.00%` (Reference) |
| Historical Segment-Hour Mean Baseline | `0.06239` | `0.09214` | `0.65723` | `+37.77%` |

- **Measured Single-Sample 2-Stage CPU Latency:** `5.527 ms` (CI Gate budget `<= 250.0 ms`).

---

## 3. Model Registry & CI/CD Promotion Workflow
- **Artifact Bundle Structure (`MODEL_REGISTRY_DIR/versions/<bundle_version>/`):**
  - `lstm_weights.pt`, `lstm_config.json`
  - `xgboost_eta.ubj`, `xgboost_config.json`
  - `scaler.json` (`train`-only sequence mean/std + `10`-decile reference quantiles for `PSI` drift)
  - `evaluation_report.json` & `manifest.json` (SHA-256 digests for every file + `status: staging | champion | rejected` + optional `mlflow_run_id`).
- **5 Automated Promotion Gates ([gates.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/ml-routing/routing/registry/gates.py)):**
  1. `zero_temporal_leakage`
  2. `lstm_beats_persistence_baseline` (`RMSE <= persistence_RMSE * (1 - GATE_MIN_RELATIVE_RMSE_IMPROVEMENT)` and `R² > persistence_R²`)
  3. `xgboost_beats_persistence_baseline`
  4. `finite_bounded_inference_smoke`
  5. `single_inference_latency_budget`
- Enforced on every pull request and push in [.github/workflows/ci.yml](file:///c:/Users/itsmj/OneDrive/Desktop/p1/.github/workflows/ci.yml).

---

## 4. Scheduled Jobs, Traffic Queues & Monitoring
- **Controlled Resource Execution ([queue.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/ml-routing/routing/jobs/queue.py)):**
  - `TrafficJobQueue` bounds concurrent background runs (`ML_MAX_CONCURRENT_JOBS=1`) and queue depth (`ML_MAX_QUEUE_DEPTH=16`, returning HTTP `429` backpressure when full) while pinning `ML_CPU_THREADS=2` so batch/retrain jobs do not starve online APIs.
- **Periodic Cadence ([scheduler.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/ml-routing/routing/jobs/scheduler.py)):**
  - `batch_predict`: every `300s` (`5 min`), refreshes segment forecasts in Redis (`mlrouting:seg_forecast:{segment_id}`) with `expires_at_utc = observed_at_utc + 900s` (`15-min` staleness TTL).
  - `scheduled_train`: every `86400s` (`24h`) or on-demand via `POST /v1/jobs/trigger` / CLI.
- **Drift & Ground-Truth Monitoring ([tracker.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/ml-routing/routing/monitoring/tracker.py)):**
  - `GET /v1/metrics` and `GET /metrics` expose `p50`/`p95`/`p99` latency, failures, queue depth, per-feature **Population Stability Index (`PSI`)** (`warning >= 0.10`, `critical >= 0.25`), and realized live `MAE`/`RMSE`/`R²` reconciled via `POST /v1/predictions/ground-truth`.

---

## 5. Smart Routing Objectives & Deterministic Fallback Rules
- **Objectives Supported by `POST /api/v1/routing/compute`:**
  - `fastest` / `shortest`: Phase 1 baseline OSRM routing.
  - `lowest_predicted_eta`: minimizes $C(R) = \sum_{e \in R} t_{\text{base}}(e) \cdot \hat{m}_{\text{eta}}(e)$.
  - `balanced_eta_risk`: minimizes $C(R) = T_{\text{pred}}(R) \cdot (1 + \alpha_{\text{risk}} \cdot \bar{r}_{\text{hazard}}(R))$.
- **Deterministic Fallback Triggers ([routing_service.py](file:///c:/Users/itsmj/OneDrive/Desktop/p1/services/api-gateway/app/services/routing_service.py)):**
  - `ml_service_unavailable`: `ml-routing` timeout, HTTP `5xx`, or open circuit breaker.
  - `no_promoted_model`: registry has no `champion` bundle.
  - `no_predictions_available`: batch forecast store is empty.
  - `stale_predictions`: any matched corridor forecast exceeds `PREDICTION_STALENESS_TTL_SECONDS` (`900s`).
  - `insufficient_segment_coverage`: corridor coverage `< SMART_ROUTING_MIN_SEGMENT_COVERAGE` (`0.50`).
  - In every fallback case, `api-gateway` deterministically returns the Phase 1 baseline fastest route with `fallback_used: true`, explicit `fallback_reason`, and `Cache-Control: no-store`.
