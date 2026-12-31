# AVCS Cloud — Data Pipeline

Sensor data pipeline of the AVCS cloud tier: it consumes the vehicle sensor
streams from MQTT, verifies and decodes them, publishes them to Kafka
(``avcs.raw.*``), then cleans, preprocesses, aligns, transforms and fuses the
records into a `vehicle_state` estimate — with a validation tier gating
records (schema, data quality, timestamps, sensor integrity) and routing
failures to the `avcs.deadletter` topic.

All settings (broker addresses, topics, thresholds, buckets) come from
[`cloud_config.yaml`](../cloud_config.yaml) at the repository (`cloud/`) root;
the defaults baked into the modules mirror that file exactly.

## Module map

| Module | Contents |
|---|---|
| `ingestion/ingestion_logger.py` | Shared runtime facilities: JSON logging (`get_logger`, `get_context_logger` + `ContextLogger`), `MetricsRegistry` (counters/gauges/snapshot), wire-envelope helpers (canonical JSON, SHA-256 checksum, `verify_envelope`, `build_envelope`) and the injectable transport layer (`Transport` protocol, `InMemoryTransport`, lazy `build_kafka_transport`). |
| `ingestion/camera_ingestion.py` | `CameraIngestionService`: subscribe camera MQTT topic, verify envelope + sequence, decode frames, chunk payloads > 1 MiB, publish to `avcs.raw.camera`; in-repo demo. |
| `ingestion/lidar_ingestion.py` | `LidarIngestionService`: point-cloud scans, chunking of large scans, publishes `avcs.raw.lidar`. |
| `ingestion/radar_ingestion.py` | `RadarIngestionService`: radar sweeps with tracks (new/confirmed/lost), publishes `avcs.raw.radar`. |
| `ingestion/gps_ingestion.py` | `GpsIngestionService`: GPS fixes with lat/lon range validation, publishes `avcs.raw.gps`. |
| `ingestion/ingestion_manager.py` | `IngestionManager` + `IngestionManagerConfig`: composes the four services, shared transport + metrics, `start()`/`stop()`, per-service health, periodic stats logging; runnable without brokers. |
| `processing/data_cleaning.py` | `DataCleaner` + `CleaningReport`: dedup by `message_id` within 50 ms, drop records with missing envelope fields. |
| `processing/data_preprocessing.py` | `DataPreprocessor`: unit conversion (km/h → m/s, deg → rad) and payload flattening into canonical per-sensor records. |
| `processing/timestamp_alignment.py` | `TimestampAligner`: aligns multi-sensor records to a reference clock (GPS), nearest-neighbor within 20 ms, linear interpolation within a 200 ms gap; `AlignmentReport`. |
| `processing/coordinate_transform.py` | `CoordinateTransformer` + `SensorCalibration`: sensor→vehicle (extrinsics), vehicle→world (ENU + quaternion), WGS84→ECEF→ENU with correct ellipsoid constants; vector/quaternion helpers. |
| `processing/sensor_fusion_pipeline.py` | `SensorFusionPipeline`: simplified Kalman filter over `[x, y, vx, vy, yaw, yaw_rate]` — `predict` (constant-velocity + constant-turn), `update_gps` / `update_radar_velocity`, guarded matrix inversion; emits `VehicleStateEstimate`. |
| `processing/outlier_detection.py` | `OutlierDetector`: sliding-window MAD z-scores per channel + physical plausibility (speed ≤ 60 m/s, accel ≤ 15 m/s², lat/lon bounds). |
| `validation/schema_validation.py` | `SchemaValidator`: validates envelope + payload with `jsonschema` (draft 2020-12) against `schemas/*.json`; `ValidationIssue` list; structural fallback if jsonschema is unavailable. |
| `validation/data_quality_check.py` | `DataQualityChecker`: completeness / freshness / range-coverage score with PASS (≥ 0.85) / WARN (≥ 0.70) / FAIL verdicts. |
| `validation/timestamp_validation.py` | `TimestampValidator`: epoch sanity (2020–2035), per-sensor monotonicity (small reorder tolerated), receive-time skew ≤ 100 ms. |
| `validation/sensor_integrity_check.py` | `SensorIntegrityChecker`: heartbeat presence, sequence gap detection, checksum recompute, staleness alarms; `SensorIntegrity` / `IntegrityReport`. |
| `schemas/*.json` | Draft 2020-12 JSON Schemas for the payload object of each stream: camera, lidar, radar, gps, vehicle_state. |

## Wire message envelope

Every sensor message (MQTT → ingestion → Kafka) uses the same envelope:

```json
{
  "message_id": "0b9b7f2e-1d3a-4c57-9a21-8e6f0a1b2c3d",   // uuid4
  "vehicle_id": "veh-a1b2",
  "sensor_id": "cam-01",                                    // cam-01 | lidar-01 | radar-01 | gps-01
  "sensor_type": "camera",                                  // camera | lidar | radar | gps | vehicle_state
  "timestamp_ms": 1767196800000,                            // int epoch milliseconds
  "sequence_number": 42,
  "schema_version": "1.0",
  "payload": { "...": "per-sensor payload, see schemas/" },
  "checksum": "sha256 hex of the canonical payload JSON"
}
```

The checksum is the SHA-256 hex digest of the payload serialized as canonical
JSON (`json.dumps(payload, sort_keys=True, separators=(",", ":"))`) — the same
rule in `ingestion_logger.compute_checksum`, the ingestion services and
`sensor_integrity_check` (which recomputes it).

## Topic map

| Transport | Topic | Direction |
|---|---|---|
| MQTT | `avcs/vehicle/{vehicle_id}/sensor/{sensor_type}` | vehicles → ingestion (QoS 1) |
| Kafka | `avcs.raw.camera` / `avcs.raw.lidar` / `avcs.raw.radar` / `avcs.raw.gps` | ingestion → processing |
| Kafka | `avcs.processed.fusion` | processing output (fused frames) |
| Kafka | `avcs.processed.vehicle_state` | processing output (fused state) |
| Kafka | `avcs.telemetry`, `avcs.alerts` | telemetry / alert streams |
| Kafka | `avcs.deadletter` | validation failures |

Raw records are archived to object storage as
`raw/{vehicle_id}/{sensor_type}/{yyyy-mm-dd}/{message_id}.json` in the
`avcs-raw` bucket (plus `avcs-fusion`, `avcs-telemetry`, ... — see
`cloud_config.yaml` → `storage.buckets`).

## Running the ingestion manager

From the `cloud/` directory (namespace packages — no `__init__.py` needed):

```bash
cd cloud
python -m data_pipeline.ingestion.ingestion_manager
```

The default configuration is fully offline: an in-memory transport stub
instead of Kafka (no `confluent-kafka` needed) and no MQTT subscription (no
`paho-mqtt` needed). The `__main__` demo drives one synthetic message per
sensor through the pipeline and prints per-topic publication counts, the
metrics snapshot and the health report. To attach real brokers, pass a
`IngestionManagerConfig` with `mqtt_host` set and `use_kafka=True` (bootstrap
`kafka.avcs.internal:9092` per `cloud_config.yaml`).

Single-service demo (camera, in-memory transport):

```bash
python -m data_pipeline.ingestion.camera_ingestion
```

## Validation examples

```python
from data_pipeline.validation.schema_validation import SchemaValidator
from data_pipeline.validation.timestamp_validation import TimestampValidator

validator = SchemaValidator()                      # loads schemas/ lazily, draft 2020-12
issues = validator.validate(message)               # envelope + payload in one call
if issues:
    ...  # route to avcs.deadletter

issues = TimestampValidator().validate(message, received_at_ms=now_ms)
# codes: epoch_out_of_range | non_monotonic | excessive_skew | invalid_timestamp
```

The processing chain, end to end:

```python
from data_pipeline.processing.data_cleaning import DataCleaner
from data_pipeline.processing.data_preprocessing import DataPreprocessor
from data_pipeline.processing.timestamp_alignment import TimestampAligner
from data_pipeline.processing.sensor_fusion_pipeline import SensorFusionPipeline

kept, report = DataCleaner().clean(raw_records)      # dedup + envelope sanity
standard = DataPreprocessor().preprocess_batch(kept)  # canonical per-sensor records
frames, aligned = TimestampAligner().align(standard)  # GPS-referenced frames
estimate = SensorFusionPipeline(enu_origin=(37.7749, -122.4194, 0.0))
estimate.fuse(frames[0], dt_s=0.02, timestamp_ms=frames[0]["timestamp_ms"])
state = estimate.to_payload()                        # matches vehicle_state_schema.json
```

## Dev verification

Run from `cloud/` (all commands must pass; none requires paho-mqtt or
confluent-kafka):

```bash
python3 -m py_compile $(find data_pipeline -name '*.py')   # 16 modules compile
python3 -c "import data_pipeline.ingestion.ingestion_manager as m; \
import data_pipeline.processing.sensor_fusion_pipeline; \
import data_pipeline.validation.schema_validation"          # imports cleanly
for f in data_pipeline/schemas/*.json; do python3 -m json.tool "$f" > /dev/null; done

# Schemas are draft 2020-12 and self-validating:
python3 -c "import json, pathlib; from jsonschema.validators import validator_for; \
[validator_for(json.loads(p.read_text())).check_schema(json.loads(p.read_text())) \
 for p in pathlib.Path('data_pipeline/schemas').glob('*.json')]"

python3 -m data_pipeline.ingestion.ingestion_manager          # runs offline, no brokers
find data_pipeline -type f -not -path '*__pycache__*' | wc -l  # 22 files
```

Dependencies: Python 3.12, `jsonschema`, `PyYAML`, `numpy` (optional) —
`paho-mqtt` and `confluent-kafka` are imported lazily and never required at
import time.
