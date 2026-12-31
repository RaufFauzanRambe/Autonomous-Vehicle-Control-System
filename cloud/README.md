# AVCS Cloud — Autonomous Vehicle Control System (Cloud Tier)

The cloud tier of the **Autonomous Vehicle Control System (AVCS)**. A fleet of
autonomous vehicles streams sensor data (camera, LiDAR, radar, GPS) and vehicle
telemetry to the cloud; this repository contains everything the cloud tier needs
to ingest, validate, clean, fuse and store those streams, and to expose REST
APIs for fleet monitoring, telemetry access and trajectory prediction.

## Repository layout

```text
cloud/
├── README.md                     # This file
├── cloud_config.yaml             # Global runtime configuration
├── cloud_metadata.json           # Machine-readable system metadata
├── .env.example                  # Environment variable template
├── .gitignore
│
├── infrastructure/               # Declarative infrastructure specifications
│   ├── architecture/             # System, network, dependency & data-flow architecture
│   ├── compute/                  # Cluster, instance, resources, scaling
│   ├── storage/                  # Buckets, retention, lifecycle
│   └── networking/               # Network, endpoints, protocols, ports
│
├── data_pipeline/                # Sensor data pipeline (Python)
│   ├── ingestion/                # Camera / LiDAR / radar / GPS ingestion services
│   ├── processing/               # Cleaning, preprocessing, alignment, transforms, fusion
│   ├── validation/               # Schema, quality, timestamp, integrity checks
│   └── schemas/                  # JSON Schemas per sensor stream
│
└── api/                          # REST API service (FastAPI)
    ├── routes/                   # vehicle, sensor, telemetry, prediction, health
    ├── models/                   # Domain models and in-memory stores
    ├── schemas/                  # Request/response DTOs
    └── middleware/               # Authentication, request logging, error handling
```

## Data flow

1. Vehicles publish sensor frames to MQTT topics `avcs/vehicle/<vehicle_id>/sensor/<sensor_type>`
   (QoS 1, TLS) or upload batches over HTTPS.
2. **Ingestion** services (`data_pipeline/ingestion/`) validate the message envelope,
   decode payloads and publish to Kafka topics `avcs.raw.*`.
3. **Processing** (`data_pipeline/processing/`) cleans records, aligns timestamps,
   transforms coordinates and fuses the sensor streams into a `vehicle_state`
   estimate (topic `avcs.processed.vehicle_state`).
4. **Validation** (`data_pipeline/validation/`) gates records by schema, data quality,
   timestamps and sensor integrity; failures go to the `avcs.deadletter` topic.
5. Validated data is written to the storage buckets (`avcs-raw`, `avcs-fusion`,
   `avcs-telemetry`, ...) following the lifecycle policies in `infrastructure/storage/`.
6. The **API service** (`api/`) exposes fleet, sensor, telemetry and prediction
   endpoints on port 8000 (OpenAPI docs at `/docs`).

## Components

| Component | Path | Contents |
|---|---|---|
| Infrastructure specs | `infrastructure/` | Architecture, compute, storage and networking specifications (JSON/YAML) |
| Data pipeline | `data_pipeline/` | Ingestion, processing, fusion, validation modules and stream schemas (Python) |
| REST API | `api/` | FastAPI service: vehicles, sensors, telemetry, predictions, health |

## Quick start

Requires Python 3.10+.

```bash
cd cloud
cp .env.example .env                  # fill in credentials for real deployments
pip install fastapi uvicorn pydantic PyYAML paho-mqtt confluent-kafka

# Run the REST API (docs at http://localhost:8000/docs)
python -m uvicorn api.app:app --host 0.0.0.0 --port 8000

# Run the ingestion services (pipeline workers)
python -m data_pipeline.ingestion.ingestion_manager
```

> The modules use Python namespace packages — run all commands from the `cloud/`
> directory; no `__init__.py` files are needed.

## Configuration

- `cloud_config.yaml` — global runtime configuration (services, brokers, storage,
  pipeline thresholds). Secrets are referenced via `_env` keys and resolved from
  the environment.
- `.env` (copy of `.env.example`) — credentials and environment overrides.
- `infrastructure/` — deployment-level specifications (compute, storage, networking).

## Conventions

- Vehicle IDs: `veh-####` (e.g. `veh-a1b2`). Sensor IDs: `cam-01`, `lidar-01`,
  `radar-01`, `gps-01`.
- Timestamps: ISO-8601 UTC in configs and schemas; epoch milliseconds on the wire.
- Wire message envelope: `message_id`, `vehicle_id`, `sensor_id`, `sensor_type`,
  `timestamp_ms`, `sequence_number`, `schema_version`, `payload`, `checksum`
  (SHA-256 of the payload).
- Ports: API 8000, ingestion 8010, processing 8020, validation 8030, prediction
  8040, storage-adapter 8050, auth 8060; MQTT 1883/8883; Kafka 9092; PostgreSQL
  5432; Redis 6379; object storage 9000.

## Verification

```bash
find cloud -type f | wc -l                          # 65 files
python3 -m py_compile $(find cloud -name '*.py')   # all Python modules compile
python3 -m json.tool cloud/cloud_metadata.json > /dev/null
```

## Ownership

Owner: AVCS Platform Team — `avcs-cloud@example.com` (see `cloud_metadata.json`).
