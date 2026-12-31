# AVCS Cloud API (`api/`)

FastAPI REST service for the cloud tier of the Autonomous Vehicle Control
System: fleet registry, sensor metadata and raw samples, telemetry ingestion
and query, and constant-velocity trajectory predictions. It is the
`api_gateway` service of `../cloud_config.yaml` (port 8000).

The API is stateless and demo-friendly: all stores are **in-memory, seeded
with a demo fleet, and reset on every restart** (no database is required to
run it). Settings come from `../cloud_config.yaml` plus `AVCS_*` environment
overrides (see `../.env.example`).

## Layout

| Path | Role |
| --- | --- |
| `app.py` | application factory, middleware/handler/router wiring, lifespan |
| `config.py` | `Settings` + `load_settings()` (YAML + env overrides, cached) |
| `dependencies.py` | providers/singletons, pagination & time-range deps |
| `routes/` | one router per domain (`vehicles`, `sensors`, `telemetry`, `predictions`, `health`) |
| `models/` | domain models + thread-safe in-memory stores (fleet, sensors, telemetry, prediction engine) |
| `schemas/` | Pydantic DTOs (requests, shared envelope/pagination, vehicle & telemetry) |
| `middleware/` | authentication (X-API-Key / Bearer JWT), request logging, error handlers |

## Endpoints

All business endpoints require authentication. `/health/*`, `/docs*`,
`/openapi.json` and `/redoc` are public.

| Method | Path | Description | Auth |
| --- | --- | --- | --- |
| GET | `/api/v1/vehicles` | List/filter vehicles (status, type, pagination, sort) | key/JWT |
| POST | `/api/v1/vehicles` | Register a vehicle | key/JWT |
| GET | `/api/v1/vehicles/{vehicle_id}` | Fetch one vehicle | key/JWT |
| PATCH | `/api/v1/vehicles/{vehicle_id}` | Update name and/or status | key/JWT |
| DELETE | `/api/v1/vehicles/{vehicle_id}` | Deregister a vehicle | key/JWT |
| GET | `/api/v1/vehicles/{vehicle_id}/location` | Latest known location | key/JWT |
| GET | `/api/v1/vehicles/{vehicle_id}/sensors` | Sensors mounted on the vehicle | key/JWT |
| GET | `/api/v1/sensors` | List sensors (vehicle_id, type, status filters) | key/JWT |
| POST | `/api/v1/sensors` | Attach a sensor to a vehicle | key/JWT |
| GET | `/api/v1/sensors/{sensor_id}` | Fetch one sensor | key/JWT |
| PATCH | `/api/v1/sensors/{sensor_id}/status` | Set online/offline/fault | key/JWT |
| GET | `/api/v1/sensors/{sensor_id}/data/latest` | Most recent raw sample | key/JWT |
| GET | `/api/v1/sensors/{sensor_id}/data` | Windowed/paginated samples (`from_ms`, `to_ms`) | key/JWT |
| POST | `/api/v1/telemetry/batch` | Ingest 1–1000 records for one vehicle (202) | key/JWT |
| GET | `/api/v1/telemetry` | Query by `vehicle_id` + time range, paginated | key/JWT |
| GET | `/api/v1/telemetry/{vehicle_id}/latest` | Most recent record | key/JWT |
| GET | `/api/v1/telemetry/{vehicle_id}/stats` | Count, span, mean rate, mean/max speed | key/JWT |
| POST | `/api/v1/predictions/{vehicle_id}/trajectory` | Predict path (horizon_s 1–60, step_s 0.5–5) | key/JWT |
| GET | `/api/v1/predictions/{vehicle_id}/latest` | Latest stored prediction | key/JWT |
| GET | `/api/v1/predictions/{vehicle_id}/history` | Recent predictions, newest first | key/JWT |
| GET | `/health/live` | Liveness (always 200 while serving) | public |
| GET | `/health/ready` | Readiness (stores + config initialized) | public |
| GET | `/health/status` | Version, uptime, components, counts, buckets | public |

Responses use a uniform envelope (`schemas/response_schema.py`):

```json
{"status": "ok", "data": {"...": "..."}, "meta": {"total": 3}}
{"status": "error", "error": {"code": "not_found", "message": "...", "request_id": "e2f1..."}}
```

Every request is assigned (or honors an inbound) `X-Request-Id`, echoed on
the response and included in error envelopes and access logs.

## Running

From the `cloud/` directory (uvicorn is the only server needed):

```bash
python -m uvicorn api.app:app --host 0.0.0.0 --port 8000
# or: python api/app.py
```

Interactive docs: <http://127.0.0.1:8000/docs>. Configuration precedence:
built-in demo defaults < `cloud_config.yaml` < `AVCS_*` env vars
(`AVCS_API_KEY`, `AVCS_API_PORT`, `AVCS_JWT_SECRET`, ...).

## Authentication

The middleware (`middleware/authentication.py`) accepts either an
`X-API-Key` header (constant-time comparison against the effective key) or
an `Authorization: Bearer <jwt>` token verified with PyJWT (issuer/audience
from `cloud_config.yaml`; demo tier verifies **HS256** with
`AVCS_JWT_SECRET` — production targets RS256 with a public key).

**API key** (demo default shown; override with `AVCS_API_KEY`):

```bash
curl -H "X-API-Key: avcs-demo-api-key" http://127.0.0.1:8000/api/v1/vehicles
```

**Bearer JWT** (mint a demo token with the issuer/audience and secret):

```bash
TOKEN=$(python3 -c "import time, jwt; print(jwt.encode(
  {'sub': 'veh-a1b2', 'role': 'vehicle', 'iss': 'https://auth.avcs.example.com',
   'aud': 'avcs-cloud', 'exp': int(time.time()) + 3600},
  'avcs-demo-jwt-secret-0123456789abcdef', algorithm='HS256'))")
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/telemetry/veh-a1b2/latest
```

Failures return the error envelope with code `unauthorized` (HTTP 401).

## Conventions

- Vehicle ids: `veh-` + 4 hex (`veh-a1b2`); sensor ids: `<family>-NN`
  (`cam-01`, `lidar-01`, `radar-01`, `gps-01`); sensor types: `camera`,
  `lidar`, `radar`, `gps`, `vehicle_state`.
- Timestamps on the wire are epoch **milliseconds** (ints); human-readable
  datetimes are rendered as ISO-8601 UTC (`*_iso` fields).
- Batches are single-vehicle; ingestion rejects duplicates by `message_id`
  and reports per-record reasons.
- Object-storage bucket names (`avcs-raw`, `avcs-processed`, `avcs-fusion`,
  `avcs-telemetry`, `avcs-predictions`, `avcs-models`, `avcs-archive`) are
  surfaced in `GET /health/status` metadata only; this service does not
  touch S3 itself.

## Demo data notes

- Stores are in-memory and **seeded at startup** (`initialize_stores()` in
  the app lifespan): vehicles `veh-a1b2`, `veh-c3d4`, `veh-e5f6`, each with
  camera/lidar/radar/gps sensors (`cam-01`…`gps-03`), raw samples, and five
  telemetry records per vehicle. Everything is lost on restart.
- Telemetry keeps at most 5000 records per vehicle; predictions keep the
  last 25 per vehicle; samples keep 200 per sensor.
- The prediction engine (`models/prediction_model.py`) is a flat-earth
  constant-velocity extrapolation with linearly decaying confidence — a
  stand-in for the real `prediction_service` on port 8040.
