# AI Services — Autonomous Vehicle Control System

This module implements the vehicle's **AI perception stack**: model-backed
inference over camera and LiDAR data, model registry management, sensor
data preprocessing, and continuous monitoring of inference quality.

> **Safety posture.** Every inference service in this module follows the
> *degrade, never die* principle: a failing model yields an empty or
> partial result plus a recorded fault — it never raises into the
> perception pipeline. Fail-safe handling belongs to the downstream
> planning/control layers.

## Directory layout

```
ai_services/
├── inference/          # Runtime inference services (the perception pipeline)
│   ├── object_detection_service.py    # Camera: vehicles, VRUs, signs, lights
│   ├── lane_detection_service.py      # Camera: lane boundaries + geometry
│   ├── traffic_prediction_service.py  # Forecast speed/occupancy/congestion
│   ├── obstacle_detection_service.py  # LiDAR: point-cloud clustering + TTC
│   └── inference_manager.py           # Pipeline orchestrator & healthcheck
├── model_registry/     # Model artifacts metadata, versions, runtime config
│   ├── model_manifest.json    # Integrity manifest (paths, sha256, sizes)
│   ├── model_metadata.json    # Per-model training/eval metadata
│   ├── model_version.json     # Version pinning: production/staging/canary
│   └── model_config.yaml      # Runtime inference configuration
├── preprocessing/      # Sensor data conditioning before inference
│   ├── image_preprocessor.py  # Resize, normalize, undistort, HWC→CHW
│   ├── lidar_preprocessor.py  # ROI crop, ground removal, voxel downsample
│   └── feature_extractor.py   # Statistical / histogram / time-series features
└── monitoring/         # Inference observability
    ├── inference_metrics.py   # Latency & throughput metrics (thread-safe)
    ├── model_performance.py   # Precision/recall tracking, confidence drift
    └── prediction_logger.py   # Structured JSONL prediction logging
```

## Architecture

```
             ┌────────────────────────────────────────────────┐
 camera ───► │ image_preprocessor ─► object_detection ────────┤
 frame       │                    └► lane_detection ──────────┤
             │                                                │  PerceptionResult
 LiDAR ─────► │ lidar_preprocessor ─► obstacle_detection ─────┤─► (MQTT / planning)
 sweep       │                                                │
 speed ─────► │ feature_extractor ──► traffic_prediction ─────┤
 history     │                                                │
             │          inference_manager (orchestration)     │
             └────────────────────────────────────────────────┘
                               │
                               ▼
              inference_metrics / model_performance / prediction_logger
```

## Quick start

```python
from ai_services.inference.inference_manager import InferenceManager

manager = InferenceManager()
manager.warmup()                       # load models, report availability

result = manager.run_pipeline(
    camera_frame=frame,                # np.ndarray HxW[x3]
    point_cloud=cloud,                 # np.ndarray Nx3(+)
    speed_history_kmh=[52, 49, 47],
)
print(result.summary())
```

All services fall back to CPU-safe deterministic backends when
`onnxruntime` or model artifacts are unavailable, so the full pipeline
runs — and is testable — on any machine.

## Model registry

Models are pinned in `model_registry/`:

| Model | Task | Production version |
|---|---|---|
| `yolov8s_av` | Object detection | 1.4.2 |
| `lane_segnet_v3` | Lane segmentation | 3.1.0 |
| `traffic_lstm_v2` | Traffic forecasting | 2.2.1 |
| `lidar_obstaclenet_v1` | 3D obstacle detection | 1.0.3 |

Deployment **must** verify each artifact's sha256 against
`model_manifest.json` before activating a model. Runtime thresholds and
device placement live in `model_config.yaml`.

## Dependencies

Required: `numpy`. Optional (auto-detected): `onnxruntime` (model
execution), `opencv-python` (lens undistortion).
