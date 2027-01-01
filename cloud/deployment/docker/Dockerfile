# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# AV edge node image — multi-stage build.
#   stage 1 (builder): install wheels into /opt/wheels
#   stage 2 (runtime): minimal image, non-root user, no build toolchain
# ---------------------------------------------------------------------------

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Pinned runtime dependencies (keep in sync with ci_cd/test_pipeline.yaml).
# onnxruntime is optional at runtime but bundled here for model execution.
RUN pip wheel --wheel-dir /opt/wheels \
        numpy==2.1.3 \
        paho-mqtt==2.1.0 \
        psutil==6.1.0 \
        onnxruntime==1.20.1 \
        pyyaml==6.0.2 \
        prometheus-client==0.21.1

# ---------------------------------------------------------------------------

FROM python:3.11-slim AS runtime

LABEL org.opencontainers.image.title="av-edge-node" \
      org.opencontainers.image.description="Autonomous vehicle edge node (AI services, communication, monitoring, security)" \
      org.opencontainers.image.source="https://github.com/av-fleet/av-control-system"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app

# Non-root user; matches the uid/gid used by kubernetes/securityContext.
RUN groupadd --gid 10001 avsvc \
    && useradd --uid 10001 --gid avsvc --create-home --shell /usr/sbin/nologin avsvc

COPY --from=builder /opt/wheels /tmp/wheels
RUN pip install --no-cache-dir --no-index --find-links=/tmp/wheels /tmp/wheels/* \
    && rm -rf /tmp/wheels

WORKDIR /app
COPY --chown=avsvc:avsvc . /app

RUN mkdir -p /var/log/av /var/lib/av \
    && chown -R avsvc:avsvc /var/log/av /var/lib/av

USER avsvc

# Warm models, start the service monitor, then idle.
# Production deployments override this command per workload.
CMD ["python", "-c", "import time; from monitoring.service_monitor import ServiceMonitor; from ai_services.inference.inference_manager import InferenceManager; mgr = InferenceManager(); print('warmup:', mgr.warmup(), flush=True); mon = ServiceMonitor(); mon.register('inference', lambda: mgr.healthcheck()['object_detection']['available'], criticality='critical'); mon.start_background(); print('AV edge node ready', flush=True); time.sleep(2**31)"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "from monitoring.system_health import SystemHealthMonitor; s = SystemHealthMonitor().collect(); import sys; sys.exit(0 if s.get('memory_percent', 0) < 95 else 1)"
