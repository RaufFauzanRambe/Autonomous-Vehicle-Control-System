# AVCS Cloud — Infrastructure Specifications

Declarative infrastructure specifications for **AVCS Cloud** (system `avcs-cloud`,
version 1.0.0, environment `production`). This subtree contains no executable
code: it is the machine-readable source of truth for the architecture, compute,
storage and networking layers of the cloud tier, consumed by design reviews and
by the Terraform/Helm delivery pipelines.

All hostnames, ports, buckets, topics and limits are kept consistent with
`../cloud_config.yaml` (the global runtime configuration) and
`../cloud_metadata.json` (system metadata). Where emphasis differs — e.g.
`cloud_config.yaml` documents the AWS-native S3 endpoint
(`https://s3.us-east-1.amazonaws.com`) for off-VPC tooling while in-cluster
clients use `s3.avcs.internal:9000` — the storage and networking specs state the
reconciliation explicitly.

## Specification files

| File | Description |
|---|---|
| `architecture/cloud_architecture.json` | Seven-tier layered architecture: tiers, components per tier, inter-tier data links, regions and availability targets (API SLO 99.9%). |
| `architecture/system_components.json` | Component catalog: the 7 AVCS services plus brokers, data stores and observability, with technology, port, dependencies and scaling hints. |
| `architecture/network_topology.json` | VPC layout (public / private / data subnets), gateways, load balancers, security groups, DNS zones and vehicle-fleet connectivity. |
| `architecture/service_dependencies.json` | Dependency edges (hard/soft), recommended startup order, per-service health checks and blast-radius notes per failing dependency. |
| `architecture/data_flow_architecture.json` | Numbered end-to-end data flow: sensors to MQTT/HTTPS to Kafka to processing, validation, storage and API serving, with dead-letter path, throughput targets (~10,000 msg/s) and latency budgets. |
| `compute/compute_config.yaml` | EKS cluster `avcs-prod-us-east-1` (Kubernetes 1.29): node pools, labels, taints, cluster-autoscaler and add-ons. |
| `compute/instance_config.yaml` | Per-service container settings: image, replicas, resources, liveness/readiness probes, environment-variable references. |
| `compute/resource_allocation.json` | CPU/memory/GPU requests and limits per service, persistent volumes for the stateful tier, and a rationale per row. |
| `compute/scaling_policy.yaml` | HPA policies per service (CPU ~65%, Kafka consumer lag > 1000, MQTT backlog), stabilization windows and peak-hour schedules. |
| `storage/storage_config.yaml` | S3-compatible object storage: region, endpoints, encryption (SSE-S3; KMS for `avcs-models`), versioning, replication to eu-west-1, credential env vars. |
| `storage/bucket_structure.json` | The 7 buckets: prefix layouts, example object keys, object formats, typical sizes and daily volumes. |
| `storage/retention_policy.json` | Per-bucket retention (raw 30d … archive 2555d), lifecycle-expiry deletion and compliance notes. |
| `storage/storage_lifecycle.yaml` | Lifecycle rules per bucket: STANDARD_IA/GLACIER transition days, expiration, 7-day multipart-upload abort, noncurrent-version cleanup. |
| `networking/network_config.yaml` | VPC, subnets, route tables, DNS, TLS policy (min 1.2, prefer 1.3), certificates and bandwidth/MTU notes. |
| `networking/endpoint_config.json` | External and internal endpoint registry: protocol, auth method, TLS and owner per row. |
| `networking/communication_protocols.json` | MQTT 5.0, HTTPS bulk upload, Kafka wire, internal gRPC and WebSocket specs: framing, max payload and compression. |
| `networking/service_ports.yaml` | Consolidated port table for every service port used by the system. |

## Mapping to a deployment

The specs describe one production deployment on AWS:

- **Region**: `us-east-1` (AZs `use1-az1/az2/az3`) with `eu-west-1` as the
  secondary region (cross-region replication of `avcs-processed`, DR standby).
- **Compute**: `compute/compute_config.yaml` defines EKS cluster
  `avcs-prod-us-east-1` (v1.29). Each node pool maps to a Terraform
  `aws_eks_node_group`; labels and taints feed the node-group configuration; the
  cluster-autoscaler runs as a Helm release with the settings given there.
- **Workloads**: `compute/instance_config.yaml` and
  `compute/resource_allocation.json` translate to Kubernetes Deployments with
  resource requests/limits; `compute/scaling_policy.yaml` maps to
  HorizontalPodAutoscalers plus KEDA scalers for Kafka consumer lag and MQTT
  backlog, and to CronJobs/cron-scaled minima for the peak-hour schedules.
- **Stateful tier**: Kafka, MQTT broker, PostgreSQL/TimescaleDB, Redis and the
  S3-compatible object store run on EC2 in the data subnets (see
  `architecture/network_topology.json`); their volumes are specified in
  `compute/resource_allocation.json`.
- **Network**: `architecture/network_topology.json` and
  `networking/network_config.yaml` map to `aws_vpc`, `aws_subnet`,
  `aws_route_table`, `aws_internet_gateway`, `aws_nat_gateway`, `aws_lb`,
  `aws_security_group`, and Route 53 zones (`avcs.internal` private,
  `avcs.example.com` public).
- **Storage**: `storage/storage_config.yaml`, `storage/bucket_structure.json`,
  `storage/storage_lifecycle.yaml` and `storage/retention_policy.json` map to
  bucket creation, replication and ILM/lifecycle rules (or
  `aws_s3_bucket_lifecycle_configuration` when the AWS-native endpoint is used).

Suggested Terraform layout: `tf/modules/vpc`, `tf/modules/eks`,
`tf/modules/stateful`, `tf/modules/storage`, `tf/modules/dns` — each module
reading these JSON/YAML specs as its single source of parameters.

## Validation

Run from the repository `cloud/` directory:

```bash
# JSON files (all must print "OK")
for f in $(find infrastructure -name '*.json'); do
  python3 -m json.tool "$f" > /dev/null && echo "OK  $f" || echo "FAIL $f"
done

# YAML files (PyYAML)
python3 - <<'PY'
import glob, yaml
for path in sorted(glob.glob("infrastructure/**/*.yaml", recursive=True)):
    yaml.safe_load(open(path))
    print("OK ", path)
PY

# File count: 18 (this README plus 17 spec files)
find infrastructure -type f | wc -l
```

Owner: AVCS Platform Team — Cloud Infrastructure & Data
(`avcs-cloud@example.com`, see `../cloud_metadata.json`).
