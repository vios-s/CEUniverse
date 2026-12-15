# Kubernetes Cluster Job Templates

Parameterized templates for running CEUniverse builds and multi-GPU benchmark workers on Kubernetes clusters (e.g. Kueue + RWX CephFS PVC + NFS workspace). Substitute placeholders with `envsubst`:

```bash
export CEU_NAMESPACE="my-k8s-namespace"
export CEU_QUEUE_NAME="my-user-queue"
export CEU_PVC_NAME="ceu-shared"
export CEU_NFS_SERVER="nfs.example.internal"
export CEU_REPO_DIR="/workspace/CEUniverse"
export CEU_DATA_DIR="/workspace/datasets/ceu"
export CEU_SD14_PATH="/workspace/models/sd14"
export CEU_FLUX_PATH="/workspace/models/flux1-dev"
export CEU_UID="$(id -u)"
export CEU_GID="$(id -g)"
export CEU_JOB_NAME="ceu-repro-1"
export CEU_ARGS="--compute-base --methods uce,rece,speed"

envsubst < jobs/k8s-gpu-repro-tier-a.yaml | kubectl create -n "$CEU_NAMESPACE" -f -
```

## Templates
- `k8s-shared-pvc.yaml` — 100Gi RWX CephFS PVC (`ceu-shared`) for fast Python venv and HF/Torch caches (`/pvc`)
- `k8s-env-build.yaml` & `build_shared_env.sh` — Builds `/pvc/envs/ceu-cu126` from `requirements/cu126.lock`
- `k8s-gpu-val.yaml` — Quick 2-concept validation worker (`scripts/eval/gpu_validate_method.py`)
- `k8s-gpu-repro-tier-a.yaml` — Full SD1.4 Tier A paper-reproduction worker (`scripts/eval/gpu_repro_tier_a.py`)
- `k8s-gpu-repro-flux.yaml` — 80GB GPU worker for `FLUX.1-dev` generalisation (`scripts/eval/gpu_repro_flux.py`)
