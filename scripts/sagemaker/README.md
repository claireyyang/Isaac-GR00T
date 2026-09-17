# GR00T finetuning on SageMaker

Run the existing `examples/finetune.sh` flow as a SageMaker training job. The launcher structure is
adapted from [`TRI-ML/batch_test`](https://github.com/TRI-ML/batch_test).

**Target account/region.** Compute runs in **shared-compute (141701954645)**, `us-west-2`, via the
AWS Batch `SAGEMAKER_TRAINING` queue **`tri-cam-robotics`**, using role
`arn:aws:iam::141701954645:role/CAM-Robotics-Sagemaker-role-us-west-2`. Per the CAM robotics
guidance, **all datasets, artifacts and checkpoints must live in S3 buckets owned by
manip-cluster (682769330988)**.

**Submission mode (`--submit-mode`):**
- **`queue`** (default) — submit to the AWS Batch `SAGEMAKER_TRAINING` Fair-Share queue (the
  batch_test model). `--queue-name` defaults to `tri-cam-robotics`. Priority defaults to 10 on a
  1–9999 scale; the share identifier is fixed at `default` and should not be changed.
- **`fit`** — submit directly to SageMaker via `estimator.fit()`, no Batch queue. Needed only in
  accounts without such a queue, e.g. the former target **124224456861**, whose Batch queues are all
  plain `ECS`/`ECS_FARGATE`.

Single-node, multi-GPU only. `examples/finetune.sh` owns the `torchrun --nproc_per_node` fan-out, so
the estimator does **not** enable `distribution={"torch_distributed": ...}`.

## Files

| File | Runs where | Role |
| ---- | ---------- | ---- |
| `launch_sagemaker.py` | your laptop | Builds the PyTorch estimator + submits it (`fit` or `queue`) |
| `sagemaker_entry.py` | in the container | Maps SageMaker env/paths → `examples/finetune.sh` |
| `train_gr00t_sagemaker.sh` | your laptop | Convenience wrapper with the G1-Dex3 smoke-test args pre-filled |
| `../../docker/Dockerfile.sagemaker` | build time | `FROM gr00t:latest` + `sagemaker-training` + baked repo at `/opt/gr00t` |

## Customization knobs (what YOU fill in for your account)

| Knob | Where | Change from the checked-in default |
| ---- | ----- | ---------------------------------- |
| **IAM execution role ARN** | `launch_sagemaker.py` → `roles["us-west-2"]` | pre-set to `arn:aws:iam::141701954645:role/CAM-Robotics-Sagemaker-role-us-west-2` (shared-compute) |
| **ECR image URI** | `launch_sagemaker.py` → `IMAGE` (env `GR00T_SAGEMAKER_IMAGE`) | pre-set to `141701954645.dkr.ecr.us-west-2.amazonaws.com/claireyang-gr00t:latest` (or pass `--build-image`). Deliberately **same account as the execution role** so the pull needs no ECR repo policy — see the cross-account ECR gotcha below |
| **AWS profile** | `--profile` / `AWS_PROFILE_NAME` in the wrapper | pre-set to `shared-compute` |
| **Batch queue** | `--queue-name` / `QUEUE_NAME` | pre-set to `tri-cam-robotics` |
| **S3 dataset path** | `--s3-dataset` (mounted at `/opt/ml/input/data/training`) | `s3://claire-yang-us-west-2/gr00t_lerobot_datasets/lerobot_style/` — must point at the LeRobot **root** (the dir holding `meta/ data/ videos/`). Override the whole prefix with `S3_BASE` in the wrapper |
| **Dataset soup** | `--dataset-subdir` / `DATASET_SUBDIR` | empty (the channel root IS the dataset). A `:`-separated list of LeRobot roots under `--s3-dataset` trains on a soup — see [Dataset soups](#dataset-soups-many-lerobot-roots-in-one-job) |
| **Soup weighting** | `--ds-weights-alpha` / `DS_WEIGHTS_ALPHA` | unset. `weight = len(dataset)**alpha`, and per-dataset `mix_ratio` values are then ignored. Only meaningful for a multi-root soup, and near a no-op when every dataset in it is the same size |
| **Storage budget** | `--dataset-size-gb` / `DATASET_SIZE_GB`, `--volume-size` | `0` (dataset half unchecked). See [Storage budget](#storage-budget-inputmodefile-stages-the-whole-prefix) — `input_mode="File"` stages the **entire** `--s3-dataset` prefix onto the instance |
| **S3 output / remote-sync** | `--s3-remote-sync` (or `S3_REMOTE_SYNC` env) | `s3://claire-yang-us-west-2/gr00t_finetuning/`; drives `output_path` + `checkpoint_s3_uri` |
| **S3 bucket choice** | implicit — see the two gotchas below | must be **in `us-west-2`** *and* **readable by the execution role** (not by you). Both fail with the same "No S3 objects found" message |
| **HF token** | `HF_TOKEN` env var (injected into the container) | **required** — pre-accept the gated `nvidia/Cosmos-Reason2-2B` license on HuggingFace first |
| **Instance type** | `--instance-type` / `INSTANCE_MAPPER` | `p5` (H100 × 8) is the default; full finetune needs >22 GB/GPU |
| **Submit mode** | `--submit-mode` | `queue` (default; Batch FSS). Use `fit` only in an account with no `SAGEMAKER_TRAINING` queue |
| **`tri.project` / owner tag** | estimator `tags` | `MM:PJ-0077` / `{user}@tri.global` → your project code + email |
| **Hyperparameters** | `--max-steps`, `--save-steps`, `--global-batch-size`, `--episode-sampling-rate`, `--use-wandb`, `--dataloader-num-workers`, `--embodiment-tag`, `--modality-config-path`, `--letter-box-transform` | the finetune settings. `--embodiment-tag` and `--modality-config-path` are `EMBODIMENT_TAG` / `MODALITY_CONFIG_PATH` on the wrapper; pass `MODALITY_CONFIG_PATH=""` for a tag with a built-in modality config (e.g. `ROBOCASA_PANDA_OMRON`) and the flag is omitted entirely |
| **Style conditioning** | `--style-dim`, `--style-inject-mode`, `--style-dropout-prob`, `--style-aux-loss-weight` (or `STYLE_*` env vars on the wrapper) | `--style-dim 0` (off) trains a stock N1.7. `--style-dim 3` needs `--modality-config-path examples/G1Dex3/g1_dex3_style_modality_config.py`, which declares the `style` modality; the wrapper switches it automatically when `STYLE_DIM != 0` |

## One-time setup

```bash
# 0a. Client-side launcher deps (boto3 + SageMaker SDK) into the env you launch from
#     -- NOT part of GR00T's training deps:
uv pip install boto3
uv pip install 'sagemaker<3'

# 0b. Accept the gated model license once (as your HF user):
#     https://huggingface.co/nvidia/Cosmos-Reason2-2B  -> "Agree and access"
export HF_TOKEN=$(cat ~/.cache/huggingface/token)

aws sso login --profile shared-compute
aws sts get-caller-identity --profile shared-compute --query Account --output text   # must print 141701954645

# 1. Build the base GR00T image, then the SageMaker image (from the repo root):
bash docker/build.sh
docker build -f docker/Dockerfile.sagemaker -t gr00t-finetune-sagemaker .
#    (Option B) skip the local base build by pointing at a registry base:
#    docker build -f docker/Dockerfile.sagemaker \
#      --build-arg BASE_IMAGE=<acct>.dkr.ecr.<region>.amazonaws.com/<repo>:<tag> \
#      -t gr00t-finetune-sagemaker .

# 2. Tag + push to your ECR repo (or let launch_sagemaker.py --build-image do it):
AWS_REGION=us-west-2
IMAGE=141701954645.dkr.ecr.us-west-2.amazonaws.com/claireyang-gr00t:latest
aws ecr describe-repositories --repository-names claireyang-gr00t --region $AWS_REGION \
  || aws ecr create-repository --repository-name claireyang-gr00t --region $AWS_REGION
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS \
  --password-stdin 141701954645.dkr.ecr.us-west-2.amazonaws.com
docker tag gr00t-finetune-sagemaker $IMAGE
docker push $IMAGE
# -> already set as launch_sagemaker.py's IMAGE constant.
```

## Submit (cloud)

```bash
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
export S3_DATASET=s3://claire-yang-us-west-2/gr00t_lerobot_datasets/lerobot_style/
export S3_REMOTE_SYNC=s3://claire-yang-us-west-2/gr00t_finetuning/
export WANDB_API_KEY=WANDB_API_KEY
bash scripts/sagemaker/train_gr00t_sagemaker.sh
```

## Dataset soups (many LeRobot roots in one job)

`finetune.sh --dataset-path` takes an `os.pathsep`-separated list, which `launch_finetune.py`
splits back apart, so one job can train on hundreds of LeRobot roots. There is still exactly
**one** SageMaker input channel: `--s3-dataset` is the common prefix that gets mounted, and
`--dataset-subdir` names the roots *within* it. The entry point joins each entry against the
mount and re-joins them with `:`, then `stat`s every one and fails fast with the full list of
missing paths — a single wrong prefix in a 300-entry soup otherwise surfaces as an opaque
LeRobot metadata error after the instance is already running.

⚠️ **Past ~2500 characters of paths, the inline list is not an option.** `CreateTrainingJob`
caps each hyperparameter *value* at 2500 chars, and in queue mode the rejection is
asynchronous — a FAILED Batch service job, never a training job. Use the manifest form
`--dataset-subdir '@soup.txt'`: one root per line (`#` comments allowed), uploaded under
`--s3-dataset` so it arrives with the data. The launcher pre-flights the length and tells you
this. Inline is fine up to roughly 100 roots.

Worked example — RoboCasa `pretrain_human300` (300 tasks × 100 human demos = ~30k demos,
~14 KB of paths, so manifest form). The paths come from robocasa's own registry, which needs
the robocasa venv since `robocasa` imports `robosuite`:

```bash
# Subdirs relative to the S3 prefix you uploaded the datasets under; the registry lays them
# out as v1.0/pretrain/{atomic,composite}/<Task>/<date>/lerobot.
gr00t/eval/sim/robocasa/robocasa_uv/.venv/bin/python -c "
import os
from pathlib import Path
import robocasa, robocasa.macros as macros
from robocasa.utils.dataset_registry import DATASET_SOUP_REGISTRY
# Same base the registry resolves paths against (see dataset_registry_utils.get_ds_meta).
base = macros.DATASET_BASE_PATH or os.path.join(Path(robocasa.__path__[0]).parent, 'datasets')
for m in DATASET_SOUP_REGISTRY['pretrain_human300']:
    print(os.path.relpath(m['path'], base))
" > soup.txt
wc -l soup.txt   # 300

export HF_TOKEN=$(cat ~/.cache/huggingface/token) WANDB_API_KEY=...
export S3_DATASET=s3://claire-yang-us-west-2/gr00t_lerobot_datasets/robocasa365/
export S3_REMOTE_SYNC=s3://claire-yang-us-west-2/gr00t_finetuning/
aws s3 cp soup.txt "$S3_DATASET"soup.txt

DATASET_SUBDIR="@soup.txt" \
DS_WEIGHTS_ALPHA=0.4 \
DATASET_SIZE_GB=$(aws s3 ls --summarize --recursive "$S3_DATASET" \
  | awk '/Total Size/ {printf "%d", $3/1024/1024/1024}') \
EMBODIMENT_TAG=ROBOCASA_PANDA_OMRON \
MODALITY_CONFIG_PATH="" \
MAX_STEPS=80000 GLOBAL_BATCH_SIZE=512 SAVE_STEPS=5000 \
bash scripts/sagemaker/train_gr00t_sagemaker.sh
```

Checkpoints land under `${S3_REMOTE_SYNC}sagemaker/${USER_NAME}/gr00t-finetune/<job>/checkpoint`
— you do **not** (and cannot) pass an `s3://` URI as `--output-dir`; that is always
`/opt/ml/checkpoints`, which SageMaker streams to `checkpoint_s3_uri`.

`DS_WEIGHTS_ALPHA` earns its keep on a *mixed-size* soup (e.g. robocasa's
`pretrain_human300_mg60`, which adds 60 MimicGen datasets at 10k demos each next to 100-demo
human dirs). On `pretrain_human300` every dataset is the same size, so any alpha is close to
uniform sampling.

## Storage budget (`input_mode="File"` stages the whole prefix)

The channel uses `input_mode="File"`, not `FastFile`, and that is deliberate: GR00T's dataset
init writes stats back into `<dataset>/meta/`, which a read-only FastFile mount rejects with
`OSError: [Errno 30] Read-only file system`. The consequence is that the **entire
`--s3-dataset` prefix** is downloaded onto the instance before training starts — listing three
subdirs out of a 300-dataset prefix still stages all 300. Scope the *prefix*, not just
`--dataset-subdir`.

The launcher prints the budget and refuses to submit when it cannot fit:

```
Storage budget: need ~1160 GB (dataset 900 GB + 5 x 34 GB checkpoints) on the p5 instance store (~30720 GB; --volume-size is ignored)
```

- `p4d`/`p4de`/`p5` are instance-store backed (8 × 1 TB, 8 × 1 TB, 8 × 3.84 TB): SageMaker
  mounts NVMe at `/opt/ml` and `--volume-size` is ignored — though it must still be a non-zero
  int to pass validation (see the `VolumeSizeInGB` gotcha below). Any type added to
  `INSTANCE_MAPPER` but not to `INSTANCE_STORE_BACKED` is treated as EBS-backed, where
  `--volume-size` is a hard ceiling.
- `--dataset-size-gb` defaults to `0`, which checks only the checkpoint half. Measure the real
  figure with `aws s3 ls --summarize --recursive "$S3_DATASET" | tail -2`.
- The entry point still logs `df -h /opt/ml` at startup, which is the ground truth.

**Cloud gotcha — queue mode reports success even when the job dies on arrival.** `queue.map()` returns a
`TrainingQueuedJob` and the launcher exits 0 as soon as the payload is accepted by Batch. SageMaker then
validates it asynchronously, so a rejected job shows up only as a `FAILED` Batch **service job** — never
as a SageMaker training job, and never in the queue listing. Always confirm with:
```bash
aws batch list-service-jobs --region us-west-2 --job-queue "$QUEUE_NAME" --job-status FAILED \
  --query 'jobSummaryList[].[jobName,jobId]' --output text | grep <your-user>
aws batch describe-service-job --region us-west-2 --job-id <jobId> --query '[status,statusReason]'
```
`statusReason` carries the real message. (Checking `list-training-jobs` is useless here — a job rejected
at validation never becomes one.)

**Cloud gotcha — `volume_size` must be a concrete int in queue mode.** In `fit` mode the SDK substitutes
its 30 GB default for `volume_size=None`, but queue mode serializes the estimator config verbatim into
the Batch `serviceRequestPayload`, so `None` → `"VolumeSizeInGB": null` → SageMaker reads 0 and rejects
with `Invalid VolumeSizeInGB: 0 GB. A minimum of 1 GB per instance is supported.` The launcher now
defaults `--volume-size` to **500** and refuses to submit a falsy value. 500 rather than 30 because one
GR00T checkpoint is ~34 GB; on p4d/p4de/p5 the value is moot anyway (instance store is mounted instead
of EBS).

**Cloud gotcha — keep the ECR image in the same account as the execution role.** The image used to live
in manip-cluster (682769330988) with a repo policy granting the shared-compute role `ecr:BatchGetImage`,
`ecr:GetDownloadUrlForLayer` and `ecr:BatchCheckLayerAvailability`. That resource-side grant was correct
and the pull still failed:

> Access denied for repository: `claireyang/gr00t` in registry ID: `682769330988`. Please check if your
> ECR repository and image exist and role `…CAM-Robotics-Sagemaker-role-us-west-2` has proper pull
> permissions for SageMaker: `ecr:BatchCheckLayerAvailability`, `ecr:BatchGetImage`,
> `ecr:GetDownloadUrlForLayer`

Cross-account ECR needs both halves, same as S3: the role's *identity* policy in 141701954645 also has to
cover the foreign repo ARN (plus `ecr:GetAuthorizationToken` on `*`, which is registry-level and cannot
be scoped). Rather than chase a second identity grant, `IMAGE` now points at
`141701954645.dkr.ecr.us-west-2.amazonaws.com/claireyang-gr00t:latest` — same account as the role, so no
repo policy is involved at all. This matches every other working job on the queue. Retag and push without
rebuilding:
```bash
SRC=682769330988.dkr.ecr.us-west-2.amazonaws.com/claireyang/gr00t:latest
DST=141701954645.dkr.ecr.us-west-2.amazonaws.com/claireyang-gr00t:latest
AWS_PROFILE=manip-cluster aws ecr get-login-password --region us-west-2 \
  | docker login --username AWS --password-stdin 682769330988.dkr.ecr.us-west-2.amazonaws.com
docker pull $SRC && docker tag $SRC $DST
AWS_PROFILE=shared-compute aws ecr create-repository --region us-west-2 --repository-name claireyang-gr00t
AWS_PROFILE=shared-compute aws ecr get-login-password --region us-west-2 \
  | docker login --username AWS --password-stdin 141701954645.dkr.ecr.us-west-2.amazonaws.com
docker push $DST
```

**Cloud gotcha — the bucket must be readable by the *execution role*, not by you.** SageMaker assumes
`CAM-Robotics-Sagemaker-role-us-west-2` and performs all S3 I/O as that identity, in **both** `fit` and
`queue` mode. Your own `aws s3 ls` succeeding proves nothing about whether the job will work. As of
2026-08-02, `s3://claire-yang-us-west-2/` listed fine from a terminal but the job failed with:

> User: `arn:aws:sts::141701954645:assumed-role/`**`CAM-Robotics-Sagemaker-role-us-west-2/SageMaker`**
> is not authorized to perform: `s3:ListBucket` on resource: `"arn:aws:s3:::claire-yang-us-west-2"`
> because **no identity-based policy** allows the `s3:ListBucket` action

Note the principal — that is not your SSO role. `claire-yang-us-west-2` is owned by **manip-cluster
(682769330988)** while the role lives in **shared-compute (141701954645)**, so this is cross-account and
needs an allow on **both** sides. The wording tells you which half is missing, and they were fixed in
sequence:

| Message | Missing half | Who fixes it |
| --- | --- | --- |
| `no identity-based policy allows` | the role's IAM policy in 141701954645 | shared-compute admin (done 2026-08-03) |
| `no resource-based policy allows` | the bucket policy in 682769330988 | you — `AWS_PROFILE=manip-cluster aws s3api put-bucket-policy` |

The bucket policy originally granted only the `AWSReservedSSO_Robo-SharedCompute-BatchOperator` SSO role,
which is why `aws s3 ls` worked from a terminal while the job failed. It now also carries
`SageMakerExecutionRoleListBucket` (`s3:ListBucket`, `s3:GetBucketLocation`) and
`SageMakerExecutionRoleReadWriteObjects` (`s3:GetObject`, `s3:PutObject`, `s3:DeleteObject`,
`s3:AbortMultipartUpload`, `s3:ListMultipartUploadParts` — the multipart pair matters because a ~34 GB
checkpoint always uploads multipart, and `DeleteObject` because `save_total_limit` prunes old ones).
Inspect it with `AWS_PROFILE=manip-cluster aws s3api get-bucket-policy --bucket claire-yang-us-west-2`;
your shared-compute SSO role is denied `s3:GetBucketPolicy` and will not show it.

You cannot verify the role's policy up front — the `Robo-SharedCompute-BatchOperator` SSO role is denied
`iam:ListRolePolicies`, `iam:ListAttachedRolePolicies`, `s3:GetBucketPolicy`, and `s3:ListAllMyBuckets`.
To see what a working configuration looks like, read the payload of a job that already succeeded on this
queue:
```bash
aws batch describe-service-job --region us-west-2 --job-id <someone-elses-succeeding-job> \
  --query serviceRequestPayload --output text | jq '{RoleArn, OutputDataConfig, InputDataConfig}'
```

**Cloud gotcha — the S3 buckets must be in the job's region (`us-west-2`).** SageMaker resolves the
input channel against the training job's *regional* S3 endpoint and does not follow S3's cross-region
301 redirect. A bucket in another region fails at channel download with a message that blames the
prefix and the role's permissions rather than the region:

> No S3 objects found under S3 URL `"s3://…/lerobot_style/"` given in input data source. Please ensure
> that the bucket exists in the selected region (us-west-2), that objects exist under that S3 prefix,
> and that the role `"…CAM-Robotics-Sagemaker-role-us-west-2"` has `"s3:ListBucket"` permissions …
> **Error message from S3: The bucket you are attempting to access must be addressed using the
> specified endpoint.**

Only that last sentence is diagnostic — the objects are present and `ListBucket` is granted. This is
why datasets and outputs moved off the shared CAM bucket `robotics-cam-data` (**us-east-1**) and onto
`claire-yang-us-west-2`. Note the submission side gives no warning: boto3 *does* follow the redirect,
so `sourcedir.tar.gz` uploads fine to a wrong-region bucket and only the job fails. The same constraint
applies to `S3_REMOTE_SYNC` (`output_path` / `checkpoint_s3_uri`). Check a bucket's region with:
```bash
aws s3api head-bucket --bucket <bucket> --query BucketRegion --output text
```

**Cloud gotcha — input channel must be writable (`File`, not `FastFile`).** GR00T's dataset init
writes statistics back into `<dataset>/meta/` (`stats.json` via `generate_stats`, and
`relative_stats.json` via `generate_rel_stats` — the latter dumps *unconditionally*, even when the
cache is fresh). A `FastFile` channel is a read-only S3 FUSE mount, so those writes fail early on
rank 0 with `OSError: [Errno 30] Read-only file system: .../meta/.stats.json.*.tmp` (surfaces as a
torchrun `ChildFailedError`, exit code 1). The launcher therefore pins `input_mode="File"`, which
stages the dataset (~1.2 GB) onto the writable instance volume.

**Cloud gotcha — pre-bake stats into S3 for multi-GPU jobs (else a NCCL watchdog timeout).** GR00T
generates stats inside `run_or_wait_on_rank0()` (`gr00t/utils/dist_utils.py`): rank 0 runs the ~6 min
`generate_rel_stats` pass (loads every trajectory for each relative-action key — `left_arm_eef` +
`right_arm_eef`) while ranks 1–7 block at the `all_reduce` collective in its `finally`. If rank 0's work
exceeds the NCCL watchdog (default **600 s**), the waiting ranks abort with `c10::DistBackendError` /
`Signal 6 (SIGABRT)` — surfaces as a torchrun `ChildFailedError`, exit code 1, ~10 min in. Fix: upload a
`stats.json`/`relative_stats.json` produced by an earlier run into the S3 dataset's `meta/` so rank 0
skips the slow pass (`generate_stats` early-returns; `generate_rel_stats` skips `calculate_stats_for_key`
and only does a sub-second dump — harmless on the writable File mount). This is effectively **required**
at 8-GPU scale, not just a speedup.
```bash
# stats files are written by the (root) container as mode 600 -- take ownership first
sudo chown "$USER:$USER" <dataset>/meta/stats.json <dataset>/meta/relative_stats.json
aws s3 cp <dataset>/meta/stats.json          s3://<bucket>/<dataset>/meta/stats.json          --region us-west-2
aws s3 cp <dataset>/meta/relative_stats.json s3://<bucket>/<dataset>/meta/relative_stats.json --region us-west-2
```
Alternative (no pre-bake): raise the `init_process_group` timeout so waiting ranks tolerate rank 0's
long pass — a code change that leaves the underlying "one rank busy for minutes under a collective"
fragility in place.

## Monitor

With `--submit-mode fit` (default): the wrapper passes `--wait`, so logs stream to your terminal until
the job ends. Otherwise watch the **SageMaker console → Training jobs**, or:
```bash
aws sagemaker describe-training-job --training-job-name <job> --region us-west-2 \
  --query TrainingJobStatus --output text
```
A successful smoke test writes checkpoints to
`s3://<remote-sync>/sagemaker/<user>/gr00t-finetune/<job>/checkpoint/`.

(In `queue` mode you'd instead monitor via `batchy` / the AWS Batch console, as in `batch_test`.)

## Local mode debug (SageMaker `local_gpu`) — recommended before any cloud run

Exercises the **full container path** (image → entry point → channel mounting → `finetune.sh` → real
GR00T training) on the puget's own GPUs. SageMaker runs the ECR image via local docker, so iterations
are far faster and cheaper than a cloud job. Debug your settings here first.

**Prerequisites (one time):**
```bash
# 1. SDK local extras (local mode drives `docker compose`):
uv pip install 'sagemaker[local]'

# 2. docker + compose on the puget:
sudo apt install docker.io
docker compose version                                   # any 2.x/3.x+ (see Compose v3+ gotcha below)
sudo usermod -aG docker $USER                            # then re-login (see docker-group gotcha below)

# 2b. NVIDIA Container Toolkit so the container can see the GPUs. Docker 29 discovers
#     GPUs via CDI, so a CDI spec must exist -- without it you get
#     "failed to discover GPU vendor from CDI" (see NVIDIA/CDI gotcha below):
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi   # must print GPUs

# 3. Build the image and tag it as the ECR URI, so local mode uses it WITHOUT pulling:
bash docker/build.sh
docker build -f docker/Dockerfile.sagemaker -t gr00t-finetune-sagemaker .
docker tag gr00t-finetune-sagemaker 141701954645.dkr.ecr.us-west-2.amazonaws.com/claireyang-gr00t:latest
```

**Run it:**
```bash
export HF_TOKEN=$(cat ~/.cache/huggingface/token)   # real token: the container downloads the gated backbone
LOCAL=1 bash scripts/sagemaker/train_gr00t_sagemaker.sh
```

`LOCAL=1` (handled in the wrapper) swaps in a **local `file://` dataset** (`LOCAL_DATASET_DIR`, mounted
in File mode — no S3 download), writes outputs to `file:///tmp/gr00t_local_out`, and applies small
debug defaults (`MAX_STEPS=5`, `GLOBAL_BATCH_SIZE=8`, `USE_WANDB=0`). Override any inline:
```bash
LOCAL=1 MAX_STEPS=2 GLOBAL_BATCH_SIZE=1 \
  LOCAL_DATASET_DIR=/abs/path/to/some_lerobot_root \
  bash scripts/sagemaker/train_gr00t_sagemaker.sh
```

**Gotchas:**
- `local_gpu` exposes **all** the puget's GPUs → `finetune.sh` runs `torchrun` across all of them and
  requires `GLOBAL_BATCH_SIZE % <#GPUs> == 0` (default `8` covers 1/2/4/8-GPU boxes; lower it for a
  smaller box).
- `LOCAL_DATASET_DIR` must be the LeRobot **root** (the dir holding `meta/ data/ videos/`).
- If the SDK rejects the `file://` output path, set `S3_REMOTE_SYNC=s3://<bucket>/...` — the container
  still runs locally; only the final model upload touches S3.
- The `smddp`/`nccl` backend note from the SageMaker onboarding guide does **not** apply here: we omit
  `distribution={"torch_distributed": ...}`, so `finetune.sh` just uses plain `torchrun` with `nccl`.
- **Compose v3+ / `ImportError: Docker Compose is not installed`** (even though `docker compose version`
  works): SageMaker SDK v2's local-mode probe (`sagemaker/local/image.py`) hardcodes a `"v2" in
  \`docker compose version\`` string check that fails on Compose v3/v4/v5. It then falls back to looking
  for a standalone `docker-compose` binary. Fix without touching the venv or migrating to SDK v3 — add a
  shim that forwards the old name to the plugin:
  ```bash
  mkdir -p ~/.local/bin
  printf '#!/usr/bin/env bash\nexec docker compose "$@"\n' > ~/.local/bin/docker-compose
  chmod +x ~/.local/bin/docker-compose   # ensure ~/.local/bin is on PATH
  ```
  Remove the shim once off SageMaker SDK v2 (v3's `ModelTrainer` dropped the check).
- **`permission denied ... unix:///var/run/docker.sock`**: your user isn't in (or hasn't picked up) the
  `docker` group. `sudo usermod -aG docker $USER` adds you, but an **already-open** shell keeps its old
  groups — `id` won't list `docker` until you start a fresh login session. Either re-login (fixes all
  future shells) or, to test in the current shell without re-login, wrap the run:
  ```bash
  sg docker -c "LOCAL=1 bash scripts/sagemaker/train_gr00t_sagemaker.sh"   # inherits exported env (HF_TOKEN, conda PATH)
  ```
- **`Error response from daemon: failed to discover GPU vendor from CDI: no known GPU vendor found`**:
  Docker 29 exposes the compose `deploy.resources.reservations.devices` GPU request through CDI, which
  needs an NVIDIA CDI spec that only the NVIDIA Container Toolkit generates. Run step 2b above. Confirm
  with plain docker first (`docker run --rm --gpus all ... nvidia-smi`) — this error is **not**
  SageMaker-specific, so if bare docker fails, so will local mode. **Regenerate the spec after any GPU
  driver update** (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`); a stale spec pointing
  at old device nodes resurfaces the same error.

## Entry-point smoke test (no docker, no AWS)

Even lighter than local mode — runs `sagemaker_entry.py` directly in your GR00T env to verify the
env/path mapping reproduces the target `finetune.sh` command on 1 GPU (no container involved):

```bash
export SM_CHANNEL_TRAINING=$PWD/demo_data SM_NUM_GPUS=1 HF_TOKEN=hf_xxx
export GR00T_REPO_DIR=$PWD HF_HOME=/tmp/hf_home
# /opt/ml/checkpoints isn't writable off-SageMaker, so point the output elsewhere:
export SM_CHECKPOINT_DIR=/tmp/g1dex3_smoketest
python scripts/sagemaker/sagemaker_entry.py \
  --base-model-path nvidia/GR00T-N1.7-3B --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path examples/G1Dex3/g1_dex3_modality_config.py --letter-box-transform true \
  --dataset-subdir place_cube_in_hand --max-steps 5 --save-steps 100 \
  --global-batch-size 2 --episode-sampling-rate 1.0 --use-wandb 0 --dataloader-num-workers 0
```

The soup plumbing is testable the same way, without a GPU — the dataset-existence check runs
before anything heavy, so a bad path fails in milliseconds:

```bash
mkdir -p /tmp/chan/A/lerobot /tmp/chan/B/lerobot
printf 'A/lerobot\nB/lerobot\n' > /tmp/chan/soup.txt
SM_CHANNEL_TRAINING=/tmp/chan SM_CHECKPOINT_DIR=/tmp/out GR00T_REPO_DIR=$PWD \
python scripts/sagemaker/sagemaker_entry.py --dataset-subdir '@soup.txt' --ds-weights-alpha 0.4
# -> "read 2 dataset roots from /tmp/chan/soup.txt", "dataset_path: 2 datasets",
#    "DS_WEIGHTS_ALPHA=0.4", then the real finetune.sh with a ':'-joined --dataset-path.
```

## Command reference

Recommended order: **entry-point smoke → local mode → cloud**.

| Goal | Command |
| ---- | ------- |
| Install client-side launcher deps | `uv pip install boto3 'sagemaker[local]'` |
| Build the training image | `bash docker/build.sh && docker build -f docker/Dockerfile.sagemaker -t gr00t-finetune-sagemaker .` |
| Build from a registry base (skip local base build) | `docker build -f docker/Dockerfile.sagemaker --build-arg BASE_IMAGE=<uri> -t gr00t-finetune-sagemaker .` |
| Tag + push to ECR | `aws ecr get-login-password --region us-west-2 \| docker login --username AWS --password-stdin 141701954645.dkr.ecr.us-west-2.amazonaws.com && docker tag gr00t-finetune-sagemaker $IMAGE && docker push $IMAGE` |
| Entry-point smoke (no docker/AWS) | see *Entry-point smoke test* above |
| **Local mode debug** | `LOCAL=1 bash scripts/sagemaker/train_gr00t_sagemaker.sh` |
| Local mode, override knobs | `LOCAL=1 MAX_STEPS=2 GLOBAL_BATCH_SIZE=1 bash scripts/sagemaker/train_gr00t_sagemaker.sh` |
| Cloud run (fit) | `bash scripts/sagemaker/train_gr00t_sagemaker.sh` |
| Cloud run, build+push image first | `python scripts/sagemaker/launch_sagemaker.py --build-image --user claire-yang --s3-dataset s3://… --s3-remote-sync s3://…` |
| Cloud run, stream logs | `WAIT=1 bash scripts/sagemaker/train_gr00t_sagemaker.sh` |
| Job status | `aws sagemaker describe-training-job --training-job-name <job> --region us-west-2 --query TrainingJobStatus --output text` |

Env vars the wrapper reads: `LOCAL`, `LOCAL_DATASET_DIR`, `USER_NAME`, `AWS_PROFILE_NAME`, `S3_DATASET`,
`S3_REMOTE_SYNC`, `INSTANCE_TYPE`, `MAX_STEPS`, `SAVE_STEPS`, `GLOBAL_BATCH_SIZE`,
`EPISODE_SAMPLING_RATE`, `DATALOADER_NUM_WORKERS`, `USE_WANDB`, `WAIT`, plus the secrets `HF_TOKEN`
(required) and `WANDB_API_KEY` (only if `USE_WANDB=1`).
