#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Submit a full G1-Dex3 finetuning run to SageMaker Batch (single node, us-west-2).
# Every knob is env-overridable, e.g. for a quick smoke test:
#   MAX_STEPS=5 GLOBAL_BATCH_SIZE=8 INSTANCE_TYPE=p4 bash scripts/sagemaker/train_gr00t_sagemaker.sh
#
# For the style-conditioned run:
#   STYLE_DIM=3 bash scripts/sagemaker/train_gr00t_sagemaker.sh
# which also switches the modality config to the one declaring the style modality.
#
# Prerequisites (see scripts/sagemaker/README.md):
#   * export HF_TOKEN=...            (gated nvidia/Cosmos-Reason2-2B accepted on HF)
#   * export WANDB_API_KEY=...       (only if USE_WANDB=1)
#   * image built + pushed to ECR    (or pass --build-image)
#   * dataset in S3 (S3_DATASET), outputs bucket (S3_REMOTE_SYNC)
set -x -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- account / data ---
# Compute runs in shared-compute (141701954645) via a CAM Batch queue (QUEUE_NAME).
#
# The bucket must satisfy TWO independent constraints, and violating either produces the
# same opaque "No S3 objects found under S3 URL ..." failure from SageMaker:
#
#  1. SAME REGION as the job (us-west-2). SageMaker resolves input channels against the
#     job's regional S3 endpoint and does NOT follow S3's cross-region 301 redirect, so
#     the shared CAM bucket `robotics-cam-data` (us-east-1) fails with a trailing
#     "Error message from S3: The bucket you are attempting to access must be addressed
#     using the specified endpoint" -- even though the objects are there.
#
#  2. READABLE BY THE EXECUTION ROLE, which is NOT your SSO identity -- SageMaker assumes
#     CAM-Robotics-Sagemaker-role-us-west-2 and does all S3 I/O as it, in both `fit` and
#     `queue` mode. So `aws s3 ls` succeeding from your terminal proves nothing. On
#     2026-08-02 that role could not list the bucket below:
#       "arn:aws:sts::141701954645:assumed-role/CAM-Robotics-Sagemaker-role-us-west-2/
#        SageMaker is not authorized to perform: s3:ListBucket on
#        arn:aws:s3:::claire-yang-us-west-2 because no identity-based policy allows"
#     "no identity-based policy allows" means the gap is in the role's OWN IAM policy, so
#     a bucket policy cannot close it -- the role's permissions have to be widened by a
#     shared-compute admin. You cannot inspect them yourself: the BatchOperator SSO role
#     is denied iam:ListRolePolicies, s3:GetBucketPolicy and s3:ListAllMyBuckets.
#
# Both constraints apply to S3_REMOTE_SYNC (output_path / checkpoint_s3_uri) too.
S3_BASE="${S3_BASE:-s3://claire-yang-us-west-2}"
USER_NAME="${USER_NAME:-claire-yang}"

# Cost-allocation tags, applied to the SageMaker training job AND the Batch service job.
TRI_PROJECT="${TRI_PROJECT:-LBM:PJ-0109}"
TRI_OWNER_EMAIL="${TRI_OWNER_EMAIL:-claire.yang@tri.global}"
AWS_PROFILE_NAME="${AWS_PROFILE_NAME:-shared-compute}"
AWS_REGION_NAME="${AWS_REGION_NAME:-us-west-2}"
SUBMIT_MODE="${SUBMIT_MODE:-queue}"
# No default: the real CAM Batch queue name is environment-specific. Discover it with
#   aws batch describe-job-queues --region us-west-2 --profile shared-compute \
#     --query 'jobQueues[].[jobQueueName,state,jobQueueType]' --output table
QUEUE_NAME="${QUEUE_NAME:-${BATCH_QUEUE_NAME:-}}"
# Batch fair-share scheduling priority, 1-9999, higher wins. Queue mode only.
BATCH_PRIORITY="${BATCH_PRIORITY:-400}"

# --- local mode (LOCAL=1): debug with local docker + local dataset, no cloud GPUs ---
# Runs the ECR image via local docker; needs docker + docker-compose (>1.29) and the
# NVIDIA container runtime. See scripts/sagemaker/README.md.
LOCAL="${LOCAL:-0}"
LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-/home/claireyang/code/github.com/claireyyang/data_preprocessing_robotics/demonstrative_gestures/out/curated_50both_25left_25right}"
if [ "$LOCAL" = "1" ]; then
    # File-mode local mount (no S3 download); write outputs locally (no S3 needed).
    : "${S3_DATASET:=file://${LOCAL_DATASET_DIR}}"
    : "${S3_REMOTE_SYNC:=file:///tmp/gr00t_local_out}"
    # Small, safe debug defaults (only applied if not already set in the env).
    # local_gpu exposes ALL local GPUs, so GLOBAL_BATCH_SIZE must divide the GPU
    # count -- 8 is safe for 1/2/4/8-GPU boxes.
    : "${MAX_STEPS:=5}"
    : "${SAVE_STEPS:=100}"
    : "${GLOBAL_BATCH_SIZE:=8}"
    : "${EPISODE_SAMPLING_RATE:=1.0}"
    : "${DATALOADER_NUM_WORKERS:=0}"
    : "${USE_WANDB:=0}"
fi

# --- style conditioning ---
# STYLE_DIM=0 trains a stock N1.7. STYLE_DIM=3 turns on the [is_left, is_right,
# speed_norm] conditioning and switches to the modality config that declares the style
# modality (the plain config would leave the style key absent and the run would fail fast).
STYLE_DIM="${STYLE_DIM:-0}"
STYLE_INJECT_MODE="${STYLE_INJECT_MODE:-both}"
STYLE_DROPOUT_PROB="${STYLE_DROPOUT_PROB:-0.1}"
STYLE_AUX_LOSS_WEIGHT="${STYLE_AUX_LOSS_WEIGHT:-0.1}"
if [ "$STYLE_DIM" != "0" ]; then
    : "${MODALITY_CONFIG_PATH:=examples/G1Dex3/g1_dex3_style_modality_config.py}"
fi
# ${VAR-default}, NOT ${VAR:-default}: MODALITY_CONFIG_PATH="" is a meaningful value
# (use the built-in modality config for the embodiment tag, e.g. ROBOCASA_PANDA_OMRON), and
# the colon form would silently replace it with the G1-Dex3 config.
MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH-examples/G1Dex3/g1_dex3_modality_config.py}"

# --- embodiment / dataset selection ---
# EMBODIMENT_TAG must match the tag the dataset's meta/modality.json was written for.
# Set MODALITY_CONFIG_PATH="" for tags with a built-in config (e.g. ROBOCASA_PANDA_OMRON).
EMBODIMENT_TAG="${EMBODIMENT_TAG:-NEW_EMBODIMENT}"
# DATASET_SUBDIR: ':'-separated LeRobot roots under S3_DATASET, for a dataset soup.
# Empty means S3_DATASET itself is the single dataset root. Example (RoboCasa
# pretrain_human300, generated from robocasa's DATASET_SOUP_REGISTRY):
#   DATASET_SUBDIR="v1.0/pretrain/atomic/CloseDrawer/20250819/lerobot:..."
DATASET_SUBDIR="${DATASET_SUBDIR:-}"
# DS_WEIGHTS_ALPHA: soup sampling weight = len(dataset)**alpha. Empty = unset. Matters
# when the soup mixes wildly different dataset sizes (e.g. 100-demo human dirs next to
# 10k-demo MimicGen dirs); near a no-op when they're all the same size.
DS_WEIGHTS_ALPHA="${DS_WEIGHTS_ALPHA:-}"
# Size of the S3_DATASET prefix in GB. input_mode=File stages the WHOLE prefix onto the
# instance, so the launcher checks it against /opt/ml capacity. 0 skips that half of the
# check. Measure: aws s3 ls --summarize --recursive "$S3_DATASET" | tail -2
DATASET_SIZE_GB="${DATASET_SIZE_GB:-0}"

# S3_DATASET must point at the LeRobot dataset ROOT (the dir containing meta/ data/ videos/),
# or -- with DATASET_SUBDIR set -- at the prefix holding all of the soup's roots.
S3_DATASET="${S3_DATASET:-${S3_BASE}/gr00t_lerobot_datasets/lerobot_style/}"
S3_REMOTE_SYNC="${S3_REMOTE_SYNC:-${S3_BASE}/gr00t_finetuning/}"

# --- instance + hyperparameters (real-run defaults) ---
# p4/p4de/p5 all have 8 GPUs, so GLOBAL_BATCH_SIZE MUST be a multiple of 8
# (GR00T asserts global_batch_size % num_gpus == 0; per-device batch = global / 8).
INSTANCE_TYPE="${INSTANCE_TYPE:-p5}"          # 8x H100 80GB, the tri-cam-robotics default
MAX_STEPS="${MAX_STEPS:-10000}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"   # ~34 GB per checkpoint
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"  # per-device 4 on 8 GPUs; 80GB has room to raise to 64
EPISODE_SAMPLING_RATE="${EPISODE_SAMPLING_RATE:-1.0}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
USE_WANDB="${USE_WANDB:-1}"

# --wait streams logs and blocks until the run finishes (hours). Off by default for
# a full run -- submit and monitor async. Set WAIT=1 to stream instead.
WAIT="${WAIT:-0}"

set +x  # don't echo the secret under `set -x`
if [ "$USE_WANDB" = "1" ] && [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WARNING: USE_WANDB=1 but WANDB_API_KEY is not exported; the job may stall at wandb login." >&2
fi
set -x

ARGS=(
    --user "$USER_NAME"
    --region "$AWS_REGION_NAME"
    --profile "$AWS_PROFILE_NAME"
    --submit-mode "$SUBMIT_MODE"
    --priority "$BATCH_PRIORITY"
    --instance-type "$INSTANCE_TYPE"
    --s3-dataset "$S3_DATASET"
    --s3-remote-sync "$S3_REMOTE_SYNC"
    --base-model-path nvidia/GR00T-N1.7-3B
    --embodiment-tag "$EMBODIMENT_TAG"
    --modality-config-path "$MODALITY_CONFIG_PATH"
    --dataset-subdir "$DATASET_SUBDIR"
    --ds-weights-alpha "$DS_WEIGHTS_ALPHA"
    --dataset-size-gb "$DATASET_SIZE_GB"
    --letter-box-transform true
    --max-steps "$MAX_STEPS"
    --save-steps "$SAVE_STEPS"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --episode-sampling-rate "$EPISODE_SAMPLING_RATE"
    --use-wandb "$USE_WANDB"
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS"
    --save-total-limit "$SAVE_TOTAL_LIMIT"
    --style-dim "$STYLE_DIM"
    --style-inject-mode "$STYLE_INJECT_MODE"
    --style-dropout-prob "$STYLE_DROPOUT_PROB"
    --style-aux-loss-weight "$STYLE_AUX_LOSS_WEIGHT"
    --tri-project "$TRI_PROJECT"
    --tri-owner-email "$TRI_OWNER_EMAIL"
)
if [ -n "${VOLUME_SIZE:-}" ]; then
    ARGS+=(--volume-size "$VOLUME_SIZE")
fi
if [ -n "$QUEUE_NAME" ]; then
    ARGS+=(--queue-name "$QUEUE_NAME")
fi
if [ "$LOCAL" = "1" ]; then
    ARGS+=(--local)
fi
if [ "$WAIT" = "1" ]; then
    ARGS+=(--wait)
fi

python3 "$DIR/launch_sagemaker.py" "${ARGS[@]}"
