#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Launch GR00T finetuning as a SageMaker training job.

Default submission is --submit-mode queue, targeting an AWS Batch
SAGEMAKER_TRAINING queue in us-west-2 under the shared-compute account
(141701954645). The queue name has NO default -- pass --queue-name or set
BATCH_QUEUE_NAME; see the constant below for how to discover it. --submit-mode fit
submits directly to SageMaker instead, which is the only option in accounts without
such a queue (e.g. 124224456861, whose Batch queues are all ECS -- the earlier home
of this script).

Note AWS Batch renames the underlying training job (`AWSBatch<base><hash>`), so the
name passed via job_names is a base, not the final TrainingJobName.

Per the CAM robotics guidance: run under shared-compute with role
CAM-Robotics-Sagemaker-role-us-west-2.

Datasets, artifacts and checkpoints live in `s3://claire-yang-us-west-2/`. Two
constraints on that bucket, both of which surface as the same opaque "No S3
objects found under S3 URL ..." error: (1) it must be in the job's region,
because SageMaker resolves input channels against the regional S3 endpoint and
does not follow S3's cross-region 301 redirect; (2) it must be readable by the
*execution role* -- not by your SSO identity -- since SageMaker assumes
CAM-Robotics-Sagemaker-role-us-west-2 for all S3 I/O regardless of submit mode.
claire-yang-us-west-2 is owned by manip-cluster (682769330988), so access to it
is CROSS-ACCOUNT and needs an allow on both sides: the execution role's identity
policy in 141701954645 (widened by a shared-compute admin on 2026-08-03) AND the
bucket policy in 682769330988 (statements SageMakerExecutionRole*). Read the
denial message carefully -- "no identity-based policy allows" vs "no
resource-based policy allows" tells you which half is missing. Both constraints
apply to output_path / checkpoint_s3_uri as well. The ECR image is in
shared-compute (141701954645), same account as the role, so its pull is
same-account and needs no repo policy.

Adapted from TRI-ML/batch_test/launch_sagemaker.py. Differences from that
open_lm launcher:
  * NAME + entry point target the GR00T finetuning wrapper (scripts/sagemaker/sagemaker_entry.py).
  * The dataset is passed as a real SageMaker input channel ('training'),
    because GR00T reads a local LeRobot dataset root -- it does not stream S3
    manifests the way open_lm did (batch_test used inputs=[None]). Do NOT
    "fix" this back toward the batch_test snippet; without the channel the
    container has no dataset.
  * HF_TOKEN is injected into the container so the gated VLM backbone
    (nvidia/Cosmos-Reason2-2B) can be downloaded at runtime.
  * distribution={"torch_distributed": ...} is intentionally OMITTED -- this is
    single-node multi-GPU and examples/finetune.sh owns the torchrun fan-out.

======================================================================
CUSTOMIZE THESE FOR YOUR ACCOUNT (see the knobs table in the README):
  - roles[...]            : your SageMaker execution role ARN(s)
  - IMAGE                 : your ECR image URI (built from docker/Dockerfile.sagemaker)
  - --s3-dataset          : S3 URI of your LeRobot dataset root
  - --s3-remote-sync      : your S3 bucket for outputs/checkpoints
  - HF_TOKEN env var      : set before running; pre-accept the gated HF license
  - tags (tri.project)    : your project code / owner email
======================================================================
"""

import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import subprocess
import time

import boto3
import sagemaker
from sagemaker.pytorch import PyTorch


# NOTE: sagemaker.aws_batch.training_queue is imported lazily inside the "queue"
# submit-mode branch -- it only exists in newer SDKs and is only needed when
# targeting an AWS Batch SAGEMAKER_TRAINING queue. Default submission is
# estimator.fit(), which has no such dependency.


logging.getLogger().setLevel(logging.ERROR)

NAME = "gr00t-finetune"

INSTANCE_MAPPER = {
    "p4": "ml.p4d.24xlarge",
    "p4de": "ml.p4de.24xlarge",
    "p5": "ml.p5.48xlarge",
}

# Instance types where SageMaker mounts the local NVMe instance store at /opt/ml
# INSTEAD of an EBS volume, which makes --volume-size (VolumeSizeInGB) moot: p4d/p4de
# ship 8 x 1 TB and p5 8 x 3.84 TB. It still has to be a valid non-zero int to pass
# validation. Any instance type added to INSTANCE_MAPPER that is NOT listed here is
# EBS-backed, and then --volume-size is a hard ceiling on
# (staged dataset + retained checkpoints) -- see check_storage_budget.
INSTANCE_STORE_BACKED = {"p4", "p4de", "p5"}
INSTANCE_STORE_GB = {"p4": 8 * 1000, "p4de": 8 * 1000, "p5": 8 * 3840}

# CreateTrainingJob caps each HyperParameters value at 2500 characters. A dataset soup
# passed inline as a ':'-separated list hits this fast (RoboCasa's pretrain_human300 is
# ~17 KB of paths), and the rejection arrives asynchronously in queue mode -- as a FAILED
# Batch service job, long after this script exits 0. Hence the pre-flight check, which
# points at the '@manifest' form instead.
HYPERPARAM_VALUE_MAX_CHARS = 2500

# One GR00T checkpoint is ~34 GB (~8.7 GB model states + ~2.3 GB x 8 rank optimizer
# states). save_total_limit of them are kept on the instance at once.
CHECKPOINT_GB = 34

roles = {
    # shared-compute (141701954645) -- the CAM robotics SageMaker role. This is the role
    # the job itself runs as, and it must be this one for the CAM Batch queue (matches the
    # RoleArn in a working vla_foundry job). Override with --role-arn / SAGEMAKER_ARN.
    "us-west-2": "arn:aws:iam::141701954645:role/CAM-Robotics-Sagemaker-role-us-west-2",
    # Legacy: direct estimator.fit() in TRI account 124224456861 (no Batch queue there).
    "us-east-1": "arn:aws:iam::124224456861:role/service-role/SageMaker-SageMakerAllAccess",
}

# AWS Batch SAGEMAKER_TRAINING queue for --submit-mode queue. There is deliberately no
# default: the real CAM queue name is long and environment-specific, and a wrong default
# fails late with an opaque AccessDenied that reads like a permissions problem. Pass
# --queue-name or set BATCH_QUEUE_NAME. Discover it with:
#   aws batch describe-job-queues --region us-west-2 --profile shared-compute \
#     --query 'jobQueues[].jobQueueName' --output table
DEFAULT_QUEUE_NAME = os.getenv("BATCH_QUEUE_NAME")

# ECR image URI (or pass --build-image to build+push from the Dockerfile).
# Hosted in shared-compute (141701954645) -- the SAME account as the execution role, so
# the pull is same-account and needs no ECR repo policy at all. This is what every other
# working job on the CAM queue does.
#
# It previously lived in manip-cluster (682769330988). That repo's policy DID grant the
# execution role ecr:BatchGetImage + ecr:GetDownloadUrlForLayer + ecr:BatchCheckLayer-
# Availability, but cross-account ECR needs BOTH sides and the role's *identity* policy
# in 141701954645 did not cover the foreign repo ARN, so the pull failed with
# "Access denied for repository: claireyang/gr00t in registry ID: 682769330988".
# Same identity-vs-resource split as the S3 problem. Moving the image same-account
# sidesteps it. Override with GR00T_SAGEMAKER_IMAGE.
IMAGE = os.getenv(
    "GR00T_SAGEMAKER_IMAGE",
    "141701954645.dkr.ecr.us-west-2.amazonaws.com/claireyang-gr00t:latest",
)

# Path to the SageMaker Dockerfile in this repo (used only with --build-image).
REPO_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = REPO_ROOT / "docker" / "Dockerfile.sagemaker"


def get_env_variable(var_name, default=None):
    return os.getenv(var_name, default)


def create_session(profile, region):
    try:
        if region is None:
            region = get_env_variable("AWS_DEFAULT_REGION", "us-west-2")
        if profile is not None:
            session = boto3.session.Session(profile_name=profile, region_name=region)
            boto3.setup_default_session(profile_name=profile, region_name=region)
        elif get_env_variable("AWS_PROFILE") is not None:
            session = boto3.session.Session(
                profile_name=get_env_variable("AWS_PROFILE"), region_name=region
            )
            boto3.setup_default_session(
                profile_name=get_env_variable("AWS_PROFILE"), region_name=region
            )
        else:
            boto3.setup_default_session(region_name=region)
            session = boto3.session.Session(region_name=region)
        return sagemaker.Session(session)
    except Exception as e:
        print(f"Failed to create session: {e}")
        return None


def run_command(command):
    print(f"=> {command}")
    subprocess.run(command, shell=True, check=True)


def get_sagemaker_role_arn(region, override=None):
    if override:
        return override
    try:
        return roles[region]
    except KeyError:
        raise ValueError(
            f"Region {region} not supported. Add it to `roles` or pass --role-arn."
        )


def _ecr_registry(uri):
    """Return the '<acct>.dkr.ecr.<region>.amazonaws.com' host of an ECR image URI, else None."""
    host = uri.split("/", 1)[0]
    return host if ".dkr.ecr." in host and ".amazonaws.com" in host else None


def get_image(base_image, profile="shared-compute", region="us-west-2"):
    """Build docker/Dockerfile.sagemaker and push to the IMAGE repo; return its URI.

    ``base_image`` is passed as the BASE_IMAGE build-arg (Option B) so the base can
    be a local tag (default ``gr00t:latest``) or a registry URI.

    ``profile`` must have ECR write access in the account that owns IMAGE. IMAGE now
    lives in shared-compute (141701954645), the same account that submits the job, so
    the default (--profile, i.e. shared-compute) is correct and --ecr-profile is only
    needed if you point IMAGE back at a registry in another account -- you cannot create
    or push a repo you do not own, which shows up as a "403 Forbidden" on the manifest
    HEAD. CAVEAT: the base-image login and the push login both use this one ``profile``,
    so a base_image in a *different* account from IMAGE cannot be authenticated here.
    That is fine for the default base (``gr00t:latest``, a local tag -- no login at all);
    if you ever need a cross-account base, `docker login` to it by hand first.
    """
    os.environ["AWS_PROFILE"] = f"{profile}"
    repo_uri = IMAGE.rsplit(":", 1)[0]  # strip the tag -> ".../claireyang-gr00t"
    repo_name = repo_uri.split(".amazonaws.com/", 1)[1]  # -> "claireyang-gr00t"
    login_cmd = (
        f"aws ecr get-login-password --region {region} --profile {profile} "
        f"| docker login --username AWS --password-stdin"
    )

    print(f"Building GR00T SageMaker container (ECR profile: {profile})")
    commands = []
    # If the base lives in ECR, authenticate to that registry so `docker build` can pull it.
    base_registry = _ecr_registry(base_image)
    if base_registry:
        commands.append(f"{login_cmd} {base_registry}")
    commands += [
        f"docker build --progress=plain -f {DOCKERFILE} "
        f"--build-arg BASE_IMAGE={base_image} -t {IMAGE} {REPO_ROOT}",
        f"{login_cmd} {_ecr_registry(IMAGE)}",
        (
            f"aws --region {region} --profile {profile} ecr describe-repositories "
            f"--repository-names {repo_name} || "
            f"aws --region {region} --profile {profile} ecr create-repository "
            f"--repository-name {repo_name}"
        ),
    ]
    command = "\n".join([f"{x} || exit 1" for x in commands])
    run_command(command)
    run_command(f"docker push {IMAGE}")
    print("Sleeping for 5 seconds to ensure push succeeded")
    time.sleep(5)
    return IMAGE


def check_storage_budget(instance_type, volume_size, dataset_size_gb, save_total_limit, local):
    """Sanity-check /opt/ml capacity against staged dataset + retained checkpoints.

    ``input_mode="File"`` downloads the ENTIRE ``--s3-dataset`` prefix onto the
    instance before training starts (it has to: GR00T's dataset init writes stats back
    into ``<dataset>/meta/``, which a read-only FastFile mount rejects). A dataset soup
    is easily 100x a single-task dataset, so this stopped being a formality once
    multi-root ``--dataset-subdir`` became possible. Pass ``--dataset-size-gb`` (from
    ``aws s3 ls --summarize --recursive``) to get a real check; 0 only prints the budget.
    """
    if local:
        return

    checkpoints_gb = CHECKPOINT_GB * max(int(save_total_limit), 1)
    # Staging keeps the download plus whatever the loader writes back; 10% headroom.
    needed_gb = int(dataset_size_gb * 1.1) + checkpoints_gb

    if instance_type in INSTANCE_STORE_BACKED:
        capacity_gb = INSTANCE_STORE_GB[instance_type]
        where = f"{instance_type} instance store (~{capacity_gb} GB; --volume-size is ignored)"
    else:
        capacity_gb = volume_size
        where = f"EBS volume (--volume-size {volume_size} GB)"

    print(
        f"Storage budget: need ~{needed_gb} GB "
        f"(dataset {dataset_size_gb} GB + {save_total_limit} x {CHECKPOINT_GB} GB "
        f"checkpoints) on the {where}"
    )
    if not dataset_size_gb:
        print(
            "  NOTE: --dataset-size-gb is 0, so the dataset half of that is unchecked. "
            "Measure it with: aws s3 ls --summarize --recursive <s3-dataset>"
        )
    if needed_gb > capacity_gb:
        raise SystemExit(
            f"Storage budget exceeded: ~{needed_gb} GB needed but only ~{capacity_gb} GB "
            f"available on the {where}. Either raise --volume-size, drop "
            f"--save-total-limit, or narrow --s3-dataset (the whole prefix is staged, "
            f"not just the --dataset-subdir entries). Overriding this check means the run "
            f"dies mid-training on ENOSPC, hours in."
        )


def get_job_name(base):
    now = datetime.now()
    now_ms_str = f"{now.microsecond // 1000:03d}"
    date_str = f"{now.strftime('%Y-%m-%d-%H-%M-%S')}-{now_ms_str}"
    return "-".join([base, date_str])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="Run in SageMaker local_gpu mode")
    parser.add_argument("--user", required=True, help="User name (used in job/base names + tags)")

    # Cost-allocation tags. Applied to BOTH the SageMaker training job and (in queue mode)
    # the Batch service job. Required where a tagging policy is enforced, so they are
    # validated as non-empty rather than silently defaulting to something wrong.
    parser.add_argument(
        "--tri-project",
        default=os.getenv("TRI_PROJECT", "LBM:PJ-0109"),
        help="tri.project tag value (env: TRI_PROJECT)",
    )
    parser.add_argument(
        "--tri-owner-email",
        default=os.getenv("TRI_OWNER_EMAIL", "claire.yang@tri.global"),
        help="tri.owner.email tag value (env: TRI_OWNER_EMAIL)",
    )
    parser.add_argument(
        "--no-tags",
        action="store_true",
        help="Submit with NO tags. Escape hatch for callers lacking sagemaker:AddTags "
        "(or batch:TagResource): tagging on create is a separate IAM action from "
        "CreateTrainingJob, so a caller allowed to train can still be denied the tag. "
        "Use only to unblock testing -- untagged jobs break cost allocation.",
    )

    # AWS / profile args
    parser.add_argument("--region", default="us-west-2", help="AWS region")
    parser.add_argument(
        "--profile", default="shared-compute", help="AWS profile to use"
    )
    parser.add_argument(
        "--role-arn",
        default=os.getenv("SAGEMAKER_ARN"),
        help="SageMaker execution role the JOB runs as (env: SAGEMAKER_ARN). Defaults to "
        "roles[region]. For the CAM queue this must be "
        "arn:aws:iam::141701954645:role/CAM-Robotics-Sagemaker-role-us-west-2.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="ECR image URI override (env: GR00T_SAGEMAKER_IMAGE). Defaults to IMAGE.",
    )
    parser.add_argument("--build-image", action="store_true", help="Build + push the ECR image")
    parser.add_argument(
        "--ecr-profile",
        default=None,
        help="AWS profile with ECR write access in the account owning IMAGE. IMAGE now "
        "lives in the submission account (141701954645 / shared-compute), so the default "
        "(--profile) is correct; only set this if you repoint IMAGE at another account's "
        "registry, which --profile cannot push to.",
    )
    parser.add_argument(
        "--base-image",
        default="gr00t:latest",
        help="Base image for the build (BASE_IMAGE build-arg); local tag or ECR URI",
    )
    parser.add_argument(
        "--s3-remote-sync", default=None, help="S3 output root (else reads S3_REMOTE_SYNC env var)"
    )
    parser.add_argument(
        "--code-location",
        default=None,
        help="S3 root for the uploaded source tarball. Defaults to the output path. "
        "Unlike outputs (written by the execution role), this is uploaded by YOUR "
        "credentials at submit time, so it must be a bucket your own identity can write "
        "to. Cross-account S3 needs both a bucket policy AND an identity policy, and a "
        "federated SSO role typically has no S3 writes in its permission set -- so a "
        "manip-cluster bucket fails here even though the execution role can use it. "
        "Point this at a bucket in the submitting account and leave --s3-remote-sync "
        "on manip-cluster, which keeps artifacts and checkpoints where policy requires.",
    )
    parser.add_argument(
        "--submit-mode",
        default="queue",
        choices=["fit", "queue"],
        help="'queue' (default) submits to an AWS Batch SAGEMAKER_TRAINING FSS queue "
        f"(batch_test style; default queue {DEFAULT_QUEUE_NAME}). 'fit' submits directly "
        "to SageMaker, for accounts with no such queue.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="fit mode: stream logs and block until the job finishes (good for smoke tests)",
    )
    parser.add_argument(
        "--queue-name",
        default=DEFAULT_QUEUE_NAME,
        help="queue mode: AWS Batch SAGEMAKER_TRAINING queue name (env: BATCH_QUEUE_NAME). "
        "No default -- the real CAM queue name is environment-specific, and a wrong one "
        "fails with an AccessDenied that misleadingly reads as a permissions problem.",
    )
    parser.add_argument(
        "--priority",
        default=int(os.getenv("BATCH_PRIORITY", "400")),
        type=int,
        help="Batch fair-share scheduling priority, 1-9999, higher wins (env: "
        "BATCH_PRIORITY). Only meaningful in queue mode.",
    )
    parser.add_argument("--fss-identifier", default="default", help="FSS share id (do not change)")

    # Instance args
    parser.add_argument("--instance-type", default="p5", choices=list(INSTANCE_MAPPER.keys()))
    parser.add_argument(
        "--volume-size",
        type=int,
        # MUST be a concrete int, never None. In `fit` mode the SDK substitutes its own
        # 30 GB default for None, but in `queue` mode the estimator config is serialized
        # straight into the Batch serviceRequestPayload, where None becomes
        # "VolumeSizeInGB": null and SageMaker reads it as 0 -- the job fails validation
        # in seconds with "Invalid VolumeSizeInGB: 0 GB. A minimum of 1 GB per instance
        # is supported." 500 (not the SDK's 30) because a single GR00T checkpoint is
        # ~34 GB, so 30 GB cannot hold even one on an EBS-backed instance type.
        default=int(os.environ.get("VOLUME_SIZE") or 500),
        help="ML storage volume size in GB (env: VOLUME_SIZE), default 500. NOTE: "
        "p4d/p4de/p5 are Nitro instances with "
        "large local NVMe, and SageMaker mounts that instance store INSTEAD of EBS for "
        "such types -- so this is likely ignored there and /opt/ml has TBs. Raise it if a "
        "run fails writing checkpoints (GR00T checkpoints are ~34 GB each: ~8.7 GB model "
        "states + ~2.3 GB x 8 rank optimizer states). The entry point logs `df -h /opt/ml` "
        "at startup so you can see the real figure.",
    )
    parser.add_argument(
        "--dataset-size-gb",
        type=int,
        default=int(os.environ.get("DATASET_SIZE_GB") or 0),
        help="Size of the --s3-dataset prefix in GB (env: DATASET_SIZE_GB), used to check "
        "that the staged dataset plus retained checkpoints fit /opt/ml. input_mode=File "
        "stages the ENTIRE prefix, which matters for dataset soups. 0 (default) skips the "
        "dataset half of the check. Measure with: "
        "aws s3 ls --summarize --recursive <s3-dataset> | tail -2",
    )
    parser.add_argument(
        "--max-run", type=int, default=5 * 24 * 60 * 60, help="Max job runtime (default 5 days)"
    )

    # GR00T dataset + hyperparameters
    parser.add_argument("--s3-dataset", required=True, help="S3 URI of the LeRobot dataset root")
    parser.add_argument(
        "--dataset-subdir",
        default="",
        help="Path under the channel to the dataset root. Accepts a ':'-separated list "
        "of roots to train on a dataset soup, or '@soup.txt' to read one root per line "
        "from a manifest uploaded under --s3-dataset (required past ~2500 chars of "
        "paths -- see HYPERPARAM_VALUE_MAX_CHARS). Each root is joined against the "
        "channel mount in the container. Empty means the channel root IS the dataset. "
        "NOTE: the whole --s3-dataset prefix is staged onto the instance regardless of "
        "how few subdirs you list (input_mode=File), so scope the prefix, not just "
        "this flag.",
    )
    parser.add_argument("--base-model-path", default="nvidia/GR00T-N1.7-3B")
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument(
        "--modality-config-path",
        default="examples/G1Dex3/g1_dex3_modality_config.py",
        help="Custom modality config to pass to finetune.sh. Pass '' for embodiments "
        "that use GR00T's built-in config for their tag (e.g. ROBOCASA_PANDA_OMRON) -- "
        "the flag is then omitted entirely.",
    )
    parser.add_argument("--letter-box-transform", default="true")
    parser.add_argument("--max-steps", default="5")
    parser.add_argument("--save-steps", default="100")
    parser.add_argument("--global-batch-size", default="2")
    parser.add_argument("--episode-sampling-rate", default="1.0")
    parser.add_argument("--use-wandb", default="0")
    parser.add_argument("--dataloader-num-workers", default="0")
    parser.add_argument(
        "--save-total-limit",
        default="5",
        help="Checkpoints retained on the instance volume. At ~34 GB each, 5 needs ~170 GB "
        "-- lower it if disk is the constraint. Checkpoints still stream to S3 via "
        "checkpoint_s3_uri, so a low limit does not lose them.",
    )
    parser.add_argument(
        "--ds-weights-alpha",
        default="",
        help="Power-law exponent for dataset-soup sampling weights (weight = "
        "len(dataset)**alpha; per-dataset mix_ratio values are then ignored). Empty "
        "(default) leaves it unset. Only meaningful with a multi-root --dataset-subdir, "
        "and near a no-op when every dataset in the soup is the same size.",
    )

    # Style conditioning. style-dim 0 (default) trains a stock N1.7; set 3 together with
    # --modality-config-path examples/G1Dex3/g1_dex3_style_modality_config.py for the
    # [is_left, is_right, speed_norm] layout.
    parser.add_argument("--style-dim", default="0")
    parser.add_argument("--style-inject-mode", default="both", choices=["adaln", "token", "both"])
    parser.add_argument("--style-dropout-prob", default="0.1")
    parser.add_argument("--style-aux-loss-weight", default="0.1")

    args = parser.parse_args()

    if not 1 <= args.priority <= 9999:
        raise SystemExit(f"--priority must be in 1..9999, got {args.priority}")

    if args.s3_remote_sync is None:
        assert "S3_REMOTE_SYNC" in os.environ, (
            "Please specify --s3-remote-sync or set the S3_REMOTE_SYNC environment variable"
        )
        args.s3_remote_sync = os.environ["S3_REMOTE_SYNC"]

    hf_token = os.environ.get("HF_TOKEN")
    assert hf_token, (
        "HF_TOKEN env var is required so the container can download the gated "
        "nvidia/Cosmos-Reason2-2B backbone. Pre-accept the license on HuggingFace first."
    )

    if args.no_tags:
        # sagemaker:AddTags / batch:TagResource are separate IAM actions from
        # CreateTrainingJob / SubmitServiceJob, so a caller allowed to train can still be
        # denied the tag. This submits untagged to unblock testing.
        tags = {}
        print("WARNING: --no-tags set; submitting UNTAGGED (breaks cost allocation).")
    else:
        tags = {
            "tri.project": args.tri_project,
            "tri.owner.email": args.tri_owner_email,
        }
        missing_tags = [key for key, value in tags.items() if not value]
        if missing_tags:
            raise SystemExit(
                f"Empty required tag(s): {missing_tags}. Set them via --tri-project / "
                "--tri-owner-email or the TRI_PROJECT / TRI_OWNER_EMAIL env vars."
            )
        print(f"Tags: {tags}")

    if args.submit_mode == "queue" and not args.local and not args.queue_name:
        raise SystemExit(
            "queue mode needs --queue-name (or BATCH_QUEUE_NAME). Discover it with:\n"
            f"  aws batch describe-job-queues --region {args.region} "
            f"--profile {args.profile} \\\n"
            "    --query 'jobQueues[].[jobQueueName,state,jobQueueType]' --output table"
        )

    region = args.region
    if args.image:
        global IMAGE
        IMAGE = args.image
    image = (
        get_image(
            args.base_image, region=region, profile=args.ecr_profile or args.profile
        )
        if args.build_image
        else IMAGE
    )
    if "CHANGE-ME" in image:
        raise SystemExit(
            "Set the IMAGE constant to your ECR image URI, or pass --build-image to build it."
        )
    if "CHANGE-ME" in get_sagemaker_role_arn(region, args.role_arn):
        raise SystemExit(f"Set roles['{region}'] to your SageMaker execution role ARN before submitting.")
    # Queue mode serializes the estimator config verbatim, so a falsy volume_size reaches
    # SageMaker as VolumeSizeInGB: 0 and the job fails validation seconds after submit --
    # long after this process has exited reporting success. Catch it here instead.
    if not args.local and not args.volume_size:
        raise SystemExit(
            f"--volume-size must be >= 1 GB (got {args.volume_size!r}). A null/0 value is "
            "rejected by SageMaker with 'Invalid VolumeSizeInGB: 0 GB'."
        )

    if len(args.dataset_subdir) > HYPERPARAM_VALUE_MAX_CHARS:
        n_roots = len([part for part in args.dataset_subdir.split(":") if part.strip()])
        raise SystemExit(
            f"--dataset-subdir is {len(args.dataset_subdir)} chars ({n_roots} roots), over "
            f"SageMaker's {HYPERPARAM_VALUE_MAX_CHARS}-char limit per hyperparameter value. "
            f"Write the roots one-per-line to a manifest, upload it under --s3-dataset, and "
            f"pass --dataset-subdir '@<manifest>':\n"
            f"  printf '%s\\n' ${{SOUP//:/ }} > soup.txt\n"
            f"  aws s3 cp soup.txt {args.s3_dataset.rstrip('/')}/soup.txt\n"
            f"  ... --dataset-subdir '@soup.txt'"
        )

    check_storage_budget(
        instance_type=args.instance_type,
        volume_size=args.volume_size,
        dataset_size_gb=args.dataset_size_gb,
        save_total_limit=args.save_total_limit,
        local=args.local,
    )

    if args.local:
        # Local mode runs the container via local docker. LocalSession (not the
        # cloud Session) is what triggers that path; local_code=True mounts the
        # source_dir directly instead of uploading it to S3.
        boto_sess = boto3.session.Session(profile_name=args.profile, region_name=region)
        sagemaker_session = sagemaker.LocalSession(boto_session=boto_sess)
        sagemaker_session.config = {"local": {"local_code": True}}
    else:
        sagemaker_session = create_session(args.profile, region)
    role = get_sagemaker_role_arn(region, args.role_arn)
    print(f"SageMaker Execution Role: {role}")
    print(f"Training image: {image}")

    base_job_name = f"{args.user.replace('.', '-')}-{NAME}"
    job_name = get_job_name(base_job_name)
    # rstrip the trailing slash: S3_REMOTE_SYNC often ends in '/', and without this
    # the f-string yields a doubled slash (s3://bucket//sagemaker/...), which S3
    # preserves as a literal empty key segment -- artifacts then land under a path
    # that doesn't match the clean one you'd eyeball in the console.
    output_root = f"{args.s3_remote_sync.rstrip('/')}/sagemaker/{args.user}/{NAME}/"
    output_s3 = os.path.join(output_root, job_name)
    # The source tarball is uploaded by the *submitting* credentials, not the execution
    # role, so it may need a different bucket than the outputs. See --code-location.
    if args.code_location:
        code_location = os.path.join(
            f"{args.code_location.rstrip('/')}/sagemaker/{args.user}/{NAME}/", job_name
        )
    else:
        code_location = output_s3

    hyperparameters = {
        "base-model-path": args.base_model_path,
        "embodiment-tag": args.embodiment_tag,
        "letter-box-transform": args.letter_box_transform,
        "dataset-subdir": args.dataset_subdir,
        "max-steps": args.max_steps,
        "save-steps": args.save_steps,
        "global-batch-size": args.global_batch_size,
        "episode-sampling-rate": args.episode_sampling_rate,
        "use-wandb": args.use_wandb,
        "dataloader-num-workers": args.dataloader_num_workers,
        "save-total-limit": args.save_total_limit,
        "style-dim": args.style_dim,
        # NOTE: ds-weights-alpha is added below only when set -- see the comment there.
        "style-inject-mode": args.style_inject_mode,
        "style-dropout-prob": args.style_dropout_prob,
        "style-aux-loss-weight": args.style_aux_loss_weight,
    }
    # Omit rather than pass "" -- SageMaker renders hyperparameters as `--key value`
    # CLI pairs, and an empty value is brittle to quote through Batch's serialized
    # payload. The entry point's own defaults already mean "unset" for both of these
    # (embodiments other than G1-Dex3 use the built-in modality config, so an empty
    # --modality-config-path is a normal, expected case).
    if str(args.modality_config_path or "").strip():
        hyperparameters["modality-config-path"] = args.modality_config_path.strip()
    if str(args.ds_weights_alpha).strip():
        hyperparameters["ds-weights-alpha"] = str(args.ds_weights_alpha).strip()

    # Secrets/config forwarded into the container. HF_TOKEN is required (gated
    # backbone); WANDB_API_KEY is forwarded only if set locally -- without it,
    # --use-wandb 1 would stall/fail at wandb.init on the training instance.
    container_env = {
        "HF_TOKEN": hf_token,
        "SM_USE_RESERVED_CAPACITY": "1",
        "NCCL_DEBUG": "INFO",
    }
    wandb_key = os.environ.get("WANDB_API_KEY")
    if wandb_key:
        container_env["WANDB_API_KEY"] = wandb_key
    elif args.use_wandb not in ("0", "false", "False", ""):
        print(
            "WARNING: --use-wandb is on but WANDB_API_KEY is not set in your shell; "
            "the job may stall at wandb login. Export WANDB_API_KEY or set --use-wandb 0."
        )

    estimator = PyTorch(
        entry_point="sagemaker_entry.py",
        source_dir=str(Path(__file__).parent),
        sagemaker_session=sagemaker_session,
        base_job_name=base_job_name,
        hyperparameters=hyperparameters,
        role=role,
        image_uri=image,
        instance_count=1,  # single-node; finetune.sh owns the torchrun fan-out
        instance_type="local_gpu" if args.local else INSTANCE_MAPPER[args.instance_type],
        # Always a concrete int -- None serializes to null and breaks queue mode. See --volume-size.
        volume_size=args.volume_size,
        output_path=output_s3,
        checkpoint_s3_uri=None if args.local else f"{output_s3}/checkpoint",
        checkpoint_local_path=None if args.local else "/opt/ml/checkpoints",
        code_location=code_location,
        max_run=args.max_run,
        # File (not FastFile) on cloud too: GR00T's dataset init writes stats back
        # into <dataset>/meta/ (generate_stats + the unconditional generate_rel_stats
        # dump). FastFile mounts the channel read-only, so those writes fail with
        # "OSError: [Errno 30] Read-only file system". File mode stages the dataset
        # (only ~1.2 GB here) onto the writable instance volume. See README gotchas.
        input_mode="File",
        environment=container_env,
        # Warm pools don't exist in local mode, and are a direct-fit() feature -- under a
        # Batch queue the instance lifecycle belongs to Batch, so requesting one is at best
        # ignored and at worst rejected.
        keep_alive_period_in_seconds=(
            60 if (not args.local and args.submit_mode == "fit") else None
        ),
        # Estimator tags land on the SageMaker *training job*. In queue mode the Batch
        # *service job* is a separate resource and needs its own tags -- see queue.map()
        # below, which takes them as a flat dict rather than this [{Key, Value}] shape.
        # None (not []) when untagged: an empty list still sends a Tags key.
        tags=(
            [{"Key": key, "Value": value} for key, value in tags.items()] or None
        ),
    )

    inputs = {"training": args.s3_dataset}

    # Direct submission to SageMaker, bypassing Batch. This is the only path in accounts
    # with no SAGEMAKER_TRAINING queue (e.g. 124224456861, whose queues are all ECS).
    # --local also uses fit() (SageMaker local_gpu mode).
    if args.local or args.submit_mode == "fit":
        print(f"Submitting SageMaker training job directly (estimator.fit): {job_name}")
        estimator.fit(inputs=inputs, job_name=job_name, wait=args.wait)
        if not args.wait:
            print(
                f"Submitted. Monitor in the SageMaker console (Training jobs) or:\n"
                f"  aws sagemaker describe-training-job --training-job-name {job_name} "
                f"--region {region} --query TrainingJobStatus --output text"
            )
        return

    # Queue mode (default): requires an AWS Batch SAGEMAKER_TRAINING service-environment
    # queue in us-west-2 under shared-compute. Submitting needs batch:SubmitServiceJob
    # (NOT batch:SubmitJob -- that is the classic container-job action) plus
    # batch:TagResource when passing tags.
    from sagemaker.aws_batch.training_queue import TrainingQueue as Queue

    queue = Queue(args.queue_name)
    print(f"Starting training job on queue {queue.queue_name}")
    queued_jobs = queue.map(
        estimator,
        inputs=[inputs],
        job_names=[job_name],
        priority=args.priority,
        share_identifier=args.fss_identifier,
        timeout={"attemptDurationSeconds": args.max_run},
        # Tags on the Batch service job itself. Required where a tagging policy is
        # enforced: the estimator's tags above only reach the SageMaker training job, and
        # submitting also needs batch:TagResource in the caller's identity policy.
        tags=tags or None,
    )
    print(f"Queued jobs: {queued_jobs}")


if __name__ == "__main__":
    main()
