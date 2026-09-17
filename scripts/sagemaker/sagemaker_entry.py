#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""In-container entry point for running GR00T finetuning as a SageMaker training job.

SageMaker's ``sagemaker-training`` toolkit invokes this script (via the
``SAGEMAKER_PROGRAM`` env var baked into the image) as::

    python sagemaker_entry.py --key value --key value ...

where every hyperparameter passed to the estimator arrives as a ``--key value``
CLI pair (SageMaker serializes all hyperparameter values to strings).

This script does not train directly -- it translates SageMaker's conventions
(S3 input channels mounted under ``/opt/ml/input/data/<channel>``, artifacts
written to ``/opt/ml/checkpoints``, GPU count in ``SM_NUM_GPUS``) into the exact
env vars + CLI flags that the existing, tested ``examples/finetune.sh`` expects,
then execs it. ``finetune.sh`` owns the single-node ``torchrun`` fan-out, so the
estimator must NOT enable ``distribution={"torch_distributed": ...}``.
"""

import argparse
import os
import subprocess
import sys


def _str2bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # --- passthrough to finetune.sh CLI flags ---
    parser.add_argument("--base-model-path", default="nvidia/GR00T-N1.7-3B")
    parser.add_argument("--embodiment-tag", default="NEW_EMBODIMENT")
    parser.add_argument("--modality-config-path", default=None)
    parser.add_argument(
        "--letter-box-transform",
        default="false",
        help="Truthy string (true/1/yes) adds --letter-box-transform to finetune.sh",
    )
    parser.add_argument(
        "--dataset-subdir",
        default="",
        help="Optional path(s) under the mounted training channel that hold the "
        "LeRobot dataset root(s) (leave empty if the channel root IS the dataset). "
        "Accepts an os.pathsep-separated list to train on a dataset soup, e.g. "
        "'TaskA/lerobot:TaskB/lerobot'; each entry is joined against the channel "
        "root and the result is passed through to finetune.sh --dataset-path, "
        "which launch_finetune.py splits on os.pathsep again. For a big soup use the "
        "manifest form '@soup.txt' (one root per line, '#' comments allowed) -- "
        "SageMaker caps each hyperparameter VALUE at 2500 chars, which a few dozen "
        "paths already blow past. The manifest itself is resolved under the channel "
        "root, so it travels with the data in S3.",
    )
    # --- mapped to finetune.sh env vars ---
    parser.add_argument("--max-steps", default="10000")
    parser.add_argument("--save-steps", default="1000")
    parser.add_argument("--global-batch-size", default="32")
    parser.add_argument("--episode-sampling-rate", default="0.1")
    parser.add_argument("--use-wandb", default="0")
    parser.add_argument("--dataloader-num-workers", default="4")
    parser.add_argument("--save-total-limit", default="5")
    parser.add_argument(
        "--ds-weights-alpha",
        default="",
        help="Power-law exponent for dataset-soup sampling weights (len(ds)**alpha). "
        "Empty string means unset, which leaves per-dataset mix_ratio values in effect. "
        "Only meaningful with a multi-dataset --dataset-subdir.",
    )
    # Style conditioning; forwarded to finetune.sh as env vars. style-dim 0 is a no-op.
    parser.add_argument("--style-dim", default="0")
    parser.add_argument("--style-inject-mode", default="both")
    parser.add_argument("--style-dropout-prob", default="0.1")
    parser.add_argument("--style-aux-loss-weight", default="0.1")
    # argparse would otherwise choke on any hyperparameter we didn't declare;
    # keep unknown ones so new knobs don't require editing this file.
    args, unknown = parser.parse_known_args()
    args.extra = unknown
    return args


def read_soup_manifest(manifest: str, channel_root: str) -> list[str]:
    """Read a newline-separated list of LeRobot roots from a manifest file.

    Looked up under the channel root first (the normal case: the manifest is uploaded
    to S3 next to the datasets, so it arrives with them), then as an absolute
    in-container path (a manifest baked into the image or written by a local dry-run).
    """
    candidates = [os.path.join(channel_root, manifest), manifest]
    for path in candidates:
        if os.path.isfile(path):
            with open(path) as handle:
                lines = [line.split("#", 1)[0].strip() for line in handle]
            entries = [line for line in lines if line]
            if not entries:
                raise RuntimeError(f"Dataset soup manifest {path} has no entries.")
            print(f"[sagemaker_entry] read {len(entries)} dataset roots from {path}", flush=True)
            return entries
    raise RuntimeError(
        f"Dataset soup manifest {manifest!r} not found. Looked at: {candidates}. Upload it "
        f"under the --s3-dataset prefix (it is then relative to the channel root) or pass an "
        f"absolute in-container path."
    )


def resolve_dataset_path(dataset_subdir: str) -> str:
    """The dataset(s) arrive via the SageMaker ``training`` input channel.

    ``dataset_subdir`` may be:

    * empty -- the channel root itself is the dataset;
    * a single LeRobot root, or an ``os.pathsep``-separated list of them (a "dataset
      soup" -- e.g. RoboCasa's ``pretrain_human300``, 300 per-task LeRobot dirs);
    * ``@<manifest>`` -- a newline-separated list of roots, read from a file resolved
      under the channel root (or an absolute in-container path). Needed for anything
      but a tiny soup, because SageMaker rejects hyperparameter values over 2500
      characters and 300 paths is ~17 KB.

    Each entry is resolved against the channel mount and the entries are re-joined
    with ``os.pathsep``, which is exactly what ``launch_finetune.py`` splits
    ``--dataset_path`` on.
    """
    channel_root = os.environ.get("SM_CHANNEL_TRAINING")
    if channel_root is None:
        raise RuntimeError(
            "SM_CHANNEL_TRAINING is not set -- pass the dataset as the 'training' "
            "input channel (inputs={'training': 's3://...'}) or set the env var for "
            "a local dry-run."
        )
    dataset_subdir = dataset_subdir.strip()
    if dataset_subdir.startswith("@"):
        subdirs = read_soup_manifest(dataset_subdir[1:].strip(), channel_root)
    else:
        subdirs = dataset_subdir.split(os.pathsep)
    subdirs = [part for part in subdirs if part.strip()]
    if not subdirs:
        return channel_root

    paths = [os.path.join(channel_root, part.strip()) for part in subdirs]
    # Fail here rather than deep inside the dataset loader: with a 300-entry soup a
    # single bad prefix otherwise surfaces as an opaque LeRobot metadata error after
    # the instance has already been paid for.
    missing = [path for path in paths if not os.path.isdir(path)]
    if missing:
        shown = "\n  ".join(missing[:10])
        raise RuntimeError(
            f"{len(missing)}/{len(paths)} dataset dir(s) under {channel_root} do not "
            f"exist. Check --dataset-subdir against the S3 layout of --s3-dataset "
            f"(the channel root is the S3 prefix itself, not its parent). First few:\n"
            f"  {shown}"
        )
    return os.pathsep.join(paths)


def num_gpus() -> str:
    if "SM_NUM_GPUS" in os.environ:
        return os.environ["SM_NUM_GPUS"]
    try:
        import torch

        return str(torch.cuda.device_count() or 1)
    except Exception:
        return "1"


def main() -> None:
    args = parse_args()

    repo_dir = os.environ.get("GR00T_REPO_DIR", "/opt/ml/code")
    # SageMaker streams /opt/ml/checkpoints to checkpoint_s3_uri during the run;
    # GR00T writes checkpoint-*/, processor/, experiment_cfg/ under output_dir.
    output_dir = os.environ.get("SM_CHECKPOINT_DIR", "/opt/ml/checkpoints")
    os.makedirs(output_dir, exist_ok=True)

    dataset_path = resolve_dataset_path(args.dataset_subdir)

    # Env vars that finetune.sh reads (defaults live in the shell script).
    env = os.environ.copy()
    env["NUM_GPUS"] = num_gpus()
    env["MAX_STEPS"] = args.max_steps
    env["SAVE_STEPS"] = args.save_steps
    env["GLOBAL_BATCH_SIZE"] = args.global_batch_size
    env["EPISODE_SAMPLING_RATE"] = args.episode_sampling_rate
    env["USE_WANDB"] = args.use_wandb
    env["DATALOADER_NUM_WORKERS"] = args.dataloader_num_workers
    env["SAVE_TOTAL_LIMIT"] = args.save_total_limit
    env["STYLE_DIM"] = args.style_dim
    env["STYLE_INJECT_MODE"] = args.style_inject_mode
    env["STYLE_DROPOUT_PROB"] = args.style_dropout_prob
    env["STYLE_AUX_LOSS_WEIGHT"] = args.style_aux_loss_weight
    # finetune.sh defaults DS_WEIGHTS_ALPHA to empty and only adds the flag when
    # non-empty, so passing "" here is the same as not setting it.
    if args.ds_weights_alpha.strip():
        env["DS_WEIGHTS_ALPHA"] = args.ds_weights_alpha.strip()
    # HF_TOKEN / HF_HOME are injected by the launcher / Dockerfile; the GR00T
    # loader threads HF_TOKEN through transformers_loading_kwargs automatically.

    cmd = [
        "bash",
        "examples/finetune.sh",
        "--base-model-path",
        args.base_model_path,
        "--dataset-path",
        dataset_path,
        "--embodiment-tag",
        args.embodiment_tag,
        "--output-dir",
        output_dir,
    ]
    if args.modality_config_path:
        cmd += ["--modality-config-path", args.modality_config_path]
    if _str2bool(args.letter_box_transform):
        cmd += ["--letter-box-transform"]
    if args.extra:
        cmd += ["--", *args.extra]

    print(f"[sagemaker_entry] repo_dir={repo_dir}", flush=True)
    # A soup can be hundreds of entries; log the count plus a sample instead of one
    # unreadable line, but keep the single-dataset output identical to before.
    dataset_entries = dataset_path.split(os.pathsep)
    if len(dataset_entries) == 1:
        print(f"[sagemaker_entry] dataset_path={dataset_path}", flush=True)
    else:
        print(f"[sagemaker_entry] dataset_path: {len(dataset_entries)} datasets", flush=True)
        for entry in dataset_entries[:5]:
            print(f"[sagemaker_entry]   {entry}", flush=True)
        if len(dataset_entries) > 5:
            print(f"[sagemaker_entry]   ... and {len(dataset_entries) - 5} more", flush=True)
    if "DS_WEIGHTS_ALPHA" in env:
        print(f"[sagemaker_entry] DS_WEIGHTS_ALPHA={env['DS_WEIGHTS_ALPHA']}", flush=True)
    print(f"[sagemaker_entry] output_dir={output_dir} NUM_GPUS={env['NUM_GPUS']}", flush=True)
    # Real capacity of /opt/ml. On instance-store-backed types (p4d/p4de/p5) SageMaker
    # mounts local NVMe instead of EBS, so this is usually far larger than the requested
    # VolumeSizeInGB. GR00T checkpoints are ~34 GB each x save_total_limit.
    subprocess.run(["df", "-h", "/opt/ml"], check=False)
    print(f"[sagemaker_entry] exec: {' '.join(cmd)}", flush=True)

    completed = subprocess.run(cmd, cwd=repo_dir, env=env)
    sys.exit(completed.returncode)


if __name__ == "__main__":
    main()
