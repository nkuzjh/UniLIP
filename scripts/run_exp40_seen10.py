#!/usr/bin/env python3
"""Plan or explicitly execute the fixed exp40 Seen10 Stage 2 arms.

The default is read-only planning. --execute is required to write snapshots or
launch a training, inference, or metrics process. No queue is launched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from csgo_datasets.inference_batching import (  # noqa: E402
    DEFAULT_TEST_GEN_BATCH_SIZE, DEFAULT_TEST_LOC_BATCH_SIZE,
    positive_batch_size, validate_execution_metadata,
)
from scripts import aggregate_csgo_benchmark_v2_metrics as aggregates  # noqa: E402
U2_EXPERIMENT = "exp40_s2_U2"
IMAGE_ONLY_U2_EXPERIMENT = "exp40_s2_U2_imageonly"
U2_EXPERIMENTS = (U2_EXPERIMENT, IMAGE_ONLY_U2_EXPERIMENT)
U5_EXPERIMENT = "exp40_s2_U5"
U4_EXPERIMENT = "exp40_s2_U4"
DECAY_EXPERIMENT = "exp40_s2_U2_decay"
FORK_STEP = 4000
FORK_PATH = f"outputs/csgo_1b/{U2_EXPERIMENT}/checkpoint-{FORK_STEP}"
U2_FAMILY = (*U2_EXPERIMENTS, U5_EXPERIMENT, U4_EXPERIMENT, DECAY_EXPERIMENT)
EXPERIMENTS = ("exp40_s2_P4", U2_EXPERIMENT, "exp40_s2_both", "exp40_1_s2_both",
               IMAGE_ONLY_U2_EXPERIMENT, U5_EXPERIMENT, U4_EXPERIMENT, DECAY_EXPERIMENT)
SOURCE = "outputs/csgo_1b/exp39/checkpoint-12000/model.safetensors"
SOURCE_STEP = 12000
SOURCE_HORIZON = 19550
MAX_STEPS = 7550
MANIFEST = json.loads((ROOT / "data/csgo_benchmark_v2/benchmark_manifest.json").read_text())
MAPS = MANIFEST["protocol"]["seen_maps"]
EXPECTED_COUNTS = {"train": 50000, "validation": 5000, "discrete_test": 20000, "continuous_frames": 12800}
SOURCE_SHAPE = (2830, 1128, ("language_model.model.", "model.llm_connector.", "model.dit.", "model.action_dit."))
LR_STAGE2 = {k: 2e-5 for k in ("learning_rate", "mm_projector_lr", "action_dit_lr", "llm_lora_lr", "llm_connector_lora_lr", "gen_dit_lora_lr", "action_dit_lora_lr", "action_io_mlp_lr")}
LR_STAGE2.update({k: 1e-4 for k in ("action_dit_projector_lr", "action_dit_connector_lr", "action_dit_norm_lr")})
LR_STAGE2_1 = {key: (3e-5 if value == 2e-5 else 1.5e-4)
               for key, value in LR_STAGE2.items()}
LEGACY_SPEC = {"source": SOURCE, "source_step": SOURCE_STEP, "max_steps": MAX_STEPS,
               "warmup_steps": 252,
               "ramp_step": 503, "save_total_limit": 2, "learning_rates": LR_STAGE2}
U2_SPEC = {**LEGACY_SPEC, "save_total_limit": None, "allow_extra_stop": True}
NEW_SPEC = {"source": "outputs/csgo_1b/exp39/checkpoint-16000/model.safetensors",
            "source_step": 16000, "max_steps": 6000,
            "warmup_steps": 200, "ramp_step": 400, "save_total_limit": 3,
            "learning_rates": LR_STAGE2_1}
EXPERIMENT_SPECS = {**dict.fromkeys(EXPERIMENTS, LEGACY_SPEC), **dict.fromkeys(U2_FAMILY, U2_SPEC),
                    "exp40_1_s2_both": NEW_SPEC}
RECIPE_OVERRIDES = {"model_name_or_path", "pi05_pytorch_weight_path", "data_dir", "benchmark_v2_asset_manifest", "seed", "training_stop_after_step"}
SCHEDULE_FIELDS = ("training_checkpoint_steps", "evaluation_steps")


def base_spec(experiment: str) -> dict:
    try:
        return EXPERIMENT_SPECS[experiment]
    except KeyError as exc:
        raise ValueError(f"Unknown experiment: {experiment}") from exc


def parse_steps(values: list, maximum: int, field: str) -> list[int]:
    if not isinstance(values, list):
        raise ValueError(f"{field} must be a list of local steps or final")
    steps = [maximum if step == "final" else step for step in values]
    if any(type(step) is not int or not 1 <= step <= maximum for step in steps):
        raise ValueError(f"{field} requires integers in 1..{maximum} or final")
    return sorted(set(steps))


def experiment_spec(experiment: str, recipe: dict | None = None) -> dict:
    """Resolve the current YAML schedule independently of training identity."""
    spec = base_spec(experiment).copy()
    if recipe is None:
        recipe = read_yaml(recipe_path(experiment))
    maximum = spec["max_steps"]
    start = FORK_STEP if experiment == DECAY_EXPERIMENT else 0
    # A fork inherits its starting checkpoint, not the parent's earlier saves.
    default_saves = [step for step in range(2000, maximum, 2000) if step >= start] + [maximum]
    saves = parse_steps(recipe.get("training_checkpoint_steps", default_saves),
                        maximum, "training_checkpoint_steps")
    # Never add a default evaluation to a deliberately shorter save list.
    defaults = [s for s in (4000, maximum) if s in saves]
    evaluations = parse_steps(recipe.get("evaluation_steps", defaults), maximum, "evaluation_steps")
    saves = sorted(set(saves).union(evaluations))
    spec["checkpoint_steps"] = tuple(saves)
    spec["evaluation_steps"] = tuple(evaluations)
    spec["first_stop"] = next((step for step in saves if step > start), None)
    if spec["save_total_limit"] is not None:
        spec["save_total_limit"] = max(len(saves), spec["save_total_limit"])
    return spec


def apply_save_policy(config: dict, spec: dict) -> dict:
    # Evaluation is a runner setting, recorded in experiment_plan.json. Keeping
    # it out of the Trainer config allows evaluating a previously saved model.
    updated = dict(config, training_checkpoint_steps=list(spec["checkpoint_steps"]))
    updated.pop("evaluation_steps", None)
    if config.get("exp40_experiment") == U2_EXPERIMENT and "training_checkpoint_allow_extra_stop" not in config:
        updated["training_checkpoint_allow_extra_stop"] = True
    return updated


def valid_stop_step(spec: dict, step: int) -> bool:
    if type(step) is not int:
        return False
    if spec.get("allow_extra_stop"):
        return 0 < step <= spec["max_steps"]
    return step in spec["checkpoint_steps"]


def path_in_repo(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def same_path(left: str | Path, right: str | Path) -> bool:
    """Compare evaluation artifact paths across symlinked output roots."""
    return path_in_repo(left).resolve() == path_in_repo(right).resolve()


def relative(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def recipe_path(experiment: str) -> Path:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment}")
    return ROOT / "csgo_configs" / f"{experiment}.yaml"


def output_dir(experiment: str) -> Path:
    return ROOT / "outputs/csgo_1b" / experiment


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def trainer_state(path: Path) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    step, horizon = state.get("global_step"), state.get("max_steps")
    if type(step) is not int or type(horizon) is not int or step <= 0 or horizon < step:
        raise ValueError(f"Invalid Trainer global_step/max_steps: {path}")
    return state


def final_checkpoint_step(experiment: str) -> int:
    """Require the managed final local checkpoint to be complete."""
    max_steps = base_spec(experiment)["max_steps"]
    out = output_dir(experiment)
    if not (out / "resolved_config.yaml").is_file() or not (out / "experiment_plan.json").is_file():
        raise ValueError(f"Final evaluation requires a managed training recipe: {out}")
    ckpt = out / f"checkpoint-{max_steps}"
    state = trainer_state(ckpt / "trainer_state.json")
    if state["global_step"] != max_steps or state["max_steps"] != max_steps or not (ckpt / "model.safetensors").is_file():
        raise ValueError(f"Final checkpoint is incomplete: {ckpt}")
    return max_steps


def resolve_config(args: argparse.Namespace, *, for_training: bool) -> dict:
    recipe = read_yaml(recipe_path(args.experiment))
    spec = experiment_spec(args.experiment, recipe)
    out = output_dir(args.experiment)
    saved = out / "resolved_config.yaml"
    if (args.resume or not for_training) and saved.is_file():
        config = read_yaml(saved)
    elif not for_training and args.execute:
        raise ValueError(f"Evaluation requires saved training recipe: {saved}")
    elif not for_training:
        config = recipe
    elif args.resume:
        raise ValueError(f"Resume requires saved training recipe: {saved}")
    else:
        config = recipe
    if config.get("exp40_experiment") != args.experiment:
        raise ValueError("Saved/source recipe belongs to another exp40 arm")
    original = copy.deepcopy(config)
    if args.asset_mode == "full":
        config["benchmark_v2_asset_manifest"] = None
    elif args.asset_mode == "minimal":
        config["benchmark_v2_asset_manifest"] = "data/csgo_benchmark_v2/minimal_dataset_report.json"
    if args.data_dir:
        config["data_dir"] = args.data_dir
    if args.model_path:
        config["model_name_or_path"] = args.model_path
    else:
        config.setdefault("model_name_or_path", "UniLIP-1B")
    if args.pi05_path:
        config["pi05_pytorch_weight_path"] = str(Path(args.pi05_path).expanduser())
    if args.resume or (not for_training and saved.is_file()):
        for key in ("benchmark_v2_asset_manifest", "data_dir", "model_name_or_path", "pi05_pytorch_weight_path"):
            if config.get(key) != original.get(key, "UniLIP-1B" if key == "model_name_or_path" else None):
                raise ValueError(f"Saved training recipe differs in {key}")
        config = original
    if for_training or not saved.is_file():
        config = apply_save_policy(config, spec)
    if for_training:
        if args.resume and args.seed != config.get("seed"):
            raise ValueError("Resume seed differs from saved training recipe")
        config["seed"] = args.seed
        config.pop("training_stop_after_step", None)
        if not args.resume and args.stop_after_step is None and spec["first_stop"] is not None:
            config["training_stop_after_step"] = spec["first_stop"]
        if args.stop_after_step is not None:
            if args.stop_after_step != 0 and not valid_stop_step(spec, args.stop_after_step):
                allowed = (f"in [0, {spec['max_steps']}]" if spec.get("allow_extra_stop")
                           else ", ".join(map(str, (0, *spec["checkpoint_steps"]))))
                raise ValueError(f"--stop-after-step must be {allowed}")
            if args.stop_after_step == 0:
                config.pop("training_stop_after_step", None)
            else:
                config["training_stop_after_step"] = args.stop_after_step
    return config


def validate_config(config: dict, *, allow_legacy_u2: bool = False) -> None:
    experiment = config.get("exp40_experiment")
    expected = read_yaml(recipe_path(experiment))
    spec = experiment_spec(experiment, expected)
    # Legacy standard U2 did not yet support saving at arbitrary pause steps.
    if (allow_legacy_u2 and experiment == U2_EXPERIMENT
            and "training_checkpoint_allow_extra_stop" not in config):
        expected.pop("training_checkpoint_allow_extra_stop", None)
        spec["allow_extra_stop"] = False
    for key in set(config) | set(expected):
        if key in SCHEDULE_FIELDS:
            continue
        if key not in RECIPE_OVERRIDES and config.get(key, object()) != expected.get(key, object()):
            raise ValueError(f"{experiment} recipe differs in fixed field {key}")
    if config.get("benchmark_v2_manifest") != "data/csgo_benchmark_v2/benchmark_manifest.json":
        raise ValueError("Benchmark manifest changed")
    observed_counts = {key: sum(MANIFEST["counts"]["seen"][name][key] for name in MAPS)
                       for key in EXPECTED_COUNTS}
    if len(MAPS) != 10 or observed_counts != EXPECTED_COUNTS:
        raise ValueError(f"Seen10 manifest counts changed: {observed_counts}")
    for key in ("train_maps", "val_maps", "test_maps"):
        if config.get(key) != MAPS:
            raise ValueError(f"{key} must contain all ten ordered Seen maps")
    if config.get("benchmark_v2_split") != "seen_train" or config.get("benchmark_v2_allow_map_subset_summary"):
        raise ValueError("Seen10 requires full-map seen_train without subset summaries")
    if config.get("csgo_loss_per_microbatch_mean") is not True:
        raise ValueError("Microbatch-mean GAS normalization required")
    if config.get("is_lora") is not True or config.get("llm_train_mode") != "lora":
        raise ValueError("LoRA architecture changed")
    if config.get("finetune_init_ckpt_path") != spec["source"] or config.get("finetune_init_strict") is not True:
        raise ValueError(f"exp40 requires strict model-only initialization from exp39@{spec['source_step']}")
    if any(config.get(k) for k in ("resume_ckpt_path", "base_init_ckpt_path", "gen_init_ckpt_path", "loc_init_ckpt_path")):
        raise ValueError("exp40 may not initialize from another checkpoint")
    if "training_checkpoint_steps" in config:
        parse_steps(config["training_checkpoint_steps"], spec["max_steps"], "training_checkpoint_steps")
    if "evaluation_steps" in config:
        parse_steps(config["evaluation_steps"], spec["max_steps"], "evaluation_steps")
    if spec.get("allow_extra_stop") and config.get("training_checkpoint_allow_extra_stop") is not True:
        raise ValueError("U2 requires saving at custom pause steps")
    if config.get("save_final_model_at_output_root") is not False:
        raise ValueError("Root model export must be disabled")
    stop = config.get("training_stop_after_step")
    if stop is not None and (type(stop) is not int or not 0 < stop <= spec["max_steps"]):
        raise ValueError("Invalid exp40 stop step")
    if experiment == DECAY_EXPERIMENT:
        if config.get("training_fork_checkpoint") != FORK_PATH:
            raise ValueError("Decay requires the standard U2 local4000 full checkpoint")
        if stop is not None and stop <= FORK_STEP:
            raise ValueError("Decay --stop-after-step must be 0 or 4001..7550")
    for key, value in spec["learning_rates"].items():
        if config.get(key) != value:
            raise ValueError(f"Stage 2 {key} changed")
    for stem in ("alpha_loc", "alpha_loc_aux", "alpha_loc_perception"):
        steps, values = config.get(stem + "_schedule_steps"), config.get(stem + "_schedule_values")
        if (steps is None) != (values is None) or steps is not None and (len(steps) != len(values) or steps != sorted(set(steps))):
            raise ValueError(f"Invalid {stem} schedule")
    if config.get("alpha_loc_loss") != 4.0:
        raise ValueError("exp40 requires alpha_loc_loss=4")
    p4 = experiment in ("exp40_s2_P4", "exp40_s2_both", "exp40_1_s2_both")
    u2 = experiment in (*U2_FAMILY, "exp40_s2_both", "exp40_1_s2_both")
    if (config.get("is_loc_perception_loss") is not p4
        or config.get("is_loc_aux_loss") is not u2
        or config.get("is_aux_loc_combined_em_unc_loss") is not u2):
        raise ValueError("exp40 arm loss flags differ")
    expected_mode = "image_only" if experiment == IMAGE_ONLY_U2_EXPERIMENT else "legacy"
    if config.get("aux_loc_gradient_mode", "legacy") != expected_mode:
        raise ValueError(f"{experiment} requires aux_loc_gradient_mode={expected_mode}")
    for enabled, stem, end in ((p4, "alpha_loc_perception", 0.05),
                               (u2, "alpha_loc_aux", 0.5 if experiment == U5_EXPERIMENT else 1.0)):
        steps = config.get(stem + "_schedule_steps")
        values = config.get(stem + "_schedule_values")
        if config.get(stem + "_loss") != 0.0:
            raise ValueError(f"{stem} initial weight must be zero")
        knots, weights = [0, spec["ramp_step"]], [0.0, end]
        if experiment == DECAY_EXPERIMENT and stem == "alpha_loc_aux":
            knots.extend([FORK_STEP, MAX_STEPS])
            weights.extend([1.0, 0.5])
        if enabled and (steps != knots or values != weights):
            raise ValueError(f"{stem} requires {knots} -> {weights}")
        if not enabled and (steps is not None or values is not None):
            raise ValueError(f"{stem} schedule must be absent when disabled")
    if p4 and config.get("loc_perception_use_attention_weight") is not False:
        raise ValueError("P4 attention must be disabled")
    tau = 0.001 if experiment == U4_EXPERIMENT else 1.0
    if u2 and (config.get("aux_loc_combined_num_samples") != 2
               or config.get("aux_loc_combined_candidate_tau") != tau):
        raise ValueError(f"{experiment} requires two candidates and tau={tau}")


def fingerprint(config: dict, runtime: dict) -> str:
    fixed = copy.deepcopy(config)
    fixed.pop("training_stop_after_step", None)
    return hashlib.sha256(json.dumps({"config": fixed, "runtime": runtime}, sort_keys=True).encode()).hexdigest()


def matches_saved_plan(out: Path, plan: dict, identity: str, spec: dict) -> bool:
    """Verify the original signature before applying any YAML schedule changes."""
    if plan.get("experiment") != out.name:
        return False
    saved = read_yaml(out / "resolved_config.yaml")
    runtime = plan.get("runtime", {})
    prior_steps = saved.get("training_checkpoint_steps")
    if (saved.get("exp40_experiment") != out.name or not isinstance(prior_steps, list)
            or runtime.get("checkpoint_steps") != prior_steps or "save_total_limit" not in runtime
            or fingerprint(saved, runtime) != plan.get("fingerprint")):
        return False
    if plan["fingerprint"] == identity:
        return True
    validate_config(saved, allow_legacy_u2=True)
    upgraded = apply_save_policy(saved, spec)
    upgraded_runtime = dict(runtime, checkpoint_steps=upgraded["training_checkpoint_steps"],
                            save_total_limit=spec["save_total_limit"])
    return fingerprint(upgraded, upgraded_runtime) == identity


def latest_checkpoint(out: Path) -> Path | None:
    choices = [(int(p.name[11:]), p) for p in out.glob("checkpoint-*") if p.is_dir() and p.name[11:].isdigit()]
    return max(choices)[1] if choices else None


def valid_source_record(record: object, experiment: str) -> bool:
    spec = base_spec(experiment)
    return (isinstance(record, dict)
            and record.get("path") == spec["source"] and record.get("step") == spec["source_step"]
            and isinstance(record.get("sha256"), str)
            and len(record["sha256"]) == 64
            and all(c in "0123456789abcdef" for c in record["sha256"]))


def check_sibling_source(experiment: str, source_record: dict) -> None:
    spec = base_spec(experiment)
    for sibling in EXPERIMENTS:
        if sibling == experiment or base_spec(sibling)["source"] != spec["source"]:
            continue
        sibling_plan = output_dir(sibling) / "experiment_plan.json"
        if sibling_plan.is_file():
            plan = json.loads(sibling_plan.read_text(encoding="utf-8"))
            peer = plan.get("source_checkpoint")
            if (plan.get("experiment") != sibling or not valid_source_record(peer, sibling)
                or peer["sha256"] != source_record["sha256"]):
                raise ValueError(f"exp40 sibling {sibling} uses a different source")


def check_resume(out: Path, identity: str, resume: bool, spec: dict) -> tuple[Path | None, dict | None]:
    plan_path = out / "experiment_plan.json"
    present_steps = {int(p.name[11:]) for p in out.glob("checkpoint-*")
                     if p.is_dir() and p.name[11:].isdigit()}
    if any(not 0 < step <= spec["max_steps"] for step in present_steps):
        raise ValueError(f"Unexpected exp40 checkpoint steps: {sorted(present_steps)}")
    # Completing a schedule without saving final still leaves Trainer state.
    root_state = out / "trainer_state.json"
    if root_state.is_file() and trainer_state(root_state)["global_step"] == spec["max_steps"]:
        raise ValueError("Experiment already reached its final training step")
    if (out / "model.safetensors").exists():
        raise ValueError("Unexpected exp40 root model export")
    checkpoint = latest_checkpoint(out)
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else None
    matches_plan = plan is not None and matches_saved_plan(out, plan, identity, spec)
    if not resume:
        if checkpoint or (out / "model.safetensors").exists():
            raise ValueError(f"Existing run at {out}; use --resume")
        if plan is not None and not matches_plan:
            raise ValueError("Previous plan has another recipe")
        return None, None
    if checkpoint is None or plan is None:
        raise ValueError("--resume requires a managed full checkpoint")
    if not matches_plan:
        raise ValueError("Resume recipe or runtime changed")
    if not spec.get("allow_extra_stop"):
        # Preserve checkpoints created under an earlier YAML schedule. Reject
        # unrelated directories never listed by this managed run.
        known = set(plan["runtime"]["checkpoint_steps"]) | set(plan.get("prior_checkpoint_steps", []))
        if not present_steps <= known:
            raise ValueError(f"Unexpected exp40 checkpoint steps: {sorted(present_steps - known)}")
    for filename in ("trainer_state.json", "training_args.bin", "model.safetensors"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"Incomplete resume checkpoint: missing {filename}")
    state = trainer_state(checkpoint / "trainer_state.json")
    if state["global_step"] != int(checkpoint.name[11:]):
        raise ValueError("Resume checkpoint directory and Trainer step differ")
    if state["max_steps"] != spec["max_steps"]:
        raise ValueError("Resume checkpoint has wrong exp40 horizon")
    world_size = plan.get("runtime", {}).get("world_size")
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("Resume plan has invalid world size")
    rng_names = (["rng_state.pth"] if world_size == 1 else
                 [f"rng_state_{rank}.pth" for rank in range(world_size)])
    if any(not (checkpoint / name).is_file() for name in rng_names):
        raise ValueError(f"Resume checkpoint lacks rank RNG state: {rng_names}")
    if not (checkpoint / "scheduler.pt").is_file() or not ((checkpoint / "optimizer.pt").is_file() or list(checkpoint.glob("global_step*/*optim_states.pt"))):
        raise ValueError("Resume checkpoint lacks optimizer/scheduler state")
    if plan.get("experiment") != out.name:
        raise ValueError("Resume plan experiment identity changed")
    source = plan.get("source_checkpoint")
    if not valid_source_record(source, out.name):
        raise ValueError("Resume plan lacks pinned source provenance")
    if out.name == DECAY_EXPERIMENT:
        validate_fork_record(plan)
        if min(present_steps) < FORK_STEP:
            raise ValueError("Unexpected checkpoint before U2 fork")
        check_decay_state(checkpoint, plan["runtime"])
    check_sibling_source(out.name, source)
    return checkpoint, plan


def training_plan(args: argparse.Namespace, config: dict) -> tuple[list[list[str]], dict, Path]:
    spec = experiment_spec(args.experiment)
    if config.get("training_checkpoint_steps") != list(spec["checkpoint_steps"]):
        raise ValueError("Checkpoint schedule changed during planning; rerun the command")
    devices = args.cuda_devices.split(",")
    if not all(d.strip() for d in devices) or len(set(devices)) != len(devices):
        raise ValueError("--cuda-devices must list distinct devices")
    micro = args.micro_batch if args.micro_batch is not None else 4
    if micro <= 0 or 128 % (len(devices) * micro):
        raise ValueError("GPU count × micro batch must divide source batch 128")
    gas = 128 // (len(devices) * micro)
    out = output_dir(args.experiment)
    if args.resume and spec["save_total_limit"] is not None:
        # A shorter replacement schedule must not rotate previously saved weights.
        existing = {int(p.name[11:]) for p in out.glob("checkpoint-*")
                    if p.is_dir() and p.name[11:].isdigit()}
        spec["save_total_limit"] = max(spec["save_total_limit"], len(existing.union(spec["checkpoint_steps"])))
    runtime = dict(epochs=50, source_batch=128, world_size=len(devices), micro_batch=micro,
                   gradient_accumulation_steps=gas, seed=args.seed, checkpoint_steps=list(spec["checkpoint_steps"]),
                   save_total_limit=spec["save_total_limit"], report_to=args.report_to, max_steps=spec["max_steps"],
                   warmup_steps=spec["warmup_steps"], warmup_ratio=0.0,
                   optimizer="adamw_torch", adam_beta1=0.9, adam_beta2=0.999,
                   adam_epsilon=1e-8, weight_decay=0.0, max_grad_norm=1.0)
    identity = fingerprint(config, runtime)
    checkpoint, previous = check_resume(out, identity, args.resume, spec)
    if checkpoint:
        state = trainer_state(checkpoint / "trainer_state.json")
        if state["max_steps"] != spec["max_steps"]:
            raise ValueError("Resume checkpoint has wrong exp40 horizon")
        stop = config.get("training_stop_after_step")
        if stop is not None and state["global_step"] >= stop:
            raise ValueError("Checkpoint has reached requested stop")
        if state["global_step"] == spec["max_steps"]:
            raise ValueError("Experiment already reached final checkpoint")
    save_limit = spec["save_total_limit"]
    save_limit_args = ["--save_total_limit", str(save_limit)] if save_limit is not None else []
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={len(devices)}",
           f"--master_port={args.master_port}", "train_csgo.py", "--csgo_config", relative(out / "resolved_config.yaml"),
           "--deepspeed", "deepspeed_scripts/zero0.json", "--model_name_or_path", config["model_name_or_path"],
           "--unilip_factor", "10.6", "--mllm_hf_path", config["mllm_hf_path"], "--version", "internvl",
           "--data_type", "mix", "--csgo_image_folder", config["data_dir"], "--output_dir", relative(out),
           "--num_train_epochs", "50", "--max_steps", str(spec["max_steps"]), "--warmup_steps", str(spec["warmup_steps"]),
           "--per_device_train_batch_size", str(micro), "--per_device_eval_batch_size", "1",
           "--gradient_accumulation_steps", str(gas), "--eval_strategy", "no", "--save_strategy", "no",
           *save_limit_args, "--save_only_model", "False", "--seed", str(args.seed),
           "--learning_rate", str(config["learning_rate"]), "--weight_decay", "0", "--warmup_ratio", "0",
           "--lr_scheduler_type", config["lr_scheduler_type"], "--model_max_length", "1024", "--logging_steps", "10",
           "--dataloader_num_workers", "4", "--n_query", "256", "--n_und_query", "0", "--report_to", args.report_to,
           "--lora_r", str(config["lora_r"]), "--lora_alpha", str(config["lora_alpha"]),
           "--optim", "adamw_torch", "--adam_beta1", "0.9", "--adam_beta2", "0.999", "--adam_epsilon", "1e-8", "--max_grad_norm", "1.0"]
    for key, value in dict(mm_use_im_start_end=False, mm_use_im_patch_token=False, bf16=True, tf32=True,
                           gradient_checkpointing=True, lazy_preprocess=True, fix_vit=config["fix_vit"],
                           fix_llm=config["fix_llm"], fix_connect=config["fix_connect"], fix_dit=config["fix_dit"]).items():
        cmd.extend(["--" + key, str(value)])
    eval_steps = list(spec["evaluation_steps"])
    metadata = dict(experiment=args.experiment, fingerprint=identity, runtime=runtime, command=cmd,
                    resume_checkpoint=relative(checkpoint) if checkpoint else None,
                    source_checkpoint=previous.get("source_checkpoint") if previous else None,
                    evaluation_steps={"validation": eval_steps, "test": eval_steps},
                    cumulative_steps={str(step): spec["source_step"] + step for step in spec["checkpoint_steps"]},
                    dataset_counts=dict(EXPECTED_COUNTS))
    if previous and not spec.get("allow_extra_stop"):
        prior = set(previous["runtime"]["checkpoint_steps"]) | set(previous.get("prior_checkpoint_steps", []))
        retained = [step for step in prior - set(spec["checkpoint_steps"])
                    if (out / f"checkpoint-{step}").is_dir()]
        if retained:
            metadata["prior_checkpoint_steps"] = sorted(retained)
    if args.experiment == DECAY_EXPERIMENT:
        if previous:
            metadata["fork_checkpoint"] = previous["fork_checkpoint"]
        else:
            metadata["resume_checkpoint"] = relative(out / f"checkpoint-{FORK_STEP}")
    return [cmd], metadata, out


def tensor_header(path: Path) -> dict:
    from safetensors import safe_open
    total, lora_count, required = SOURCE_SHAPE
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        count = sum("lora_" in key for key in keys)
        if (len(keys), count) != (total, lora_count):
            raise ValueError(f"Source tensor/LoRA count differs from strict architecture: {len(keys)}/{count}")
        if any(not any(k.startswith(prefix) and "lora_" in k for k in keys) for prefix in required):
            raise ValueError("Source lacks required LoRA modules")
        for key in keys:
            rank = 16 if key.startswith("model.llm_connector.") else 32
            if ".lora_A." in key and handle.get_slice(key).get_shape()[0] != rank:
                raise ValueError(f"Source LoRA A rank differs from {rank}: {key}")
            if ".lora_B." in key and handle.get_slice(key).get_shape()[-1] != rank:
                raise ValueError(f"Source LoRA B rank differs from {rank}: {key}")
        for key in ("language_model.lm_head.weight", "model.action_dit_norm.weight", "model.action_dit_connector.0.bias", "model.action_dit_projector.0.bias", "multi_modal_projector.0.bias"):
            if key not in keys:
                raise ValueError(f"Source model lacks {key}")
        if any(not handle.get_slice(k).get_shape() for k in keys):
            raise ValueError("Source contains scalar/empty tensor header")
    return {"tensor_count": len(keys), "lora_tensor_count": count,
            "lora_ranks": {"llm_connector": 16, "other_active_adapters": 32},
            "shape_validation": "header counts/modules/LoRA rank; model loader enforces every key and shape with finetune_init_strict"}


def preflight_stage2_source(config: dict) -> dict:
    """Pin the selected managed exp39 model without requiring Stage 1 completion."""
    spec = base_spec(config["exp40_experiment"])
    source_path, source_step = spec["source"], spec["source_step"]
    if config.get("finetune_init_ckpt_path") != source_path:
        raise ValueError(f"exp40 source must be exp39@{source_step}")
    source = path_in_repo(source_path)
    checkpoint = source.parent
    if not source.is_file():
        raise ValueError(f"Missing exp39@{source_step} model: {source}")
    state = trainer_state(checkpoint / "trainer_state.json")
    if state["global_step"] != source_step or state["max_steps"] != SOURCE_HORIZON:
        raise ValueError(f"exp39 source must be global_step={source_step}/max_steps={SOURCE_HORIZON}")
    source_out = output_dir("exp39")
    source_recipe = read_yaml(source_out / "resolved_config.yaml")
    source_plan = json.loads((source_out / "experiment_plan.json").read_text(encoding="utf-8"))
    if source_recipe.get("exp37_experiment") != "exp39" or source_plan.get("experiment") != "exp39":
        raise ValueError("Source is not a managed exp39 run")
    expected_source = read_yaml(ROOT / "csgo_configs/exp39.yaml")
    for key in set(source_recipe) | set(expected_source):
        if key not in RECIPE_OVERRIDES and source_recipe.get(key, object()) != expected_source.get(key, object()):
            raise ValueError(f"Source exp39 fixed recipe differs in {key}")
    if source_plan.get("fingerprint") != fingerprint(source_recipe, source_plan.get("runtime", {})):
        raise ValueError("Source exp39 plan fingerprint changed")
    source_runtime = source_plan.get("runtime", {})
    if (source_runtime.get("epochs") != 50 or source_runtime.get("source_batch") != 128
        or source_runtime.get("checkpoint_steps") != [12000, 16000, 19550]
        or source_runtime.get("save_total_limit") != 3
        or source_runtime.get("max_steps") != SOURCE_HORIZON
        or source_runtime.get("warmup_ratio") != 0.003
        or source_runtime.get("warmup_steps") is not None
        or source_plan.get("source_checkpoint") is not None):
        raise ValueError("Source exp39 training runtime differs")
    if source_recipe.get("alpha_loc_loss") != 4.0 or config.get("alpha_loc_loss") != 4.0:
        raise ValueError("exp39 and exp40 require alpha_loc_loss=4.0")
    for key in ("benchmark_v2_manifest", "benchmark_v2_split", "train_maps", "val_maps", "test_maps",
                "is_multi_task", "is_multi_task_balanced", "task_mix_ratio",
                "is_lora", "llm_train_mode", "lora_r", "lora_alpha", "lora_dropout",
                "enable_language_model_lora", "enable_gen_head_lora", "enable_loc_head_lora",
                "fix_vit", "fix_llm", "fix_connect", "fix_dit", "is_action_dit_projector", "use_pi05_action_dit"):
        if source_recipe.get(key) != config.get(key):
            raise ValueError(f"Source exp39 recipe differs in {key}")
    # Source and destination may use different minimal/full asset layouts.
    header = tensor_header(source)
    result = {"path": source_path, "sha256": digest_file(source), "size_bytes": source.stat().st_size,
              "step": source_step, "source_max_steps": SOURCE_HORIZON,
              "state_path": relative(checkpoint / "trainer_state.json"),
              "source_recipe": relative(source_out / "resolved_config.yaml"),
              "source_plan": relative(source_out / "experiment_plan.json"), **header}
    check_sibling_source(config["exp40_experiment"], result)
    return result


def check_decay_state(checkpoint: Path, runtime: dict) -> None:
    """A branch needs every BF16 ZeRO-0 rank, not just exported weights."""
    step = int(checkpoint.name.removeprefix("checkpoint-"))
    state = trainer_state(checkpoint / "trainer_state.json")
    batch = json.loads((checkpoint / "unilip_resume_batch.json").read_text())
    world, micro = runtime["world_size"], runtime["micro_batch"]
    if (state["global_step"] != step or state["max_steps"] != MAX_STEPS
            or state.get("train_batch_size") != micro
            or batch.get("world_size") != world or batch.get("per_device_train_batch_size") != micro
            or batch.get("gradient_accumulation_steps") != runtime["gradient_accumulation_steps"]
            or batch.get("effective_batch_size") != runtime["source_batch"]):
        raise ValueError(f"U2 fork Trainer step/horizon or batch layout mismatch: {checkpoint}")
    tag = f"global_step{step}"
    if (checkpoint / "latest").read_text().strip() != tag:
        raise ValueError(f"Unexpected DeepSpeed tag at {checkpoint}")
    files = ["training_args.bin", "model.safetensors", "scheduler.pt", "config.json",
             f"{tag}/mp_rank_00_model_states.pt"]
    for rank in range(world):
        files.append(f"rng_state_{rank}.pth" if world > 1 else "rng_state.pth")
        files.append(f"{tag}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
    for filename in files:
        path = checkpoint / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete U2 fork checkpoint: {path}")


def preflight_u2_fork(config: dict, runtime: dict) -> tuple[dict, dict]:
    """Check the exact local4000 parent, even when standard U2 already has a final."""
    parent = output_dir(U2_EXPERIMENT)
    saved = read_yaml(parent / "resolved_config.yaml")
    plan = json.loads((parent / "experiment_plan.json").read_text())
    if saved.get("exp40_experiment") != U2_EXPERIMENT or plan.get("experiment") != U2_EXPERIMENT:
        raise ValueError("Decay must branch from standard U2")
    validate_config(saved, allow_legacy_u2=True)
    original = plan["runtime"]
    if plan["fingerprint"] != fingerprint(saved, original):
        raise ValueError("U2 parent fingerprint mismatch")
    for key in ("world_size", "micro_batch", "gradient_accumulation_steps", "source_batch",
                "seed", "max_steps", "warmup_steps", "warmup_ratio", "optimizer",
                "adam_beta1", "adam_beta2", "adam_epsilon", "weight_decay", "max_grad_norm"):
        if original.get(key) != runtime[key]:
            raise ValueError(f"U2 fork must keep parent {key}={original.get(key)}")
    for key in ("seed", "benchmark_v2_asset_manifest", "data_dir"):
        if saved.get(key) != config.get(key):
            raise ValueError(f"U2 fork must preserve {key}")
    source = plan.get("source_checkpoint")
    if not valid_source_record(source, U2_EXPERIMENT):
        raise ValueError("U2 parent lacks pinned exp39@12000 provenance")
    check_sibling_source(DECAY_EXPERIMENT, source)
    checkpoint = parent / f"checkpoint-{FORK_STEP}"
    check_decay_state(checkpoint, runtime)
    model = json.loads((checkpoint / "config.json").read_text())
    for key in ("alpha_loc_loss", "is_loc_aux_loss", "is_aux_loc_combined_em_unc_loss",
                "is_loc_perception_loss", "alpha_loc_aux_schedule_steps",
                "alpha_loc_aux_schedule_values", "aux_loc_combined_candidate_tau", "finetune_init_ckpt_path"):
        if model.get(key) != saved[key]:
            raise ValueError(f"U2 fork checkpoint config differs in {key}")
    if model.get("aux_loc_gradient_mode", "legacy") != "legacy":
        raise ValueError("Decay requires the legacy U2 gradient path")
    weights = checkpoint / "model.safetensors"
    tensor_header(weights)
    return source, {"experiment": U2_EXPERIMENT, "path": relative(checkpoint), "step": FORK_STEP,
                    "cumulative_step": SOURCE_STEP + FORK_STEP, "sha256": digest_file(weights),
                    "parent_fingerprint": plan["fingerprint"]}


def validate_fork_record(plan: dict) -> None:
    fork = plan.get("fork_checkpoint")
    if (not isinstance(fork, dict) or fork.get("experiment") != U2_EXPERIMENT
            or fork.get("step") != FORK_STEP or fork.get("path") != FORK_PATH
            or fork.get("cumulative_step") != SOURCE_STEP + FORK_STEP
            or any(not isinstance(fork.get(key), str) or len(fork[key]) != 64
                   for key in ("sha256", "parent_fingerprint"))):
        raise ValueError("Missing or invalid standard U2@4000 fork provenance")


def stage_u2_fork(out: Path, plan: dict) -> None:
    """Publish a private checkpoint atomically; Trainer may rewrite its state."""
    validate_fork_record(plan)
    source = path_in_repo(plan["fork_checkpoint"]["path"])
    target = out / source.name
    if target.exists() or latest_checkpoint(out) is not None:
        raise ValueError("Decay checkpoint already present; use --resume")
    with tempfile.TemporaryDirectory(dir=out, prefix=".u2-fork-") as temp:
        staged = Path(temp) / source.name
        shutil.copytree(source, staged)
        check_decay_state(staged, plan["runtime"])
        if digest_file(staged / "model.safetensors") != plan["fork_checkpoint"]["sha256"]:
            raise ValueError("Copied U2 fork weights differ from the source")
        staged.rename(target)


def ground_truth_dir(config: dict, map_name: str) -> str:
    report_name = config.get("benchmark_v2_asset_manifest")
    if not report_name:
        return str(Path(config["data_dir"]) / map_name / "imgs")
    report_path = path_in_repo(report_name)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "verified" or report.get("images", {}).get("status") != "verified":
        raise ValueError(f"Minimal asset report is not verified: {report_path}")
    target = Path(report["images"]["target_template"].format(map=map_name, file_frame="__frame__"))
    if target.is_absolute() or ".." in target.parts:
        raise ValueError("Minimal asset target escapes bundle")
    return relative(report_path.parent / target.parent)


def selected_evaluation_tasks(args: argparse.Namespace) -> tuple[bool, tuple[str, ...]]:
    """Return the active localization route and selected generation kinds."""
    if args.task == "gen_continuous" and args.split != "test":
        raise ValueError("Continuous generation requires --split test")
    loc = args.task in ("all", "localization", "loc")
    if args.task in ("localization", "loc"):
        kinds = ()
    elif args.task == "gen_continuous":
        kinds = ("continuous",)
    elif args.task == "gen":
        kinds = ("discrete",)
    else:
        kinds = ("discrete",) if args.split == "validation" else ("discrete", "continuous")
    return loc, kinds


def evaluation_snapshots(args: argparse.Namespace, legacy_path: Path, config: dict) -> dict[Path, dict]:
    """Keep each task and batch size bound to its own inference config."""
    target = legacy_path.parent.relative_to(ROOT / "outputs_eval/benchmark_v2")
    loc, kinds = selected_evaluation_tasks(args)
    snapshots: dict[Path, dict] = {}
    if loc:
        suffix = [] if args.test_loc_batch_size == 1 else [f"infer_bs{args.test_loc_batch_size}"]
        path = ROOT / "outputs_loc/benchmark_v2" / target.joinpath(*suffix) / "evaluation_config.yaml"
        value = copy.deepcopy(config)
        value["test_loc_batch_size"] = args.test_loc_batch_size
        snapshots[path] = value
    for kind in kinds:
        suffix = [] if args.test_gen_batch_size == 1 else [f"infer_bs{args.test_gen_batch_size}"]
        path = ROOT / "outputs_eval/benchmark_v2" / target.joinpath(*suffix) / kind / "evaluation_config.yaml"
        value = copy.deepcopy(config)
        if kind == "continuous":
            value["benchmark_v2_split"] = "seen_continuous"
        value["test_gen_batch_size"] = args.test_gen_batch_size
        snapshots[path] = value
    return snapshots


def validate_batched_localization_summary(config_path: Path, config: dict,
                                          manifest: dict, split: str, seed: int) -> None:
    """Require the completed localization result before treating batched metrics as ready."""
    output = config_path.parent
    summary_path = output / "benchmark_csgo_v2_loc.json"
    if not summary_path.is_file():
        raise ValueError(f"Missing localization summary: {relative(summary_path)}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    aggregates._validate_localization_summary(summary, path=summary_path)
    expected_count = EXPECTED_COUNTS["validation"] if split == "validation" else EXPECTED_COUNTS["discrete_test"]
    expected = {"split": config["benchmark_v2_split"], "maps": MAPS,
                "sample_count": expected_count, "seed": seed, "kind": "localization"}
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Localization summary split/maps/count/seed differs: {relative(summary_path)}")
    if (not same_path(summary.get("checkpoint", ""), config["ckpt_path"]) or
        not same_path(summary.get("manifest", ""), config["benchmark_v2_manifest"])):
        raise ValueError(f"Localization summary checkpoint/manifest differs: {relative(summary_path)}")
    provenance = summary.get("inference_provenance", {})
    if (not same_path(provenance.get("path", ""), output / "inference_manifest.json") or
        provenance.get("payload") != manifest):
        raise ValueError(f"Localization summary inference provenance differs: {relative(summary_path)}")


def evaluation_plan(args: argparse.Namespace, config: dict) -> tuple[list[list[str]], Path, dict]:
    spec = experiment_spec(args.experiment)
    step = spec["max_steps"] if args.checkpoint_step == "final" else args.checkpoint_step
    eval_steps = spec["evaluation_steps"]
    if step not in eval_steps:
        raise ValueError(f"exp40 evaluation requires checkpoint {eval_steps} per {recipe_path(args.experiment)} "
                         f"(final={spec['max_steps']})")
    if "," in args.cuda_devices:
        raise ValueError("Evaluation uses one device")
    checkpoint = Path("outputs/csgo_1b") / args.experiment / f"checkpoint-{step}" / "model.safetensors"
    if args.execute:
        out = output_dir(args.experiment)
        plan_path = out / "experiment_plan.json"
        if not plan_path.is_file():
            raise ValueError(f"Evaluation requires managed training plan: {plan_path}")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan.get("experiment") != args.experiment or plan.get("fingerprint") != fingerprint(config, plan.get("runtime", {})):
            raise ValueError("Evaluation plan identity/fingerprint differs from saved recipe")
        if not valid_source_record(plan.get("source_checkpoint"), args.experiment):
            raise ValueError("Evaluation plan lacks pinned exp39 source provenance")
        if args.experiment == DECAY_EXPERIMENT:
            validate_fork_record(plan)
        check_sibling_source(args.experiment, plan["source_checkpoint"])
        if not path_in_repo(checkpoint).is_file():
            raise ValueError(f"Checkpoint is absent: {checkpoint}")
        state = trainer_state(path_in_repo(checkpoint).parent / "trainer_state.json")
        if state["global_step"] != step or state["max_steps"] != spec["max_steps"]:
            raise ValueError("Selected evaluation checkpoint has wrong Trainer step/horizon")
        if step == spec["max_steps"] and final_checkpoint_step(args.experiment) != step:
            raise ValueError("Final evaluation requires completed checkpoint")
    target = f"{args.experiment}/checkpoint-{step}/{args.split}/seed_{args.seed}"
    eval_config = ROOT / "outputs_eval/benchmark_v2" / target / "evaluation_config.yaml"
    split = "seen_validation" if args.split == "validation" else "seen_discrete_test"
    config = copy.deepcopy(config)
    config["ckpt_path"] = str(checkpoint)
    config["benchmark_v2_split"] = split
    config["seed"] = args.seed
    config.pop("training_stop_after_step", None)
    config.pop("training_fork_checkpoint", None)
    for key in (*SCHEDULE_FIELDS, "training_checkpoint_allow_extra_stop"):
        config.pop(key, None)
    if args.experiment == IMAGE_ONLY_U2_EXPERIMENT:
        config.pop("aux_loc_gradient_mode", None)
    for key in ("is_loc_aux_loss", "is_aux_loc_combined_em_unc_loss", "is_loc_perception_loss"):
        config[key] = False
    loc, kinds = selected_evaluation_tasks(args)
    common = ["--ckpt_path", str(checkpoint),
              "--seed", str(args.seed), "--benchmark_v2_maps", *MAPS]
    commands = []
    if args.command == "infer" and loc:
        output = f"outputs_loc/benchmark_v2/{target}" + ("" if args.test_loc_batch_size == 1 else f"/infer_bs{args.test_loc_batch_size}")
        path = ROOT / output / "evaluation_config.yaml"
        commands.append([sys.executable, "eval_csgo_loc.py", "--csgo_config", relative(path), *common,
                         "--output_dir", output, "--benchmark_v2_split", split,
                         "--test-loc-batch-size", str(args.test_loc_batch_size)])
    for kind in kinds:
        selected_split = split if kind == "discrete" else "seen_continuous"
        output = f"outputs_eval/benchmark_v2/{target}" + ("" if args.test_gen_batch_size == 1 else f"/infer_bs{args.test_gen_batch_size}") + f"/{kind}"
        if args.command == "infer":
            path = ROOT / output / "evaluation_config.yaml"
            commands.append([sys.executable, "eval_csgo.py", "--csgo_config", relative(path), *common, "--output_dir", output,
                             "--benchmark_v2_split", selected_split,
                             "--test-gen-batch-size", str(args.test_gen_batch_size)])
            continue
        for map_name in MAPS:
            cmd = [sys.executable, "benchmark_csgo_v1_conti.py" if kind == "continuous" else "benchmark_csgo_v1.py",
                   "--gt", ground_truth_dir(config, map_name), "--pred", f"{output}/gen_imgs/{map_name}",
                   "--batch_size", "1", "--device", "cuda", "--paired_size", "448", "--data_dir", config["data_dir"],
                   "--map_name", map_name, "--metric_profile", "benchmark_v2_core", "--benchmark_v2_manifest",
                   config["benchmark_v2_manifest"], "--benchmark_v2_split", selected_split]
            if config.get("benchmark_v2_asset_manifest"):
                cmd.extend(["--benchmark_v2_asset_manifest", config["benchmark_v2_asset_manifest"]])
            if kind == "continuous":
                cmd.extend(["--frame_diff_threshold", "2", "--min_track_len", "4", "--clip_length", "16",
                            "--clip_stride", "16", "--fvd_size", "224"])
            commands.append(cmd)
        commands.append([sys.executable, "scripts/aggregate_csgo_benchmark_v2_metrics.py", "maps",
                         "--manifest", config["benchmark_v2_manifest"], "--split", selected_split,
                         "--maps", *MAPS, "--input_root", output, "--kind", kind, "--output", f"{output}/summary.json"])
    return commands, eval_config, config


def parse_checkpoint_step(value: str) -> int | str:
    if value == "final":
        return value
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("checkpoint step must be an integer or final") from exc


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("validate", "eval-steps", "train", "infer", "metrics"),
                   help="eval-steps prints the configured evaluation steps for shell loops")
    p.add_argument("--experiment", choices=EXPERIMENTS)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after-step", type=int, help="Save and pause at a local optimizer step (any step up to 7550 for U2); 0 runs to final")
    p.add_argument("--cuda-devices", default="0")
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--master-port", type=int, default=29638)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-to", default="none")
    p.add_argument("--checkpoint-step", type=parse_checkpoint_step)
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--task", choices=("all", "localization", "loc", "generation", "gen", "gen_continuous"), default="all")
    p.add_argument("--test-loc-batch-size", type=positive_batch_size, default=DEFAULT_TEST_LOC_BATCH_SIZE)
    p.add_argument("--test-gen-batch-size", type=positive_batch_size, default=DEFAULT_TEST_GEN_BATCH_SIZE)
    p.add_argument("--asset-mode", choices=("minimal", "full"))
    p.add_argument("--data-dir")
    p.add_argument("--model-path")
    p.add_argument("--pi05-path")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command != "train" and (args.resume or args.stop_after_step is not None):
            raise ValueError("--resume and --stop-after-step apply only to train")
        if args.command in ("train", "validate", "eval-steps") and args.checkpoint_step is not None:
            raise ValueError("--checkpoint-step applies only to infer/metrics")
        if args.asset_mode == "full" and args.command in ("train", "validate") and not args.resume and not args.data_dir:
            raise ValueError("--asset-mode full requires --data-dir for a fresh recipe")
        if args.command == "validate":
            for name in ([args.experiment] if args.experiment else EXPERIMENTS):
                local = copy.copy(args)
                local.experiment = name
                config = resolve_config(local, for_training=True)
                validate_config(config)
            print("Validated exp40 Seen10 recipes; no files written or jobs launched.")
            return 0
        if args.experiment is None:
            raise ValueError("--experiment is required")
        if args.command == "eval-steps":
            spec = experiment_spec(args.experiment)
            print(" ".join("final" if step == spec["max_steps"] else str(step)
                           for step in spec["evaluation_steps"]))
            return 0
        config = resolve_config(args, for_training=args.command == "train")
        validate_config(config, allow_legacy_u2=args.command in ("infer", "metrics"))
        if args.command == "train":
            commands, metadata, out = training_plan(args, config)
            print(f"Local checkpoint steps: {metadata['runtime']['checkpoint_steps']}; "
                  f"evaluation steps: {metadata['evaluation_steps']['test']}")
            if not args.resume and args.experiment == DECAY_EXPERIMENT:
                print(f"Fork full state: {FORK_PATH} -> {metadata['resume_checkpoint']} (4000/7550)")
            if args.execute and not args.resume:
                if args.experiment == DECAY_EXPERIMENT:
                    metadata["source_checkpoint"], metadata["fork_checkpoint"] = preflight_u2_fork(
                        config, metadata["runtime"])
                else:
                    metadata["source_checkpoint"] = preflight_stage2_source(config)
                previous_plan = out / "experiment_plan.json"
                if previous_plan.is_file():
                    prior = json.loads(previous_plan.read_text())
                    if prior.get("fork_checkpoint") != metadata.get("fork_checkpoint"):
                        raise ValueError("U2 fork changed since earlier plan")
                    prior_source = prior.get("source_checkpoint")
                    if not isinstance(prior_source, dict) or (prior_source.get("path"), prior_source.get("sha256")) != (metadata["source_checkpoint"]["path"], metadata["source_checkpoint"]["sha256"]):
                        raise ValueError("exp40 source changed since earlier plan")
            writes = [(out / "resolved_config.yaml", yaml.safe_dump(config, sort_keys=False)),
                      (out / "experiment_plan.json", json.dumps(metadata, indent=2) + "\n")]
        else:
            commands, path, eval_config = evaluation_plan(args, config)
            snapshots = evaluation_snapshots(args, path, eval_config)
            writes = []
            for snapshot_path, snapshot_cfg in snapshots.items():
                if snapshot_path.is_file():
                    existing = read_yaml(snapshot_path)
                    for key in (*SCHEDULE_FIELDS, "training_checkpoint_allow_extra_stop"):
                        existing.pop(key, None)
                    if existing != snapshot_cfg:
                        raise ValueError(f"Existing evaluation settings differ: {relative(snapshot_path)}")
                elif args.execute and args.command == "metrics":
                    raise ValueError(f"Missing inference evaluation snapshot: {relative(snapshot_path)}")
                if args.command == "infer":
                    writes.append((snapshot_path, yaml.safe_dump(snapshot_cfg, sort_keys=False)))
                if args.execute and args.command == "metrics":
                    manifest_path = snapshot_path.parent / "inference_manifest.json"
                    if not manifest_path.is_file():
                        raise ValueError(f"Missing inference provenance: {relative(manifest_path)}")
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    task = "loc" if "outputs_loc" in snapshot_path.parts else "gen"
                    batch_size = args.test_loc_batch_size if task == "loc" else args.test_gen_batch_size
                    validate_execution_metadata(manifest, task, batch_size)
                    if not same_path(manifest.get("config_path", ""), snapshot_path):
                        raise ValueError(f"Inference config path differs: {relative(manifest_path)}")
                    if task == "loc":
                        validate_batched_localization_summary(snapshot_path, snapshot_cfg,
                                                              manifest, args.split, args.seed)
        print("EXECUTE" if args.execute else "DRY RUN — no files written and no subprocesses launched")
        for path, _ in writes:
            print(f"Resolved configuration/artifact: {relative(path)}")
        for command in commands:
            print(f"CUDA_VISIBLE_DEVICES={shlex.quote(args.cuda_devices)} {shlex.join(command)}")
        if not commands:
            print("Localization metrics are produced during localization inference.")
        if args.execute:
            for path, content in writes:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
            if args.command == "train" and args.experiment == DECAY_EXPERIMENT and not args.resume:
                stage_u2_fork(out, metadata)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": args.cuda_devices}
            for command in commands:
                subprocess.run(command, cwd=ROOT, env=env, check=True)
        return 0
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
