"""Measure the two aux-loc gradient paths in a saved Seen-10 or three-map model."""
import argparse
from contextlib import ExitStack, nullcontext
from itertools import combinations
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.probe_multitask_gradients import collated_batches, seed_noise
from unilip.train import gradient_probe_loader
from unilip.train.gradient_diagnostics import _check_aux_freeze, select_coordinate

NAMES = ("gen", "loc", "perception", "aux_loc", "image", "direct")


def validate_seen10(checkpoint):
    folder = checkpoint.parent
    state_path = checkpoint / "trainer_state.json"
    config_path = folder / "resolved_config.yaml"
    plan_path = folder / "experiment_plan.json"
    for path in (state_path, config_path, plan_path, checkpoint / "model.safetensors"):
        if not path.is_file():
            raise FileNotFoundError(path)
    state = json.loads(state_path.read_text())
    config = yaml.safe_load(config_path.read_text())
    plan = json.loads(plan_path.read_text())
    step = int(state["global_step"])
    manifest = json.loads((ROOT / config["benchmark_v2_manifest"]).read_text())
    if (checkpoint.name != f"checkpoint-{step}" or config.get("exp40_experiment") != folder.name
            or plan["experiment"] != folder.name):
        raise ValueError("Checkpoint, trainer state and saved experiment identity must agree")
    seen_maps = manifest["protocol"]["seen_maps"]
    if (config["benchmark_v2_split"] != "seen_train" or len(set(seen_maps)) != 10
            or config["train_maps"] != seen_maps):
        raise ValueError("Probe requires the full saved Seen-10 train protocol")
    if not config["is_aux_loc_combined_em_unc_loss"]:
        raise ValueError("Probe requires combined EM/uncertainty aux-loc")
    return config, plan, step


def vector(grads, params):
    flattened = torch.cat([
        torch.zeros_like(param, memory_format=torch.contiguous_format).view(-1) if grad is None
        else grad.detach().reshape(-1)
        for grad, param in zip(grads, params)
    ]).cpu()
    if not torch.isfinite(flattened).all():
        raise FloatingPointError("Non-finite gradient")
    return flattened


def grad_vector(loss, params, retain_graph=True):
    gradients = (torch.autograd.grad(loss, params, retain_graph=retain_graph, allow_unused=True)
                 if loss.requires_grad else (None,) * len(params))
    return vector(gradients, params)


def stats(vectors):
    norms = {key: float(value.norm()) for key, value in vectors.items()}
    norms["main"] = float((vectors["gen"] + vectors["loc"]).norm())
    dots = {}
    cosine = {}
    for one, other in combinations(vectors, 2):
        key = f"{one}:{other}"
        dots[key] = float(torch.dot(vectors[one], vectors[other]))
        denominator = norms[one] * norms[other]
        cosine[key] = dots[key] / denominator if denominator else None
    path_dots = {
        f"{path}:{main}": float(torch.dot(vectors[path], vectors[main]))
        for path in ("aux_loc", "image", "direct")
        for main in ("gen", "loc")
    }
    return {
        "norm": norms, "pair_dot": dots, "pair_cosine": cosine,
        "path_projection_on_main_squared_norm": {
            key: value / norms[key.split(":")[1]] ** 2 if norms[key.split(":")[1]] else None
            for key, value in path_dots.items()
        },
        "reconstruction_relative_error": float(
            (vectors["aux_loc"] - vectors["image"] - vectors["direct"]).norm()
        ) / max(norms["aux_loc"], 1e-30),
    }


def parameter_layer_slices(coordinate):
    layers = {}
    offset = 0
    for name, parameter in zip(coordinate.names, coordinate.params):
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
        key = match.group(1) if match else "other"
        end = offset + parameter.numel()
        layers.setdefault(key, []).append(slice(offset, end))
        offset = end
    return layers


def summarize_layers(vectors, layers):
    return {
        layer: stats({name: torch.cat([vector[span] for span in spans])
                      for name, vector in vectors.items()})
        for layer, spans in layers.items()
    }


def observe(model, batch, coordinate, check_freeze):
    pixels = []
    candidates = []
    build_candidate = model._build_aux_loc_candidate_from_flow
    responsibility = model._compute_aux_loc_em_responsibility

    def capture_responsibility(losses, tau, active_mask=None):
        q = responsibility(losses, tau, active_mask)
        candidates.append({
            "weighted_mse": losses.detach().cpu().tolist(),
            "active": active_mask.detach().cpu().tolist() if active_mask is not None else None,
            "tau": float(tau), "q": q.detach().cpu().tolist(),
            "q_tau_0.001": responsibility(losses, 0.001, active_mask).detach().cpu().tolist(),
        })
        return q

    def capture(**kwargs):
        image, sigma = build_candidate(**kwargs)
        # In image-only mode the evaluator consumes a detached leaf with the
        # same values. The generator output is the common boundary in both modes.
        pixels.append(image)
        return image, sigma

    with patch.object(model, "_build_aux_loc_candidate_from_flow", capture), \
            patch.object(model, "_compute_aux_loc_em_responsibility", capture_responsibility):
        losses = model(**batch, return_loss_tensors=True).loss_tensors
    if len(pixels) != 2 or not all(pixel.requires_grad for pixel in pixels):
        raise RuntimeError("Expected two differentiable aux-loc generator outputs")
    weights = {name: float(losses["weights"][name]) for name in NAMES[:4]}
    if weights["aux_loc"] <= 0:
        raise RuntimeError("Expected nonzero aux-loc schedule weight at this checkpoint")
    aux = losses["aux_loc"] * weights["aux_loc"]
    params = coordinate.params
    vectors = {
        name: grad_vector(losses[name] * weights[name], params)
        for name in NAMES[:4]
    }

    pixel_cotangents = torch.autograd.grad(aux, pixels, retain_graph=True)
    image_gradients = torch.autograd.grad(
        tuple(pixels), params, grad_outputs=pixel_cotangents, retain_graph=True, allow_unused=True)
    vectors["image"] = vector(image_gradients, params)
    del image_gradients
    first_checks = None
    if check_freeze:
        candidate_vectors = [
            vector(torch.autograd.grad(pixel, params, grad_outputs=cotangent,
                                       retain_graph=True, allow_unused=True), params)
            for pixel, cotangent in zip(pixels, pixel_cotangents)
        ]
        candidate_sum_error = float(
            (vectors["image"] - sum(candidate_vectors)).norm()
        ) / max(float(vectors["image"].norm()), 1e-30)
        first_checks = {
            "candidate_image_path_norms": [float(value.norm()) for value in candidate_vectors],
            "candidate_image_path_reconstruction_relative_error": candidate_sum_error,
        }
        if candidate_sum_error > 2e-3:
            raise RuntimeError(f"Image path per-candidate reconstruction error {candidate_sum_error}")
    freeze = _check_aux_freeze(model, aux) if check_freeze else None

    cut_calls = [0, 0]

    def block_for(index):
        def block(grad):
            cut_calls[index] += 1
            return torch.zeros_like(grad)
        return block

    with ExitStack() as exit_stack:
        for index, pixel in enumerate(pixels):
            exit_stack.callback(pixel.register_hook(block_for(index)).remove)
        vectors["direct"] = grad_vector(aux, params, retain_graph=check_freeze)
    if check_freeze:
        full_repeat = grad_vector(aux, params, retain_graph=False)
        repeat_error = float(
            (full_repeat - vectors["aux_loc"]).norm()
        ) / max(float(vectors["aux_loc"].norm()), 1e-30)
        first_checks["full_u_repeat_relative_error_after_hook_removal"] = repeat_error
        if repeat_error > 2e-3:
            raise RuntimeError(f"Unexpected full-U repeat error after removing hooks {repeat_error}")
    if cut_calls != [1, 1]:
        raise RuntimeError(f"Unexpected pixel-boundary backward hook counts {cut_calls}")
    result = stats(vectors)
    if result["reconstruction_relative_error"] > 2e-3 or (freeze is not None and not freeze["passed"]):
        raise RuntimeError(f"Gradient split validation failed: {result}, freeze={freeze}")
    result.update(weights=weights, loss={n: float(losses[n].detach()) for n in NAMES[:4]},
                  candidate_responsibilities=candidates,
                  candidate_pixel_vjp_norm=[float(g.norm()) for g in pixel_cotangents],
                  candidate_direct_hook_calls=cut_calls,
                  private_loc_freeze=freeze, first_checks=first_checks)
    return vectors, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prefix-summary", type=Path)
    parser.add_argument("--sources", default=10, type=int)
    parser.add_argument("--microbatch", default=1, type=int, choices=[1],
                        help="One paired source per forward, as in the measured FP32 diagnostic")
    parser.add_argument("--noise-seeds", nargs="+", default=[17, 29], type=int)
    parser.add_argument("--source-seed", default=20261202, type=int)
    parser.add_argument("--gpu-memory-fraction", default=0.43, type=float)
    args = parser.parse_args()
    if args.sources < 1 or not 0 < args.gpu_memory_fraction <= 1:
        parser.error("Specify positive --sources and a --gpu-memory-fraction in (0, 1]")
    if len(set(args.noise_seeds)) != len(args.noise_seeds):
        parser.error("Use a distinct value for each diagnostic seed")
    if args.out.suffix != ".json":
        parser.error("--out must be a fresh .json file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    jsonl = args.out.with_suffix(".jsonl")
    if args.out.exists() or jsonl.exists():
        raise FileExistsError("Use a fresh diagnostic output path")
    torch.set_num_threads(4)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, 0)
    # The historical probe enforces three training maps. Replace only its map/identity
    # validation for an exp40 checkpoint and keep its strict model reconstruction.
    validator = (nullcontext() if args.checkpoint_dir.parent.name.startswith("exp32_3maps_")
                 else patch.object(gradient_probe_loader, "_validate_checkpoint", validate_seen10))
    with validator:
        context = gradient_probe_loader.load_gradient_probe_context(
            args.checkpoint_dir, device="cuda:0", bf16=True, gradient_checkpointing=True,
            precision_reference=True, deterministic_probe=True)
    metadata = dict(context.metadata)
    all_rows = metadata.pop("dataset_source_rows_by_map")
    metadata.pop("dataset_indices_by_map")
    sampler = random.Random(args.source_seed)
    samples_per_map = -(-args.sources // len(all_rows))
    sorted_rows = [
        sorted(rows, key=lambda row: (row["file_frame"], row["row_id"]))
        for rows in all_rows.values()
    ]
    initial = [sampler.sample(rows, 1)[0] for rows in sorted_rows]
    if args.prefix_summary:
        prefix_rows = json.loads(args.prefix_summary.read_text())["samples"]
        identifiers = ("map", "file_frame", "row_id")
        expected = [tuple(row[key] for key in identifiers) for row in prefix_rows]
        if [tuple(row[key] for key in identifiers) for row in initial] != expected:
            raise ValueError("Expanded diagnostic has a different map/sample prefix")
    rows_by_map = [
        [first, *sampler.sample([row for row in available if row is not first], samples_per_map - 1)]
        for first, available in zip(initial, sorted_rows)
    ]
    rows = [row for block in zip(*rows_by_map) for row in block][:args.sources]
    indices = [row["dataset_index"] for row in rows]
    coordinate = select_coordinate(context.model, [r"(^|\.)language_model\."])
    layers = parameter_layer_slices(coordinate)
    print(f"Shared coordinate {len(coordinate.params)} tensors, {sum(p.numel() for p in coordinate.params)} parameters; {len(indices)} sources", flush=True)
    payload = {"metadata":metadata, "samples":rows, "microbatch":args.microbatch,
               "source_seed":args.source_seed, "gpu_memory_fraction":args.gpu_memory_fraction,
               "planned_source_count":len(indices), "shared_parameter_names":list(coordinate.names),
               "prefix_summary":str(args.prefix_summary) if args.prefix_summary else None,
               "observations":{}}
    payload["noise_seeds"] = args.noise_seeds
    with jsonl.open("x") as stream:
        for seed in args.noise_seeds:
            seed_noise(seed)
            sums = None
            batches = collated_batches(context.dataset, context.collator, indices, args.microbatch,
                                       "cuda:0", float_dtype=torch.float32)
            started = time.monotonic()
            records = []
            for i, batch in enumerate(batches, 1):
                vectors, result = observe(context.model, batch, coordinate, check_freeze=i == 1)
                if sums is None:
                    sums = vectors
                else:
                    for name in sums:
                        sums[name].add_(vectors[name])
                records.append(result)
                record = {"seed": seed, "microbatch": i, "metrics":result,
                          "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                print(f"seed={seed} batch={i}/{len(indices)//args.microbatch} "
                      f"residual={result['reconstruction_relative_error']:.3g} "
                      f"img={result['norm']['image']:.4g} direct={result['norm']['direct']:.4g} "
                      f"elapsed={time.monotonic()-started:.1f}s "
                      f"peak={record['peak_gib']:.1f}GiB", flush=True)
                completed = i * args.microbatch
                if completed in (1, 10, 20, 32, 64, 96, len(indices)):
                    means = {name: value / i for name, value in sums.items()}
                    summary = stats(means)
                    summary.update(
                        completed_source_count=completed,
                        source_ids=[row["row_id"] for row in rows[:completed]],
                        max_record_reconstruction_error=max(r["reconstruction_relative_error"] for r in records),
                        peak_cuda_memory_gib=record["peak_gib"],
                        wall_seconds=time.monotonic() - started,
                        layers=summarize_layers(means, layers),
                    )
                    if completed == len(indices):
                        payload["observations"][str(seed)] = summary
                        output = (args.out if seed == args.noise_seeds[-1]
                                  else args.out.with_suffix(f".seed{seed}.json"))
                        document = payload
                    else:
                        output = args.out.with_suffix(f".seed{seed}.sources{completed}.json")
                        document = {**payload, "observations":{str(seed):summary}}
                    temporary = output.with_suffix(output.suffix + ".tmp")
                    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
                    temporary.replace(output)



if __name__ == "__main__":
    main()
