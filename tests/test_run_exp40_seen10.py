"""CPU-only contract checks for the exp39-derived exp40 Seen10 runner."""
from __future__ import annotations

import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from csgo_datasets.inference_batching import execution_contract

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("run_exp40_seen10", REPO / "scripts/run_exp40_seen10.py")
assert SPEC and SPEC.loader
RUN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN)


def option(command, flag):
    return command[command.index(flag) + 1]


class Exp40RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        configs = self.root / "csgo_configs"
        configs.mkdir()
        for name in (*RUN.EXPERIMENTS, "exp39"):
            shutil.copyfile(REPO / "csgo_configs" / f"{name}.yaml", configs / f"{name}.yaml")
        report = self.root / "data/csgo_benchmark_v2/minimal_dataset_report.json"
        report.parent.mkdir(parents=True)
        shutil.copyfile(REPO / "data/csgo_benchmark_v2/minimal_dataset_report.json", report)
        root_patch = patch.object(RUN, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

    def args(self, command="train", experiment="exp40_s2_P4", *extra):
        return RUN.parser().parse_args([command, "--experiment", experiment, *extra])

    def config(self, experiment="exp40_s2_P4", *extra):
        return RUN.resolve_config(self.args("train", experiment, *extra), for_training=True)

    def source(self, step=12000):
        source = RUN.path_in_repo(f"outputs/csgo_1b/exp39/checkpoint-{step}/model.safetensors")
        source.parent.mkdir(parents=True)
        source.write_bytes(f"synthetic source header {step}".encode())
        (source.parent / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": 19550}))
        out = self.root / "outputs/csgo_1b/exp39"
        recipe = RUN.read_yaml(self.root / "csgo_configs/exp39.yaml")
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(recipe))
        runtime = {"epochs": 50, "source_batch": 128, "checkpoint_steps": [12000, 16000, 19550],
                   "save_total_limit": 3, "max_steps": 19550, "warmup_ratio": .003, "warmup_steps": None}
        (out / "experiment_plan.json").write_text(json.dumps({"experiment": "exp39", "runtime": runtime,
                                                                  "fingerprint": RUN.fingerprint(recipe, runtime),
                                                                  "source_checkpoint": None}))
        return source

    def managed(self, experiment="exp40_s2_P4", step=None, *, full=False):
        spec = RUN.experiment_spec(experiment)
        step = spec["checkpoint_steps"][0] if step is None else step
        extra = ("--asset-mode", "full", "--data-dir", "alternate/full_assets") if full else ()
        args = self.args("train", experiment, *extra)
        config = RUN.resolve_config(args, for_training=True)
        _, plan, out = RUN.training_plan(args, config)
        out.mkdir(parents=True)
        plan["source_checkpoint"] = {"path": spec["source"], "sha256": "a" * 64, "step": spec["source_step"]}
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        (out / "experiment_plan.json").write_text(json.dumps(plan))
        checkpoint = out / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": step, "max_steps": spec["max_steps"]}))
        for name in ("model.safetensors", "training_args.bin", "scheduler.pt", "optimizer.pt", "rng_state.pth"):
            (checkpoint / name).touch()
        return checkpoint, config, plan

    def test_three_fixed_recipes_and_horizon(self):
        for arm in RUN.EXPERIMENTS[:3]:
            with self.subTest(arm=arm):
                config = self.config(arm)
                RUN.validate_config(config)
                p4, u2 = arm != "exp40_s2_U2", arm != "exp40_s2_P4"
                self.assertEqual(config["alpha_loc_loss"], 4.0)
                self.assertIs(config["is_loc_perception_loss"], p4)
                self.assertIs(config["is_loc_aux_loss"], u2)
                self.assertIs(config["is_aux_loc_combined_em_unc_loss"], u2)
                self.assertEqual(config["alpha_loc_perception_loss"], 0.0)
                self.assertEqual(config["alpha_loc_aux_loss"], 0.0)
                self.assertEqual(config.get("alpha_loc_perception_schedule_steps"), [0, 503] if p4 else None)
                self.assertEqual(config.get("alpha_loc_perception_schedule_values"), [0.0, .05] if p4 else None)
                self.assertEqual(config.get("alpha_loc_aux_schedule_steps"), [0, 503] if u2 else None)
                self.assertEqual(config.get("alpha_loc_aux_schedule_values"), [0.0, 1.0] if u2 else None)
                self.assertFalse(config["loc_perception_use_attention_weight"])
                self.assertEqual(config["aux_loc_combined_num_samples"], 2)
                self.assertEqual(config["aux_loc_combined_candidate_tau"], 1.0)
                self.assertEqual(config["finetune_init_ckpt_path"], RUN.SOURCE)
                save_steps = [2000, 4000, 6000, 7550] if arm == RUN.U2_EXPERIMENT else [4000, 7550]
                self.assertEqual(config["training_stop_after_step"], save_steps[0])
                self.assertEqual(config["training_checkpoint_steps"], save_steps)
                self.assertIs(config["save_final_model_at_output_root"], False)
                self.assertEqual(config["lr_scheduler_kwargs"], {"min_lr_rate": .1})
                for lr in RUN.LR_STAGE2:
                    self.assertEqual(config[lr], RUN.LR_STAGE2[lr])
                commands, plan, _ = RUN.training_plan(self.args("train", arm), config)
                command = commands[0]
                for flag, value in (("--max_steps", "7550"), ("--warmup_steps", "252"),
                                    ("--save_strategy", "no"),
                                    ("--save_only_model", "False"), ("--gradient_accumulation_steps", "32")):
                    self.assertEqual(option(command, flag), value)
                if arm == RUN.U2_EXPERIMENT:
                    self.assertNotIn("--save_total_limit", command)
                    self.assertIsNone(plan["runtime"]["save_total_limit"])
                else:
                    self.assertEqual(option(command, "--save_total_limit"), "2")
                self.assertEqual(plan["cumulative_steps"], {str(s): 12000 + s for s in save_steps})
                self.assertEqual(plan["evaluation_steps"], {"validation": [4000, 7550], "test": [4000, 7550]})
        changed = self.config("exp40_s2_P4")
        changed["alpha_loc_loss"] = 8.0
        with self.assertRaises(ValueError):
            RUN.validate_config(changed)

    def test_legacy_plan_fingerprints_stay_fixed(self):
        expected = {
            "exp40_s2_P4": "c54dd93b31aed08896745f9ec080239cadac033dd5c863170ac55d2785653440",
            "exp40_s2_both": "e57b1be6c0bca748fa84d98e458a6359eaa7713f97c96b6e2ba6e1f282d3b14e",
        }
        for arm, digest in expected.items():
            with self.subTest(arm=arm):
                args = self.args("train", arm)
                _, plan, _ = RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
                self.assertEqual(plan["fingerprint"], digest)

    def test_u2_followups_change_only_the_planned_factors(self):
        standard = self.config(RUN.U2_EXPERIMENT)
        for arm, changes in (
            ("exp40_s2_U5", {"alpha_loc_aux_schedule_values": [0.0, 0.5]}),
            ("exp40_s2_U4", {
                "aux_loc_combined_candidate_tau": 0.001,
                "training_checkpoint_steps": [1500, 3000, 4000, 5500, 7000, 7550],
                "training_stop_after_step": 1500,
            }),
            ("exp40_s2_U2_decay", {
                "alpha_loc_aux_schedule_steps": [0, 503, 4000, 7550],
                "alpha_loc_aux_schedule_values": [0.0, 1.0, 1.0, 0.5],
                "training_fork_checkpoint": "outputs/csgo_1b/exp40_s2_U2/checkpoint-4000",
                "training_checkpoint_steps": [4000, 6000, 7550],
                "training_stop_after_step": 6000,
            }),
        ):
            with self.subTest(arm=arm):
                cfg = self.config(arm)
                RUN.validate_config(cfg)
                self.assertEqual(cfg, {**standard, "exp40_experiment": arm, **changes})
                for step in ("4000", "final"):
                    for split, count in (("validation", 2), ("test", 3)):
                        args = self.args("infer", arm, "--checkpoint-step", step, "--split", split)
                        commands, path, snapshot = RUN.evaluation_plan(args, cfg)
                        self.assertEqual(len(commands), count)
                        self.assertIn(arm, path.parts)
                        self.assertNotIn("training_fork_checkpoint", snapshot)
                        self.assertFalse(snapshot["is_loc_aux_loss"])
                        self.assertFalse(snapshot["is_aux_loc_combined_em_unc_loss"])
                        self.assertEqual(option(commands[0], "--test-loc-batch-size"), "32")
                        self.assertEqual(option(commands[-1], "--test-gen-batch-size"), "16")
                with self.assertRaisesRegex(ValueError, "evaluation requires checkpoint"):
                    RUN.evaluation_plan(self.args("metrics", arm, "--checkpoint-step", "6000"), cfg)

    def test_u4_custom_saves_but_only_evaluates_4000_and_final(self):
        arm = RUN.U4_EXPERIMENT
        steps = [1500, 3000, 4000, 5500, 7000, 7550]
        self.assertEqual(self.config(arm)["training_stop_after_step"], 1500)
        args = self.args("train", arm, "--stop-after-step", "4000")
        cfg = RUN.resolve_config(args, for_training=True)
        RUN.validate_config(cfg)
        _, plan, _ = RUN.training_plan(args, cfg)
        self.assertEqual(plan["runtime"]["checkpoint_steps"], steps)
        self.assertIsNone(plan["runtime"]["save_total_limit"])
        self.assertEqual(plan["cumulative_steps"], {str(step): 12000 + step for step in steps})
        self.assertEqual(plan["evaluation_steps"], {"validation": [4000, 7550], "test": [4000, 7550]})
        for step in set(steps) - {4000, 7550}:
            for command in ("infer", "metrics"):
                args = self.args(command, arm, "--checkpoint-step", str(step))
                with self.subTest(step=step, command=command), self.assertRaisesRegex(
                        ValueError, "evaluation requires checkpoint"):
                    RUN.evaluation_plan(args, cfg)
        checkpoint, _, _ = self.managed(arm, 3000)
        args = self.args("train", arm, "--resume", "--stop-after-step", "4000")
        _, resumed, _ = RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
        self.assertEqual(resumed["resume_checkpoint"], RUN.relative(checkpoint))

    def test_yaml_schedules_defaults_optional_final_and_eval_only_steps(self):
        arm = RUN.U4_EXPERIMENT
        path = RUN.recipe_path(arm)
        recipe = RUN.read_yaml(path)
        recipe.pop("training_checkpoint_steps")
        recipe.pop("evaluation_steps")
        for overrides, saves, evaluations in (
            ({}, [2000, 4000, 6000, 7550], [4000, 7550]),
            ({"training_checkpoint_steps": [1500, 3000]}, [1500, 3000], []),
            ({"evaluation_steps": [3300]}, [2000, 3300, 4000, 6000, 7550], [3300]),
            ({"training_checkpoint_steps": [3210, 1234, 1234], "evaluation_steps": [3210]},
             [1234, 3210], [3210]),
            ({"training_checkpoint_steps": [500], "evaluation_steps": [3000, "final", 7550]},
             [500, 3000, 7550], [3000, 7550]),
            ({"training_checkpoint_steps": [], "evaluation_steps": []}, [], []),
        ):
            with self.subTest(overrides=overrides):
                path.write_text(yaml.safe_dump({**recipe, **overrides}))
                cfg = self.config(arm)
                RUN.validate_config(cfg)
                self.assertEqual(cfg.get("training_stop_after_step"), saves[0] if saves else None)
                self.assertEqual(cfg["training_checkpoint_steps"], saves)
                _, plan, _ = RUN.training_plan(self.args("train", arm), cfg)
                self.assertEqual(plan["runtime"]["checkpoint_steps"], saves)
                self.assertEqual(plan["evaluation_steps"], dict(validation=evaluations, test=evaluations))
                with patch("sys.stdout", io.StringIO()) as log:
                    self.assertEqual(RUN.main(["eval-steps", "--experiment", arm]), 0)
                self.assertEqual(log.getvalue().split(), ["final" if s == 7550 else str(s) for s in evaluations])
                for step in evaluations:
                    for command in ("infer", "metrics"):
                        args = self.args(command, arm, "--checkpoint-step", str(step))
                        _, _, snapshot = RUN.evaluation_plan(args, cfg)
                        self.assertNotIn("evaluation_steps", snapshot)
        for key in ("training_checkpoint_steps", "evaluation_steps"):
            for bad in ([0], [-1], [False], [1.1], ["last"], [7551], 1234, None):
                with self.subTest(field=key, bad=bad), self.assertRaisesRegex(ValueError, key):
                    path.write_text(yaml.safe_dump({**recipe, key: bad}))
                    self.config(arm)

    def test_u4_existing_run_can_change_yaml_schedule_without_changing_training(self):
        arm = RUN.U4_EXPERIMENT
        checkpoint, saved, old_plan = self.managed(arm, 3000)
        old_steps = [*range(1000, 7550, 1000), 7550]
        saved["training_checkpoint_steps"] = old_steps
        old_plan["runtime"]["checkpoint_steps"] = old_steps
        old_plan["fingerprint"] = RUN.fingerprint(saved, old_plan["runtime"])
        out = checkpoint.parent
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(saved))
        (out / "experiment_plan.json").write_text(json.dumps(old_plan))
        path = RUN.recipe_path(arm)
        recipe = dict(RUN.read_yaml(path), training_checkpoint_steps=[3100, 5500],
                      evaluation_steps=[3000, 5500])
        path.write_text(yaml.safe_dump(recipe))
        args = self.args("infer", arm, "--checkpoint-step", "3000", "--execute")
        cfg = RUN.resolve_config(args, for_training=False)
        RUN.validate_config(cfg, allow_legacy_u2=True)
        self.assertEqual(cfg, saved)
        RUN.evaluation_plan(args, cfg)
        args = self.args("train", arm, "--resume", "--stop-after-step", "0")
        cfg = RUN.resolve_config(args, for_training=True)
        _, new_plan, _ = RUN.training_plan(args, cfg)
        self.assertEqual(new_plan["resume_checkpoint"], RUN.relative(checkpoint))
        self.assertEqual(new_plan["runtime"]["checkpoint_steps"], [3000, 3100, 5500])
        self.assertEqual(new_plan["evaluation_steps"]["test"], [3000, 5500])
        self.assertEqual(RUN.read_yaml(out / "resolved_config.yaml"), saved)
        self.assertEqual(json.loads((out / "experiment_plan.json").read_text()), old_plan)
        (out / "trainer_state.json").write_text(json.dumps({"global_step": 7550, "max_steps": 7550}))
        with self.assertRaisesRegex(ValueError, "already reached"):
            RUN.training_plan(args, cfg)

    def test_replacing_yaml_schedule_keeps_earlier_managed_checkpoints(self):
        arm = "exp40_s2_P4"
        checkpoint, _, _ = self.managed(arm, 4000)
        path = RUN.recipe_path(arm)
        path.write_text(yaml.safe_dump(dict(RUN.read_yaml(path), training_checkpoint_steps=[5000, 6500],
                                            evaluation_steps=[6500])))
        args = self.args("train", arm, "--resume", "--stop-after-step", "0")
        config = RUN.resolve_config(args, for_training=True)
        RUN.validate_config(config)
        commands, plan, out = RUN.training_plan(args, config)
        self.assertEqual(plan["prior_checkpoint_steps"], [4000])
        self.assertEqual(plan["runtime"]["checkpoint_steps"], [5000, 6500])
        self.assertEqual(plan["evaluation_steps"]["validation"], [6500])
        self.assertEqual(option(commands[0], "--save_total_limit"), "3")
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        (out / "experiment_plan.json").write_text(json.dumps(plan))
        _, reloaded, _ = RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
        self.assertEqual(reloaded["resume_checkpoint"], RUN.relative(checkpoint))
        self.assertEqual(reloaded["fingerprint"], plan["fingerprint"])

    def _write_u2_checkpoint(self, out, step, config):
        checkpoint = out / f"checkpoint-{step}"
        tag = f"global_step{step}"
        (checkpoint / tag).mkdir(parents=True)
        (checkpoint / "latest").write_text(tag)
        (checkpoint / "trainer_state.json").write_text(json.dumps({
            "global_step": step, "max_steps": 7550, "train_batch_size": 4,
        }))
        (checkpoint / "unilip_resume_batch.json").write_text(json.dumps({
            "version": 1, "world_size": 2, "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 16, "effective_batch_size": 128,
        }))
        (checkpoint / "config.json").write_text(json.dumps({
            **config, "aux_loc_gradient_mode": "legacy", "alpha_loc_aux_loss": 1.0,
        }))
        for name in ("model.safetensors", "training_args.bin", "scheduler.pt",
                     "rng_state_0.pth", "rng_state_1.pth", f"{tag}/mp_rank_00_model_states.pt",
                     *(f"{tag}/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt" for rank in range(2))):
            (checkpoint / name).write_bytes(f"step {step} {name}".encode())
        return checkpoint

    def _decay_parent(self):
        args = self.args("train", RUN.U2_EXPERIMENT, "--cuda-devices", "0,1", "--stop-after-step", "0")
        config = RUN.resolve_config(args, for_training=True)
        _, plan, out = RUN.training_plan(args, config)
        out.mkdir(parents=True)
        plan["source_checkpoint"] = {"path": RUN.SOURCE, "step": 12000, "sha256": "a" * 64}
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(config))
        (out / "experiment_plan.json").write_text(json.dumps(plan))
        self._write_u2_checkpoint(out, 7550, config)
        return self._write_u2_checkpoint(out, 4000, config), plan

    def test_u2_decay_forks_only_parent_4000_then_resumes_its_own_run(self):
        parent, original = self._decay_parent()
        before = {p: p.read_bytes() for p in parent.parent.rglob("*") if p.is_file()}
        arm = "exp40_s2_U2_decay"
        out = RUN.output_dir(arm)
        branch = out / "checkpoint-4000"
        args = ["train", "--experiment", arm, "--cuda-devices", "0,1", "--stop-after-step", "0"]
        with patch.object(RUN, "tensor_header", return_value={"tensor_count": 2830}), \
                patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(args), 0)
            launch.assert_not_called()
            self.assertFalse(out.exists())
            self.assertEqual(RUN.main([*args, "--execute"]), 0)
            launch.assert_called_once()
            command = launch.call_args.args[0]
            self.assertEqual(option(command, "--output_dir"), RUN.relative(out))
            self.assertEqual(option(command, "--max_steps"), "7550")
            self.assertEqual(option(command, "--gradient_accumulation_steps"), "16")
            self.assertTrue(branch.is_dir())
            self.assertFalse(branch.samefile(parent))
            self.assertFalse((out / "checkpoint-7550").exists())
            for p in parent.rglob("*"):
                if p.is_file():
                    self.assertEqual((branch / p.relative_to(parent)).read_bytes(), before[p])
            # Trainer may sanitize the copied state in place on a different host.
            self.assertFalse((branch / "trainer_state.json").samefile(parent / "trainer_state.json"))
            plan_path = out / "experiment_plan.json"
            plan = json.loads(plan_path.read_text())
            self.assertEqual(plan["source_checkpoint"], original["source_checkpoint"])
            self.assertEqual(plan["runtime"]["checkpoint_steps"], [4000, 6000, 7550])
            self.assertEqual(plan["cumulative_steps"], {"4000": 16000, "6000": 18000, "7550": 19550})
            self.assertEqual(plan["evaluation_steps"], {"validation": [4000, 7550], "test": [4000, 7550]})
            fork = plan["fork_checkpoint"]
            self.assertEqual(fork["experiment"], RUN.U2_EXPERIMENT)
            self.assertEqual(fork["step"], 4000)
            self.assertEqual(fork["sha256"], RUN.digest_file(parent / "model.safetensors"))
            config = RUN.read_yaml(out / "resolved_config.yaml")
            for step in (4000, 6000):
                if step == 6000:
                    self._write_u2_checkpoint(out, step, config)
                launch.reset_mock()
                self.assertEqual(RUN.main([*args, "--execute", "--resume"]), 0)
                launch.assert_called_once()
                resumed = json.loads(plan_path.read_text())
                self.assertEqual(resumed["resume_checkpoint"], RUN.relative(out / f"checkpoint-{step}"))
                self.assertEqual(resumed["fork_checkpoint"], fork)
                self.assertEqual(resumed["source_checkpoint"], original["source_checkpoint"])
        self.assertEqual(before, {p: p.read_bytes() for p in parent.parent.rglob("*") if p.is_file()})

    def test_u2_decay_rejects_incomplete_fork_or_incompatible_runtime(self):
        parent, _ = self._decay_parent()
        arm = "exp40_s2_U2_decay"
        args = ["train", "--experiment", arm, "--execute"]
        with patch.object(RUN, "tensor_header", return_value={}), patch.object(RUN.subprocess, "run") as launch, \
                patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
            for name in ("rng_state_1.pth", "global_step4000/bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt"):
                with self.subTest(missing=name):
                    path = parent / name
                    payload = path.read_bytes()
                    path.unlink()
                    self.assertEqual(RUN.main([*args, "--cuda-devices", "0,1", "--stop-after-step", "0"]), 1)
                    path.write_bytes(payload)
            for devices, stop in (("0", 0), ("0,1", 2000), ("0,1", 4000)):
                with self.subTest(devices=devices, stop=stop):
                    self.assertEqual(RUN.main([*args, "--cuda-devices", devices, "--stop-after-step", str(stop)]), 1)
            launch.assert_not_called()
            self.assertFalse((RUN.output_dir(arm) / "checkpoint-4000").exists())

    def test_u2_custom_pause_can_resume_without_changing_the_fixed_schedule(self):
        arm = RUN.U2_EXPERIMENT
        checkpoint, config, original = self.managed(arm, 2750)
        saved = checkpoint.parent / "resolved_config.yaml"
        config["training_stop_after_step"] = 2750
        saved.write_text(yaml.safe_dump(config))
        for flags, stop in (([], None), (["--stop-after-step", "0"], None),
                            (["--stop-after-step", "4321"], 4321)):
            args = self.args("train", arm, "--resume", *flags)
            resolved = RUN.resolve_config(args, for_training=True)
            RUN.validate_config(resolved)
            commands, plan, _ = RUN.training_plan(args, resolved)
            self.assertEqual(resolved.get("training_stop_after_step"), stop)
            self.assertEqual(resolved["training_checkpoint_steps"], [2000, 4000, 6000, 7550])
            self.assertEqual(plan["fingerprint"], original["fingerprint"])
            self.assertEqual(plan["resume_checkpoint"], RUN.relative(checkpoint))
            self.assertEqual(option(commands[0], "--max_steps"), "7550")
        for stop in (-1, 7551):
            with self.assertRaisesRegex(ValueError, "stop-after-step"):
                self.config(arm, "--stop-after-step", str(stop))
        args = self.args("train", arm, "--resume", "--stop-after-step", "2000")
        with self.assertRaisesRegex(ValueError, "reached requested stop"):
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
        for step in (2000, 2750):
            for command in ("infer", "metrics"):
                args = self.args(command, arm, "--checkpoint-step", str(step))
                with self.assertRaisesRegex(ValueError, "evaluation requires checkpoint"):
                    RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))

    def test_image_only_u2_recipe_and_schedule_match_standard_u2(self):
        arm = RUN.IMAGE_ONLY_U2_EXPERIMENT
        config = self.config(arm)
        standard = self.config(RUN.U2_EXPERIMENT)
        RUN.validate_config(config)
        self.assertEqual(config, dict(standard, exp40_experiment=arm,
                                      aux_loc_gradient_mode="image_only"))
        commands, plan, output = RUN.training_plan(self.args("train", arm), config)
        _, standard_plan, _ = RUN.training_plan(self.args("train", RUN.U2_EXPERIMENT), standard)
        self.assertEqual(plan["runtime"], standard_plan["runtime"])
        self.assertEqual(plan["evaluation_steps"], standard_plan["evaluation_steps"])
        self.assertEqual(plan["cumulative_steps"], {
            "2000": 14000, "4000": 16000, "6000": 18000, "7550": 19550,
        })
        self.assertEqual(config["training_stop_after_step"], 2000)
        self.assertNotEqual(plan["fingerprint"], standard_plan["fingerprint"])
        self.assertEqual(output.name, arm)
        self.assertTrue(option(commands[0], "--csgo_config").endswith(f"{arm}/resolved_config.yaml"))
        with self.assertRaisesRegex(ValueError, "aux_loc_gradient_mode"):
            RUN.validate_config(dict(config, aux_loc_gradient_mode="legacy"))
        with self.assertRaisesRegex(ValueError, "aux_loc_gradient_mode"):
            RUN.validate_config(dict(standard, aux_loc_gradient_mode="image_only"))

    def test_image_only_u2_custom_resume_and_evaluation(self):
        arm = RUN.IMAGE_ONLY_U2_EXPERIMENT
        checkpoint, config, previous = self.managed(arm, 2750)
        args = self.args("train", arm, "--resume", "--stop-after-step", "4321")
        resumed = RUN.resolve_config(args, for_training=True)
        RUN.validate_config(resumed)
        _, plan, _ = RUN.training_plan(args, resumed)
        self.assertEqual(resumed["training_stop_after_step"], 4321)
        self.assertEqual(plan["resume_checkpoint"], RUN.relative(checkpoint))
        self.assertEqual(plan["fingerprint"], previous["fingerprint"])

        for step in (4000, "final"):
            for split, kinds in (("validation", ("seen_validation",)),
                                 ("test", ("seen_discrete_test", "seen_continuous"))):
                with self.subTest(step=step, split=split):
                    checkpoint_step = 7550 if step == "final" else step
                    flags = ("--checkpoint-step", str(step), "--split", split)
                    args = self.args("infer", arm, *flags)
                    commands, path, evaluation = RUN.evaluation_plan(args, config)
                    self.assertEqual([option(c, "--benchmark_v2_split") for c in commands[1:]], list(kinds))
                    self.assertIn(f"{arm}/checkpoint-{checkpoint_step}/{split}", str(path))
                    self.assertEqual(option(commands[0], "--test-loc-batch-size"), "32")
                    self.assertTrue(all(option(c, "--test-gen-batch-size") == "16" for c in commands[1:]))
                    self.assertFalse(evaluation["is_loc_aux_loss"])
                    self.assertFalse(evaluation["is_aux_loc_combined_em_unc_loss"])
                    self.assertNotIn("aux_loc_gradient_mode", evaluation)
                    self.assertTrue(all("aux_loc_gradient_mode" not in snapshot for snapshot in
                                        RUN.evaluation_snapshots(args, path, evaluation).values()))
                    metrics, _, _ = RUN.evaluation_plan(self.args("metrics", arm, *flags), config)
                    self.assertEqual(len(metrics), len(kinds) * (len(RUN.MAPS) + 1))

        args = self.args("infer", arm, "--checkpoint-step", "2750")
        with self.assertRaisesRegex(ValueError, "evaluation requires checkpoint"):
            RUN.evaluation_plan(args, config)
        saved = checkpoint.parent / "resolved_config.yaml"
        saved.write_text(yaml.safe_dump(self.config(RUN.U2_EXPERIMENT)))
        with self.assertRaisesRegex(ValueError, "belongs to another exp40 arm"):
            RUN.resolve_config(self.args("train", arm, "--resume"), for_training=True)
        saved.write_text(yaml.safe_dump(config))
        _, _, standard_plan = self.managed(RUN.U2_EXPERIMENT, 2750)
        (checkpoint.parent / "experiment_plan.json").write_text(json.dumps(standard_plan))
        args = self.args("train", arm, "--resume")
        with self.assertRaisesRegex(ValueError, "Resume recipe or runtime changed"):
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))

    def test_u2_legacy_run_can_resume_and_reuse_evaluation_snapshot(self):
        arm = RUN.U2_EXPERIMENT
        checkpoint, config, plan = self.managed(arm, 4000)
        out = checkpoint.parent
        config_path = out / "resolved_config.yaml"
        plan_path = out / "experiment_plan.json"
        config["training_checkpoint_steps"] = [4000, 7550]
        config["training_stop_after_step"] = 4000
        config.pop("training_checkpoint_allow_extra_stop")
        plan["runtime"].update(checkpoint_steps=[4000, 7550], save_total_limit=2)
        plan["fingerprint"] = RUN.fingerprint(config, plan["runtime"])
        self.assertEqual(plan["fingerprint"], "00aa9df8d67411e61482ea283991b7a940478898825acdc4fd2d7e0f497188be")
        config_path.write_text(yaml.safe_dump(config))
        plan_path.write_text(json.dumps(plan))

        args = self.args("infer", arm, "--checkpoint-step", "4000", "--task", "gen", "--execute")
        saved = RUN.resolve_config(args, for_training=False)
        RUN.validate_config(saved, allow_legacy_u2=True)
        _, path, eval_config = RUN.evaluation_plan(args, saved)
        for snapshot, value in RUN.evaluation_snapshots(args, path, eval_config).items():
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text(yaml.safe_dump(dict(value, training_checkpoint_steps=[4000, 7550])))
        eval_argv = ["metrics", "--experiment", arm, "--checkpoint-step", "4000", "--task", "gen"]
        with patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(eval_argv), 0)

        before = (config_path.read_bytes(), plan_path.read_bytes())
        args = self.args("train", arm, "--resume", "--stop-after-step", "5000")
        resolved = RUN.resolve_config(args, for_training=True)
        RUN.validate_config(resolved)
        _, migrated, _ = RUN.training_plan(args, resolved)
        self.assertEqual(migrated["resume_checkpoint"], RUN.relative(checkpoint))
        self.assertEqual(migrated["runtime"]["checkpoint_steps"], [2000, 4000, 6000, 7550])
        self.assertNotEqual(migrated["fingerprint"], plan["fingerprint"])
        self.assertEqual((config_path.read_bytes(), plan_path.read_bytes()), before)
        config_path.write_text(yaml.safe_dump(resolved))
        plan_path.write_text(json.dumps(migrated))
        with patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(eval_argv), 0)

        config_path.write_bytes(before[0])
        plan["runtime"]["gradient_accumulation_steps"] = 99
        plan_path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "recipe or runtime changed"):
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))

    def test_u2_local_6000_checkpoint_is_resumable_and_reserved_for_training(self):
        for arm in (RUN.U2_EXPERIMENT, RUN.IMAGE_ONLY_U2_EXPERIMENT):
            with self.subTest(arm=arm):
                checkpoint, _, previous = self.managed(arm, 6000)
                args = self.args("train", arm, "--resume")
                resumed = RUN.resolve_config(args, for_training=True)
                RUN.validate_config(resumed)
                commands, plan, _ = RUN.training_plan(args, resumed)
                self.assertEqual(plan["resume_checkpoint"], RUN.relative(checkpoint))
                self.assertEqual(plan["fingerprint"], previous["fingerprint"])
                self.assertEqual(option(commands[0], "--max_steps"), "7550")
                self.assertNotIn("training_stop_after_step", resumed)
                for split in ("validation", "test"):
                    for command in ("infer", "metrics"):
                        args = self.args(command, arm, "--checkpoint-step", "6000", "--split", split)
                        with self.subTest(split=split, command=command), self.assertRaisesRegex(
                                ValueError, "evaluation requires checkpoint"):
                            RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))

    def test_previous_u2_and_u4_save_policies_can_resume_and_reuse_evaluation(self):
        for arm in (*RUN.U2_EXPERIMENTS, RUN.U4_EXPERIMENT):
            with self.subTest(arm=arm):
                checkpoint, config, previous = self.managed(arm, 4000)
                config_path = checkpoint.parent / "resolved_config.yaml"
                plan_path = checkpoint.parent / "experiment_plan.json"
                new_steps = config["training_checkpoint_steps"]
                old_steps = [2000, 4000, 6000, 7550] if arm == RUN.U4_EXPERIMENT else [2000, 4000, 7550]
                config["training_checkpoint_steps"] = old_steps
                config["training_stop_after_step"] = 4000
                previous["runtime"]["checkpoint_steps"] = old_steps
                previous["cumulative_steps"] = {str(step): 12000 + step for step in old_steps}
                previous["fingerprint"] = RUN.fingerprint(config, previous["runtime"])
                config_path.write_text(yaml.safe_dump(config))
                plan_path.write_text(json.dumps(previous))

                eval_flags = ("--checkpoint-step", "4000", "--task", "gen")
                eval_args = self.args("infer", arm, *eval_flags, "--execute")
                saved = RUN.resolve_config(eval_args, for_training=False)
                RUN.validate_config(saved, allow_legacy_u2=True)
                _, path, evaluation = RUN.evaluation_plan(eval_args, saved)
                snapshots = RUN.evaluation_snapshots(eval_args, path, evaluation)
                for snapshot, value in snapshots.items():
                    snapshot.parent.mkdir(parents=True)
                    snapshot.write_text(yaml.safe_dump(value))

                before = (config_path.read_bytes(), plan_path.read_bytes())
                args = self.args("train", arm, "--resume", "--stop-after-step", "6000")
                resumed = RUN.resolve_config(args, for_training=True)
                RUN.validate_config(resumed)
                commands, migrated, _ = RUN.training_plan(args, resumed)
                self.assertEqual(resumed["training_checkpoint_steps"], new_steps)
                self.assertEqual(resumed["training_stop_after_step"], 6000)
                self.assertEqual(migrated["runtime"], dict(previous["runtime"], checkpoint_steps=new_steps))
                self.assertEqual(migrated["resume_checkpoint"], RUN.relative(checkpoint))
                self.assertEqual(migrated["source_checkpoint"], previous["source_checkpoint"])
                self.assertEqual(option(commands[0], "--max_steps"), "7550")
                self.assertEqual((config_path.read_bytes(), plan_path.read_bytes()), before)

                previous["runtime"]["gradient_accumulation_steps"] = 99
                previous["fingerprint"] = RUN.fingerprint(config, previous["runtime"])
                plan_path.write_text(json.dumps(previous))
                with self.assertRaisesRegex(ValueError, "recipe or runtime changed"):
                    RUN.training_plan(args, resumed)

                config_path.write_text(yaml.safe_dump(resumed))
                plan_path.write_text(json.dumps(migrated))
                saved = RUN.resolve_config(eval_args, for_training=False)
                _, path, evaluation = RUN.evaluation_plan(eval_args, saved)
                self.assertEqual(RUN.evaluation_snapshots(eval_args, path, evaluation), snapshots)
                with patch("sys.stdout", io.StringIO()):
                    self.assertEqual(RUN.main(["metrics", "--experiment", arm, *eval_flags]), 0)

    def test_exp40_1_fixed_recipe_and_schedule(self):
        arm = "exp40_1_s2_both"
        config = self.config(arm)
        RUN.validate_config(config)
        legacy = self.config("exp40_s2_both")
        changed = {"finetune_init_ckpt_path", "training_checkpoint_steps",
                   "alpha_loc_perception_schedule_steps", "alpha_loc_aux_schedule_steps",
                   "exp40_experiment", "training_stop_after_step", *RUN.LR_STAGE2}
        for key in set(config) | set(legacy):
            if key not in changed:
                self.assertEqual(config.get(key), legacy.get(key), key)
        self.assertEqual(config["finetune_init_ckpt_path"], RUN.NEW_SPEC["source"])
        self.assertTrue(config["finetune_init_strict"])
        self.assertEqual(config["training_stop_after_step"], 2000)
        self.assertEqual(config["training_checkpoint_steps"], [2000, 4000, 6000])
        self.assertEqual(config["alpha_loc_perception_schedule_steps"], [0, 400])
        self.assertEqual(config["alpha_loc_aux_schedule_steps"], [0, 400])
        self.assertEqual(config["alpha_loc_perception_schedule_values"], [0.0, .05])
        self.assertEqual(config["alpha_loc_aux_schedule_values"], [0.0, 1.0])
        self.assertFalse(config["loc_perception_use_attention_weight"])
        self.assertEqual(config["aux_loc_combined_num_samples"], 2)
        self.assertEqual(config["aux_loc_combined_candidate_tau"], 1.0)
        for key, value in RUN.LR_STAGE2_1.items():
            self.assertEqual(config[key], value, key)
        commands, plan, _ = RUN.training_plan(self.args("train", arm), config)
        command = commands[0]
        for flag, value in (("--max_steps", "6000"), ("--warmup_steps", "200"),
                            ("--save_total_limit", "3"), ("--save_only_model", "False"),
                            ("--gradient_accumulation_steps", "32"), ("--seed", "42"),
                            ("--optim", "adamw_torch")):
            self.assertEqual(option(command, flag), value)
        self.assertEqual(plan["runtime"]["checkpoint_steps"], [2000, 4000, 6000])
        self.assertEqual(plan["cumulative_steps"], {"2000": 18000, "4000": 20000, "6000": 22000})
        self.assertEqual(plan["evaluation_steps"], {"validation": [2000, 4000, 6000],
                                                    "test": [2000, 4000, 6000]})
        self.assertFalse(config["save_final_model_at_output_root"])
        for stop in (0, 2000, 4000, 6000):
            selected = self.config(arm, "--stop-after-step", str(stop))
            self.assertEqual(selected.get("training_stop_after_step"), stop or None)
            self.assertEqual(RUN.fingerprint(config, {}), RUN.fingerprint(selected, {}))
        for stop in (1, 7550):
            with self.assertRaises(ValueError):
                self.config(arm, "--stop-after-step", str(stop))
        for key, value in (("finetune_init_ckpt_path", RUN.SOURCE),
                           ("learning_rate", 2e-5),
                           ("alpha_loc_aux_schedule_steps", [0, 503]),
                           ("training_checkpoint_steps", [4000, 7550])):
            altered = dict(config, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                RUN.validate_config(altered)

    def test_exp40_1_source_coexists_with_legacy_and_rejects_wrong_identity(self):
        self.source(12000)
        new_source = self.source(16000)
        old_peer = self.root / "outputs/csgo_1b/exp40_s2_P4"
        old_peer.mkdir(parents=True)
        (old_peer / "experiment_plan.json").write_text(json.dumps({
            "experiment": "exp40_s2_P4", "source_checkpoint":
            {"path": RUN.SOURCE, "step": 12000, "sha256": "a" * 64}}))
        with patch.object(RUN, "tensor_header", return_value={"tensor_count": 2830}):
            record = RUN.preflight_stage2_source(self.config("exp40_1_s2_both"))
        self.assertEqual(record["path"], RUN.NEW_SPEC["source"])
        self.assertEqual(record["step"], 16000)
        self.assertEqual(record["sha256"], RUN.digest_file(new_source))
        (new_source.parent / "trainer_state.json").write_text(json.dumps({"global_step": 16000, "max_steps": 16000}))
        with patch.object(RUN, "tensor_header", return_value={}):
            with self.assertRaisesRegex(ValueError, "max_steps=19550"):
                RUN.preflight_stage2_source(self.config("exp40_1_s2_both"))
        bad = self.config("exp40_1_s2_both")
        bad["finetune_init_ckpt_path"] = RUN.SOURCE
        with self.assertRaisesRegex(ValueError, "exp39@16000"):
            RUN.preflight_stage2_source(bad)

    def test_exp40_1_staged_resume_keeps_full_horizon_and_source(self):
        arm = "exp40_1_s2_both"
        ckpt, _, original = self.managed(arm)
        for target in (4000, 6000):
            args = self.args("train", arm, "--resume", "--stop-after-step", str(target))
            commands, plan, _ = RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
            self.assertEqual(option(commands[0], "--max_steps"), "6000")
            self.assertEqual(option(commands[0], "--warmup_steps"), "200")
            self.assertEqual(plan["resume_checkpoint"], RUN.relative(ckpt))
            self.assertEqual(plan["source_checkpoint"], original["source_checkpoint"])
            self.assertEqual(plan["fingerprint"], original["fingerprint"])
        (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 2000, "max_steps": 7550}))
        with self.assertRaisesRegex(ValueError, "wrong exp40 horizon"):
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
        (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 2000, "max_steps": 6000}))
        plan_path = ckpt.parent / "experiment_plan.json"
        plan_path.write_text(json.dumps({**original, "source_checkpoint":
                                         {"path": RUN.SOURCE, "step": 12000, "sha256": "a" * 64}}))
        with self.assertRaisesRegex(ValueError, "source provenance"):
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
        plan_path.write_text(json.dumps(original))
        final = ckpt.parent / "checkpoint-6000"
        final.mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected exp40 checkpoint|Incomplete resume checkpoint"):
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))

    def test_stop_resume_fingerprint_batch_and_assets(self):
        first = self.config()
        no_stop = self.config("exp40_s2_P4", "--stop-after-step", "0")
        self.assertNotIn("training_stop_after_step", no_stop)
        self.assertEqual(RUN.fingerprint(first, {}), RUN.fingerprint(no_stop, {}))
        for stop in (1, 3000, 6000, 7551):
            with self.subTest(stop=stop), self.assertRaises(ValueError):
                self.config("exp40_s2_P4", "--stop-after-step", str(stop))
        full = self.config("exp40_s2_P4", "--asset-mode", "full", "--data-dir", "alternate/full_assets")
        self.assertIsNone(full["benchmark_v2_asset_manifest"])
        self.assertEqual(full["data_dir"], "alternate/full_assets")
        args = self.args("train", "exp40_s2_P4", "--cuda-devices", "0,1", "--micro-batch", "8")
        cmd, plan, _ = RUN.training_plan(args, RUN.resolve_config(args, for_training=True))
        self.assertEqual(option(cmd[0], "--gradient_accumulation_steps"), "8")
        self.assertEqual(plan["runtime"]["source_batch"], 128)
        with self.assertRaises(ValueError):
            args = self.args("train", "exp40_s2_P4", "--cuda-devices", "0,1", "--micro-batch", "3")
            RUN.training_plan(args, RUN.resolve_config(args, for_training=True))

    def test_source_identity_exact_exp39_runtime_and_alpha(self):
        source = self.source()
        with patch.object(RUN, "tensor_header", return_value={"tensor_count": 2830}):
            result = RUN.preflight_stage2_source(self.config("exp40_s2_both"))
        self.assertEqual(result["path"], RUN.SOURCE)
        self.assertEqual(result["sha256"], RUN.digest_file(source))
        self.assertEqual(result["source_max_steps"], 19550)
        with patch.object(RUN, "tensor_header", return_value={}):
            state = source.parent / "trainer_state.json"
            state.write_text(json.dumps({"global_step": 16000, "max_steps": 19550}))
            with self.assertRaisesRegex(ValueError, "global_step=12000"):
                RUN.preflight_stage2_source(self.config())
            state.write_text(json.dumps({"global_step": 12000, "max_steps": 19550}))
            plan_path = self.root / "outputs/csgo_1b/exp39/experiment_plan.json"
            plan = json.loads(plan_path.read_text())
            plan["runtime"]["checkpoint_steps"] = [4000, 8000, 12000]
            plan["fingerprint"] = RUN.fingerprint(RUN.read_yaml(self.root / "outputs/csgo_1b/exp39/resolved_config.yaml"), plan["runtime"])
            plan_path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "runtime differs"):
                RUN.preflight_stage2_source(self.config())
            plan["runtime"]["checkpoint_steps"] = [12000, 16000, 19550]
            plan["fingerprint"] = RUN.fingerprint(RUN.read_yaml(self.root / "outputs/csgo_1b/exp39/resolved_config.yaml"), plan["runtime"])
            plan_path.write_text(json.dumps(plan))
            recipe_path = self.root / "outputs/csgo_1b/exp39/resolved_config.yaml"
            recipe = RUN.read_yaml(recipe_path)
            recipe["alpha_loc_loss"] = 8.0
            recipe_path.write_text(yaml.safe_dump(recipe))
            with self.assertRaisesRegex(ValueError, "fixed recipe differs in alpha_loc_loss"):
                RUN.preflight_stage2_source(self.config())
            recipe["alpha_loc_loss"] = 4.0
            recipe["exp37_experiment"] = "exp37"
            recipe_path.write_text(yaml.safe_dump(recipe))
            with self.assertRaisesRegex(ValueError, "managed exp39"):
                RUN.preflight_stage2_source(self.config())
            wrong = self.config()
            wrong["finetune_init_ckpt_path"] = "outputs/csgo_1b/exp37/checkpoint-12000/model.safetensors"
            with self.assertRaisesRegex(ValueError, "exp39@12000"):
                RUN.preflight_stage2_source(wrong)

    def test_source_hash_binding_siblings_and_own_resume(self):
        source = self.source()
        with patch.object(RUN, "tensor_header", return_value={}):
            record = RUN.preflight_stage2_source(self.config())
        sibling = self.root / "outputs/csgo_1b/exp40_s2_U2"
        sibling.mkdir(parents=True)
        (sibling / "experiment_plan.json").write_text(json.dumps({"experiment": "exp40_s2_U2",
                                                               "source_checkpoint": {**record, "sha256": "b" * 64}}))
        with patch.object(RUN, "tensor_header", return_value={}):
            with self.assertRaisesRegex(ValueError, "sibling"):
                RUN.preflight_stage2_source(self.config())
        (sibling / "experiment_plan.json").write_text(json.dumps({"experiment": "exp40_s2_U2",
                                                               "source_checkpoint": record}))
        with patch.object(RUN, "tensor_header", return_value={}):
            RUN.preflight_stage2_source(self.config())
        (sibling / "experiment_plan.json").unlink()
        ckpt, _, plan = self.managed()
        args = self.args("train", "exp40_s2_P4", "--resume", "--stop-after-step", "0")
        resumed = RUN.resolve_config(args, for_training=True)
        source.unlink()
        _, result, _ = RUN.training_plan(args, resumed)
        self.assertEqual(result["source_checkpoint"], plan["source_checkpoint"])
        self.assertEqual(result["resume_checkpoint"], RUN.relative(ckpt))
        (ckpt / "rng_state.pth").unlink()
        with self.assertRaisesRegex(ValueError, "RNG state"):
            RUN.training_plan(args, resumed)
        (ckpt / "rng_state.pth").touch()
        (ckpt / "scheduler.pt").unlink()
        with self.assertRaisesRegex(ValueError, "optimizer/scheduler"):
            RUN.training_plan(args, resumed)
        (ckpt / "scheduler.pt").touch()
        extra = ckpt.parent / "checkpoint-6000"
        extra.mkdir()
        with self.assertRaisesRegex(ValueError, "Unexpected exp40 checkpoint"):
            RUN.training_plan(args, resumed)

    def test_evaluation_routes_and_disabled_heads(self):
        for step in (4000, 7550):
            for split, expected in (("validation", ["eval_csgo_loc.py", "eval_csgo.py"]),
                                    ("test", ["eval_csgo_loc.py", "eval_csgo.py", "eval_csgo.py"])):
                args = self.args("infer", "exp40_s2_both", "--checkpoint-step", str(step), "--split", split)
                commands, path, config = RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
                self.assertEqual([Path(c[1]).name for c in commands], expected)
                self.assertEqual(option(commands[0], "--test-loc-batch-size"), "32")
                self.assertEqual([option(c, "--test-gen-batch-size") for c in commands[1:]], ["16"] * (len(commands)-1))
                self.assertIn(f"checkpoint-{step}/{split}", str(path))
                self.assertEqual(config["ckpt_path"], f"outputs/csgo_1b/exp40_s2_both/checkpoint-{step}/model.safetensors")
                self.assertEqual(config["benchmark_v2_split"], "seen_validation" if split == "validation" else "seen_discrete_test")
                self.assertFalse(config["is_loc_aux_loss"])
                self.assertFalse(config["is_aux_loc_combined_em_unc_loss"])
                self.assertFalse(config["is_loc_perception_loss"])
                snapshots = RUN.evaluation_snapshots(args, path, config)
                self.assertEqual(len(snapshots), len(commands))
        args = self.args("infer", "exp40_s2_U2", "--checkpoint-step", "final", "--split", "validation")
        self.assertIn("checkpoint-7550", str(RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))[1]))
        args = self.args("infer", "exp40_s2_U2", "--checkpoint-step", "4000", "--split", "validation", "--task", "gen_continuous")
        with self.assertRaisesRegex(ValueError, "Continuous generation requires"):
            RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
        args = self.args("metrics", "exp40_s2_U2", "--checkpoint-step", "4000", "--split", "validation", "--task", "gen")
        commands, _, _ = RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
        self.assertEqual(len(commands), 11)
        self.assertTrue(all("seen_validation" in cmd for cmd in commands))

    def test_exp40_1_evaluation_nodes_and_final_provenance(self):
        arm = "exp40_1_s2_both"
        for step in (2000, 4000, 6000):
            for split, count in (("validation", 2), ("test", 3)):
                with self.subTest(step=step, split=split):
                    args = self.args("infer", arm, "--checkpoint-step", str(step), "--split", split)
                    commands, path, config = RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
                    self.assertEqual(len(commands), count)
                    self.assertIn(f"checkpoint-{step}/{split}", str(path))
                    self.assertEqual(option(commands[0], "--test-loc-batch-size"), "32")
                    self.assertTrue(all(option(c, "--test-gen-batch-size") == "16" for c in commands[1:]))
                    self.assertFalse(config["is_loc_perception_loss"])
                    self.assertFalse(config["is_loc_aux_loss"])
                    self.assertFalse(config["is_aux_loc_combined_em_unc_loss"])
                    self.assertEqual(len(RUN.evaluation_snapshots(args, path, config)), count)
                    metric_args = self.args("metrics", arm, "--checkpoint-step", str(step), "--split", split)
                    metrics, _, _ = RUN.evaluation_plan(metric_args, RUN.resolve_config(metric_args, for_training=False))
                    self.assertEqual(len(metrics), 11 if split == "validation" else 22)
        final_args = self.args("infer", arm, "--checkpoint-step", "final", "--split", "validation")
        self.assertIn("checkpoint-6000", str(RUN.evaluation_plan(
            final_args, RUN.resolve_config(final_args, for_training=False))[1]))
        old_step = self.args("infer", arm, "--checkpoint-step", "7550")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            RUN.evaluation_plan(old_step, RUN.resolve_config(old_step, for_training=False))

        ckpt, _, plan = self.managed(arm, 6000)
        executed = self.args("infer", arm, "--checkpoint-step", "final", "--execute")
        RUN.evaluation_plan(executed, RUN.resolve_config(executed, for_training=False))
        (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 6000, "max_steps": 7550}))
        with self.assertRaisesRegex(ValueError, "wrong Trainer step/horizon"):
            RUN.evaluation_plan(executed, RUN.resolve_config(executed, for_training=False))
        (ckpt / "trainer_state.json").write_text(json.dumps({"global_step": 6000, "max_steps": 6000}))
        plan_path = ckpt.parent / "experiment_plan.json"
        plan_path.write_text(json.dumps({**plan, "source_checkpoint":
                                         {"path": RUN.SOURCE, "step": 12000, "sha256": "a" * 64}}))
        with self.assertRaisesRegex(ValueError, "source provenance"):
            RUN.evaluation_plan(executed, RUN.resolve_config(executed, for_training=False))

    def test_exp40_1_metrics_batch_provenance(self):
        arm = "exp40_1_s2_both"
        self.managed(arm)
        manifest_file = self.root / "data/csgo_benchmark_v2/benchmark_manifest.json"
        shutil.copyfile(REPO / "data/csgo_benchmark_v2/benchmark_manifest.json", manifest_file)
        args = ["--experiment", arm, "--checkpoint-step", "2000", "--split", "validation",
                "--task", "localization", "--execute"]
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(["infer", *args]), 0)
            launch.assert_called_once()
        output = self.root / f"outputs_loc/benchmark_v2/{arm}/checkpoint-2000/validation/seed_42/infer_bs32"
        config_path = output / "evaluation_config.yaml"
        config = RUN.read_yaml(config_path)
        manifest = {"config_path": str(config_path.resolve()), "benchmark_v2_manifest": str(manifest_file),
                    "benchmark_v2_split": "seen_validation", "maps": RUN.MAPS, "sample_count": 5000,
                    "checkpoint": str(RUN.path_in_repo(config["ckpt_path"])),
                    "ckpt_path": str(RUN.path_in_repo(config["ckpt_path"])), "seed": 42,
                    "benchmark_v2_support_seed": None, "benchmark_v2_shots_per_map": None,
                    "inference_execution": execution_contract("loc", 32)}
        manifest_path = output / "inference_manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        metric = {"XY_Dist": 1.0, "Z_Dist": 2.0, "Pitch_Dist": 3.0, "Yaw_Dist": 4.0}
        summary = RUN.aggregates.build_localization_summary(
            manifest=manifest_file, split="seen_validation", maps=RUN.MAPS,
            per_map={name: metric for name in RUN.MAPS}, metrics_macro_map=metric,
            inference_provenance={"path": str(manifest_path), "payload": manifest},
            checkpoint=manifest["checkpoint"], seed=42, support_seed=None,
            shots_per_map=None, sample_count=5000)
        (output / "benchmark_csgo_v2_loc.json").write_text(json.dumps(summary))
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(["metrics", *args]), 0)
            launch.assert_not_called()
        manifest["inference_execution"] = execution_contract("loc", 1)
        manifest_path.write_text(json.dumps(manifest))
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
            self.assertEqual(RUN.main(["metrics", *args]), 1)
            launch.assert_not_called()

    def test_batch_one_configs_are_isolated_by_route(self):
        args = self.args("infer", "exp40_s2_both", "--checkpoint-step", "4000", "--task", "all",
                         "--test-loc-batch-size", "1", "--test-gen-batch-size", "1")
        commands, path, config = RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
        snapshots = RUN.evaluation_snapshots(args, path, config)
        self.assertEqual(len(snapshots), 3)
        config_paths = [RUN.path_in_repo(option(command, "--csgo_config")) for command in commands]
        self.assertEqual(set(config_paths), set(snapshots))
        for config_path, command in zip(config_paths, commands):
            self.assertEqual(config_path.parent, RUN.path_in_repo(option(command, "--output_dir")))
        continuous = [value for key, value in snapshots.items() if key.parent.name == "continuous"]
        self.assertEqual(continuous[0]["benchmark_v2_split"], "seen_continuous")

    def test_execute_evaluation_requires_managed_checkpoint_and_provenance(self):
        ckpt, config, plan = self.managed()
        args = self.args("infer", "exp40_s2_P4", "--checkpoint-step", "4000", "--execute")
        RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
        (ckpt.parent / "experiment_plan.json").write_text(json.dumps({**plan, "source_checkpoint": None}))
        with self.assertRaisesRegex(ValueError, "source provenance"):
            RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
        (ckpt.parent / "experiment_plan.json").write_text(json.dumps(plan))
        args = self.args("infer", "exp40_s2_P4", "--checkpoint-step", "final", "--execute")
        with self.assertRaises(ValueError):
            RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))
        final = ckpt.parent / "checkpoint-7550"
        final.mkdir()
        (final / "trainer_state.json").write_text(json.dumps({"global_step": 7550, "max_steps": 7550}))
        (final / "model.safetensors").touch()
        RUN.evaluation_plan(args, RUN.resolve_config(args, for_training=False))

    def test_read_only_default_and_executed_batch_provenance(self):
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(["train", "--experiment", "exp40_s2_P4"]), 0)
            self.assertEqual(RUN.main(["infer", "--experiment", "exp40_s2_P4", "--checkpoint-step", "final"]), 0)
            self.assertEqual(RUN.main(["metrics", "--experiment", "exp40_s2_P4", "--checkpoint-step", "4000"]), 0)
            launch.assert_not_called()
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")))
        self.managed()
        manifest_file = self.root / "data/csgo_benchmark_v2/benchmark_manifest.json"
        shutil.copyfile(REPO / "data/csgo_benchmark_v2/benchmark_manifest.json", manifest_file)
        args = ["--experiment", "exp40_s2_P4", "--checkpoint-step", "4000", "--split", "validation",
                "--task", "localization", "--execute"]
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(["infer", *args]), 0)
            launch.assert_called_once()
        output = self.root / "outputs_loc/benchmark_v2/exp40_s2_P4/checkpoint-4000/validation/seed_42/infer_bs32"
        config_path = output / "evaluation_config.yaml"
        config = RUN.read_yaml(config_path)
        manifest = {"config_path": str(config_path.resolve()), "benchmark_v2_manifest": str(manifest_file),
                    "benchmark_v2_split": "seen_validation", "maps": RUN.MAPS, "sample_count": 5000,
                    "checkpoint": str(RUN.path_in_repo(config["ckpt_path"])),
                    "ckpt_path": str(RUN.path_in_repo(config["ckpt_path"])), "seed": 42,
                    "benchmark_v2_support_seed": None, "benchmark_v2_shots_per_map": None,
                    "inference_execution": execution_contract("loc", 32)}
        manifest_path = output / "inference_manifest.json"
        manifest_path.write_text(json.dumps(manifest))
        metric = {"XY_Dist": 1.0, "Z_Dist": 2.0, "Pitch_Dist": 3.0, "Yaw_Dist": 4.0}
        summary = RUN.aggregates.build_localization_summary(
            manifest=manifest_file, split="seen_validation", maps=RUN.MAPS,
            per_map={name: metric for name in RUN.MAPS}, metrics_macro_map=metric,
            inference_provenance={"path": str(manifest_path), "payload": manifest},
            checkpoint=manifest["checkpoint"], seed=42, support_seed=None,
            shots_per_map=None, sample_count=5000)
        (output / "benchmark_csgo_v2_loc.json").write_text(json.dumps(summary))
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()):
            self.assertEqual(RUN.main(["metrics", *args]), 0)
            launch.assert_not_called()
        manifest["inference_execution"] = execution_contract("loc", 1)
        manifest_path.write_text(json.dumps(manifest))
        with patch.object(RUN.subprocess, "run") as launch, patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
            self.assertEqual(RUN.main(["metrics", *args]), 1)
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
