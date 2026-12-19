import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from scripts.probe_aux_loc_paths import observe
from unilip.model.language_model.unified_unilip import Unified_UniLIP_InternVLForCausalLM
from unilip.train.gradient_diagnostics import ParameterCoordinate


class ToyCombinedAuxLoc(nn.Module):
    _aux_loc_head_modules_for_freeze = Unified_UniLIP_InternVLForCausalLM._aux_loc_head_modules_for_freeze
    _freeze_aux_loc_head_modules = Unified_UniLIP_InternVLForCausalLM._freeze_aux_loc_head_modules
    _restore_module_states = staticmethod(Unified_UniLIP_InternVLForCausalLM._restore_module_states)
    _validate_aux_loc_multisample_branch = Unified_UniLIP_InternVLForCausalLM._validate_aux_loc_multisample_branch
    _collect_aux_loc_candidate_metrics = Unified_UniLIP_InternVLForCausalLM._collect_aux_loc_candidate_metrics
    _reduce_aux_loc_per_sample_loss = Unified_UniLIP_InternVLForCausalLM._reduce_aux_loc_per_sample_loss
    _compute_aux_loc_em_responsibility = staticmethod(
        Unified_UniLIP_InternVLForCausalLM._compute_aux_loc_em_responsibility
    )
    _compute_aux_loc_uncertainty_weight = staticmethod(
        Unified_UniLIP_InternVLForCausalLM._compute_aux_loc_uncertainty_weight
    )
    combined_loss = Unified_UniLIP_InternVLForCausalLM.forward_for_aux_loc_combined_em_unc_loss

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.shared = nn.Parameter(torch.tensor(0.8))
        self.candidate_scale = nn.Parameter(torch.tensor([0.4, -0.5]))
        self.evaluator_only = nn.Parameter(torch.tensor(0.2))
        self.action_dit = nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.action_dit.weight.copy_(torch.eye(3))
        self.dropout = nn.Dropout(0.25)
        self.generated = []
        self.evaluated = []

    def get_model(self):
        return self

    @staticmethod
    def sample_time(size, device):
        return torch.rand(size, device=device)

    @staticmethod
    def sample_noise(shape, device):
        return torch.randn(shape, device=device)

    def _build_aux_loc_candidate_from_flow(self, *, latents, sigmas=None, **kwargs):
        candidate = 1 if sigmas is None else 0
        pixels = latents * self.shared * self.candidate_scale[candidate]
        self.generated.append(pixels)
        return pixels, sigmas

    def _forward_aux_loc_single_step_metrics(
        self, *, pred_pixels_input, loc_time_override, loc_noise_override, **kwargs
    ):
        self.evaluated.append(pred_pixels_input)
        features = checkpoint(
            lambda pixels: self.dropout(pixels * self.shared + self.evaluator_only),
            pred_pixels_input,
            use_reentrant=False,
        )
        target = loc_noise_override + loc_time_override[:, None]
        residual = self.action_dit(features) - target
        weights = torch.ones(residual.shape[0])
        return {
            "weighted_mse": residual.square().mean(dim=-1),
            "weighted_l1": residual.abs().mean(dim=-1),
            "raw_mse": residual.square().mean(dim=-1),
            "raw_l1": residual.abs().mean(dim=-1),
            "residual": residual,
            "weight_from_gen_sigma": weights,
            "timestep_weight": weights,
            "timestep_active_mask": weights,
        }

    def losses(self, seed):
        torch.manual_seed(seed)
        self.generated.clear()
        self.evaluated.clear()
        inputs = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 6 + 0.1
        gen = self.dropout(inputs * self.shared).square().mean()
        aux, stats = self.combined_loss(
            latents=inputs,
            img_hidden_states=None,
            gen_attention_mask=None,
            base_sigmas=0.3,
            base_noisy_latents=None,
            base_noise_pred=None,
            aux_loc_input_ids=None,
            aux_loc_labels=None,
            attention_mask=None,
            und_image_map=None,
            task_id=None,
            return_dict=True,
            actions=inputs,
            loss_mask=None,
        )
        loc = self.action_dit(self.dropout(inputs * self.shared)).square().mean()
        return gen, loc, aux, stats


class AuxLocImageOnlyTests(unittest.TestCase):
    def test_path_probe_measures_the_generator_side_of_the_pixel_boundary(self):
        model = ToyCombinedAuxLoc()
        shared_coordinate = ParameterCoordinate(("shared",), (model.shared,))

        def forward(*, return_loss_tensors):
            gen, loc, aux, _ = model.losses(17)
            return SimpleNamespace(loss_tensors={
                "gen": gen, "loc": loc, "perception": gen.new_zeros(()), "aux_loc": aux,
                "weights": {"gen": 1.0, "loc": 4.0, "perception": 0.0, "aux_loc": 1.0},
            })

        with patch.object(model, "forward", forward):
            standard, diagnostics = observe(model, {}, shared_coordinate, check_freeze=True)
            model.config.aux_loc_gradient_mode = "image_only"
            image_only, _ = observe(model, {}, shared_coordinate, check_freeze=True)
        self.assertGreater(standard["direct"].norm().item(), 0.0)
        self.assertEqual(image_only["direct"].norm().item(), 0.0)
        torch.testing.assert_close(image_only["aux_loc"], standard["image"])
        # Counterfactual EM weights must use the same two candidates and leave U unchanged.
        (record,) = diagnostics["candidate_responsibilities"]
        losses = torch.tensor(record["weighted_mse"])
        self.assertEqual(record["tau"], 1.0)
        torch.testing.assert_close(torch.tensor(record["q"]), (-losses).softmax(dim=1))
        torch.testing.assert_close(torch.tensor(record["q_tau_0.001"]), (-losses / 0.001).softmax(dim=1))

    def test_combined_loss_routes_only_image_gradient_for_both_candidates(self):
        model = ToyCombinedAuxLoc()
        params = tuple(model.parameters())
        gen, loc, aux, stats = model.losses(17)
        candidate_vjp = torch.autograd.grad(aux, model.generated, retain_graph=True)
        expected = torch.autograd.grad(
            model.generated, params, grad_outputs=candidate_vjp, allow_unused=True
        )
        direct = torch.autograd.grad(aux, model.evaluator_only)[0]
        self.assertGreater(direct.abs().item(), 0.0)
        self.assertTrue(all(gradient.abs().sum() > 0 for gradient in candidate_vjp))

        model.config.aux_loc_gradient_mode = "image_only"
        gen_image, loc_image, aux_image, image_stats = model.losses(17)
        torch.testing.assert_close(aux_image, aux, rtol=0, atol=0)
        torch.testing.assert_close(image_stats, stats, rtol=0, atol=0)
        self.assertTrue(model.action_dit.training and model.action_dit.weight.requires_grad)
        for generated, evaluated in zip(model.generated, model.evaluated):
            self.assertTrue(evaluated.is_leaf and evaluated.requires_grad)
            torch.testing.assert_close(evaluated, generated)

        self.assertEqual(len([param for param in params if param.grad is not None]), 0)
        actual = torch.autograd.grad(aux_image, (*params, *model.evaluated), allow_unused=True)
        torch.testing.assert_close(actual[:len(params)], expected)
        self.assertTrue(torch.all(actual[1].abs() > 0), "Both generator candidates receive a gradient.")
        self.assertEqual(actual[-2:], (None, None))
        for standard, image_only in ((gen, gen_image), (loc, loc_image)):
            torch.testing.assert_close(image_only, standard, rtol=0, atol=0)
            torch.testing.assert_close(
                torch.autograd.grad(image_only, params, allow_unused=True),
                torch.autograd.grad(standard, params, allow_unused=True),
                rtol=0, atol=0,
            )

    def test_aux_weight_is_applied_by_outer_backward_and_accumulates(self):
        model = ToyCombinedAuxLoc()
        model.config.aux_loc_gradient_mode = "image_only"
        params = tuple(model.parameters())
        expected = [torch.zeros_like(param) for param in params]
        for seed, weight in ((17, 0.2), (29, 0.4)):
            gen, loc, aux, _ = model.losses(seed)
            loss = (gen + 4 * loc + weight * aux) / 2
            contributions = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            for total, contribution in zip(expected, contributions):
                if contribution is not None:
                    total.add_(contribution)
            loss.backward()

        for param, total in zip(params, expected):
            torch.testing.assert_close(param.grad if param.grad is not None else torch.zeros_like(param), total)
        self.assertIsNone(model.evaluator_only.grad)
        self.assertGreater(model.action_dit.weight.grad.norm().item(), 0.0)

    def test_no_grad_path_keeps_the_loss_value_without_inner_vjp(self):
        model = ToyCombinedAuxLoc()
        with torch.no_grad(), patch("torch.autograd.grad", side_effect=AssertionError("Unexpected VJP")):
            _, _, standard, stats = model.losses(17)
            model.config.aux_loc_gradient_mode = "image_only"
            _, _, image_only, image_stats = model.losses(17)
        torch.testing.assert_close(standard, image_only, rtol=0, atol=0)
        torch.testing.assert_close(stats, image_stats, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
