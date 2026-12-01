import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.nn import functional as F

import _train_agreid_bridge_engine as engine
import experiment_runner as runner
from clustercontrast.aerial_merge import freeze_sibling_groups, frozen_sibling_groups
from clustercontrast.models.cm import ClusterMemory, cm_hybrid
from clustercontrast.models.cm_fnmask import (
    SiblingMaskedClusterMemory, cm_hybrid_ranked)
from scripts import run_all_ablations as batch_runner


class SiblingMaskedMemoryTests(unittest.TestCase):
    def setUp(self):
        for cls in (torch.Tensor, torch.nn.Module):
            cuda = patch.object(cls, "cuda", lambda value, *args, **kwargs: value)
            cuda.start()
            self.addCleanup(cuda.stop)
        self.addCleanup(np.random.set_state, np.random.get_state())

    @staticmethod
    def _memories(num_clusters=3, smooth=0):
        options = dict(mode="CMhard", num_instances=2, temp=0.2, smooth=smooth)
        original = ClusterMemory(4, num_clusters, **options)
        masked = SiblingMaskedClusterMemory(4, num_clusters, **options)
        rng = torch.Generator().manual_seed(4)
        for bank in (original.features, original.features_ema):
            bank.copy_(F.normalize(torch.randn(bank.shape, generator=rng), dim=1))
        masked.load_state_dict(original.state_dict())
        return original, masked

    def test_none_and_singletons_are_bit_exact_in_both_branches(self):
        generator = torch.Generator().manual_seed(7)
        inputs = torch.randn(6, 4, generator=generator)
        targets = torch.tensor([0, 1, 2, 0, 1, 2])
        for groups in (None, [0, 1, 2]):
            for model_name in ("encoder", "encoder_ema"):
                with self.subTest(groups=groups, model_name=model_name):
                    original, masked = self._memories()
                    masked.set_sibling_groups(groups)
                    x1 = inputs.clone().requires_grad_()
                    x2 = inputs.clone().requires_grad_()
                    np.random.seed(9)
                    loss1 = original(x1, targets, model_name=model_name)
                    loss1.backward()
                    rng1 = np.random.get_state()
                    np.random.seed(9)
                    loss2 = masked(x2, targets, model_name=model_name)
                    loss2.backward()
                    rng2 = np.random.get_state()
                    self.assertTrue(torch.equal(loss1, loss2))
                    self.assertTrue(torch.equal(x1.grad, x2.grad))
                    self.assertTrue(torch.equal(original.features, masked.features))
                    self.assertTrue(torch.equal(original.features_ema, masked.features_ema))
                    self.assertEqual(rng1[0], rng2[0])
                    np.testing.assert_array_equal(rng1[1], rng2[1])
                    self.assertEqual(rng1[2:], rng2[2:])

    def test_only_sibling_logits_are_masked_in_each_loss(self):
        original, masked = self._memories()
        masked.set_sibling_groups([0, 0, 1])
        self.assertEqual(dict(masked.named_buffers())["sibling_groups"].dtype,
                         torch.long)
        inputs = torch.eye(4)[:3]
        targets = torch.arange(3)
        siblings = torch.tensor([[False, True, False], [True, False, False],
                                 [False, False, False]])
        original_logits, masked_logits = [], []
        handles = []
        for memory, saved in ((original, original_logits), (masked, masked_logits)):
            handles.append(memory.cross_entropy.register_forward_pre_hook(
                lambda module, args, saved=saved: saved.append(args[0].detach().clone())))
        try:
            for branch, expected_count in (("encoder", 2), ("encoder_ema", 1)):
                original_logits.clear()
                masked_logits.clear()
                original(inputs, targets, model_name=branch)
                masked(inputs, targets, model_name=branch)
                self.assertEqual(len(masked_logits), expected_count)
                for logits, baseline in zip(masked_logits, original_logits):
                    self.assertTrue(torch.equal(logits[~siblings], baseline[~siblings]))
                    self.assertTrue(torch.equal(logits.diag(), baseline.diag()))
                    probabilities = logits.softmax(dim=1)
                    self.assertEqual(torch.count_nonzero(probabilities[siblings]).item(), 0)
        finally:
            for handle in handles:
                handle.remove()
        masked.set_sibling_groups(None)
        self.assertIsNone(masked.sibling_groups)
        self.assertTrue(torch.equal(masked(inputs, targets), original(inputs, targets)))

    def test_smoothing_assigns_no_mass_to_siblings(self):
        _, masked = self._memories(num_clusters=2, smooth=0.1)
        masked.set_sibling_groups([0, 0])
        inputs = torch.eye(4)[:2]
        targets = torch.arange(2)
        for branch in ("encoder", "encoder_ema"):
            self.assertEqual(masked(inputs, targets, model_name=branch).item(), 0.0)

    def test_epoch_memory_initialization_and_sibling_statistics(self):
        args = SimpleNamespace(temp=0.2, momentum=0.2, smooth=0,
                               num_instances=2, hard_update_rank_ratio=0.0)
        model = SimpleNamespace(module=SimpleNamespace(num_features=4))
        labels = np.array([0, 1, 1, 2, -1])
        features = torch.cat((torch.eye(4), torch.ones(1, 4)))
        np.random.seed(6)
        original, original_centers, _ = engine._create_hard_memory(
            model, args, labels, features, features)
        np.random.seed(6)
        masked, centers, count = engine._create_hard_memory_masked(
            model, args, labels, features, features)
        self.assertTrue(torch.equal(centers, original_centers))
        self.assertTrue(torch.equal(masked.features, original.features))
        self.assertTrue(torch.equal(masked.features_ema, original.features_ema))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            engine._configure_aerial_fn_mask(
                masked, {2: 1, 0: 0, 1: 0}, labels, count, 3)
        self.assertEqual(masked.sibling_groups.tolist(), [0, 0, 1])
        self.assertIn("groups>=2=1, fragments_in_groups=2, images_in_groups=3 (60.0%)",
                      output.getvalue())


class RankedHardUpdateTests(unittest.TestCase):
    def test_rank_zero_matches_legacy_forward_gradients_and_memory(self):
        generator = torch.Generator().manual_seed(12)
        features = F.normalize(torch.randn(4, 3, generator=generator), dim=1)
        ranked_features = features.clone()
        inputs = F.normalize(torch.randn(5, 3, generator=generator), dim=1)
        targets = torch.tensor([1, 0, 1, 0, 1])
        x1 = inputs.clone().requires_grad_()
        x2 = inputs.clone().requires_grad_()
        original = cm_hybrid(x1, targets, features, momentum=0.4)
        ranked = cm_hybrid_ranked(x2, targets, ranked_features, momentum=0.4,
                                  ratio=0.0)
        original.sum().backward()
        ranked.sum().backward()
        self.assertTrue(torch.equal(original, ranked))
        self.assertTrue(torch.equal(x1.grad, x2.grad))
        self.assertTrue(torch.equal(features, ranked_features))

    def test_rank_half_updates_hard_prototype_with_median_sample(self):
        features = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        inputs = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]],
                              requires_grad=True)
        cm_hybrid_ranked(inputs, torch.zeros(3, dtype=torch.long), features,
                         momentum=0.0, ratio=0.5).sum().backward()
        self.assertTrue(torch.allclose(features[0], F.normalize(
            inputs.detach().mean(dim=0), dim=0)))
        self.assertTrue(torch.allclose(features[1], inputs[2]))


class FrozenSiblingGroupsTests(unittest.TestCase):
    def test_minus_one_uses_the_legacy_assignment_and_log(self):
        labels = np.array([0, 1, 1, 2, -1])
        groups = {2: 1, 0: 3, 1: 3}
        legacy, default = Mock(), Mock()
        legacy_log, default_log = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(legacy_log):
            engine._configure_aerial_fn_mask(legacy, groups, labels, 3, 2)
        with contextlib.redirect_stdout(default_log):
            frozen = engine._configure_epoch_aerial_fn_mask(
                default, groups, labels, 3, 2, -1, None)
        default.set_sibling_groups.assert_called_once_with([3, 3, 1])
        self.assertEqual(default.mock_calls, legacy.mock_calls)
        self.assertEqual(default_log.getvalue(), legacy_log.getvalue())
        self.assertIsNone(frozen)

    def test_freezes_by_image_and_keeps_only_eligible_current_siblings(self):
        labels = np.array([0, 0, 1, 1, 2, 2, -1])
        initial = {0: 7, 1: 7, 2: 8}
        frozen = freeze_sibling_groups(labels, initial)
        np.testing.assert_array_equal(frozen, [7, 7, 7, 7, -1, -1, -1])
        renumbered = np.array([2, 2, 0, 0, 1, 1, -1])
        current = {2: 4, 1: 4, 0: 4}
        mask_groups = frozen_sibling_groups(renumbered, current, frozen)
        self.assertEqual(mask_groups[0], mask_groups[2])
        self.assertNotEqual(mask_groups[0], mask_groups[1])
        current[2] = 5
        mask_groups = frozen_sibling_groups(renumbered, current, frozen)
        self.assertEqual(len(set(mask_groups.values())), 3)

    def test_majority_uses_all_fragment_images_and_accepts_exactly_half(self):
        labels = [0, 0, 0, 1, 1, 2, 2, 3, 3]
        frozen = [7, -1, -1, 7, -1, 7, 7, 9, 9]
        groups = frozen_sibling_groups(labels, dict.fromkeys(range(4), 8), frozen)
        self.assertEqual(groups[1], groups[2])
        self.assertEqual(len({groups[0], groups[1], groups[3]}), 3)

    def test_freeze_epoch_transition_and_gt_counts(self):
        labels = np.array([0, 0, 1, 1, 2, 2, -1])
        initial = {0: 7, 1: 7, 2: 8}
        memory = Mock()
        output = io.StringIO()
        names = ["P{:04d}T00001A0C0F{}.jpg".format(pid, index)
                 for index, pid in enumerate([1, 1, 1, 1, 2, 2])] + ["outlier.jpg"]
        with contextlib.redirect_stdout(output):
            frozen = engine._configure_epoch_aerial_fn_mask(
                memory, initial, labels, 3, 0, 1, None)
            self.assertIsNone(frozen)
            np.testing.assert_array_equal(
                memory.set_sibling_groups.call_args.args[0], [7, 7, 8])
            frozen = engine._configure_epoch_aerial_fn_mask(
                memory, initial, labels, 3, 1, 1, frozen)
            persisted = engine._configure_epoch_aerial_fn_mask(
                memory, {0: 4, 1: 4, 2: 4}, np.array([2, 2, 0, 0, 1, 1, -1]),
                3, 2, 1, frozen, names=names)
        self.assertIs(persisted, frozen)
        np.testing.assert_array_equal(
            memory.set_sibling_groups.call_args.args[0], [0, 1, 0])
        self.assertIn("Aerial FN mask (frozen@1) epoch 2: masked_groups=1, "
                      "fragments=2, images=4 (57.1%)", output.getvalue())
        self.assertIn("[GT FN mask] pair_precision=1.000000, masked_pairs=1",
                      output.getvalue())


class HardMemoryRunnerTests(unittest.TestCase):
    fn_args = [
        "--aerial-merge", "threshold", "--aerial-merge-scope", "association",
        "--aerial-merge-fn-mask", "--bridge-ratio", "1.0",
    ]

    def test_engine_rejects_fn_mask_without_required_merge_setup(self):
        parser = engine.build_parser()
        base = ["--stage1-checkpoint", "X", "--aerial-merge-fn-mask"]
        for options in ([], ["--aerial-merge", "threshold"],
                        ["--aerial-merge", "adaptive",
                         "--aerial-merge-scope", "association"]):
            with self.subTest(options=options), self.assertRaisesRegex(
                    ValueError, "--aerial-merge-fn-mask requires"):
                engine._validate_args(parser.parse_args(base + options))

    def test_runner_stage2_suffix_and_engine_options(self):
        base = ["--experiment", "bridge", "--bgm-fallback", "nearest",
                "--eps", "0.6", "--dry-run"]
        args = runner.build_parser().parse_args(base + self.fn_args)
        runner.validate_args(args)
        self.assertEqual(runner.default_log_names(args)[1],
                         "agreid_dt_bridge_d0_b1_nnfb_am0.7asfn_channel_off_s2_seed1_eps0.6")
        self.assertNotIn("--aerial-merge-fn-mask", runner.build_stage1_command(args))
        for extra, suffix in (([], "am0.7asfn"), (["--hard-update-rank-ratio", "0.5"],
                                                 "am0.7asfn_hr0.5")):
            args = runner.build_parser().parse_args(base + self.fn_args + extra)
            command = runner.build_stage2_command(args, "X")
            parsed = engine.build_parser().parse_args(command[2:])
            engine._validate_args(parsed)
            self.assertTrue(parsed.aerial_merge_fn_mask)
            self.assertEqual(parsed.hard_update_rank_ratio, 0.5 if extra else 0.0)
            self.assertIn(suffix + "_channel_off", runner.default_log_names(args)[1])

    def test_rank_only_and_batch_passthrough(self):
        rank = ["--hard-update-rank-ratio", "0.5"]
        args = runner.build_parser().parse_args(
            ["--experiment", "bridge", "--dry-run"] + rank)
        runner.validate_args(args)
        self.assertIn("_b1_hr0.5_channel_off", runner.default_log_names(args)[1])
        with patch.object(batch_runner, "run") as run:
            batch_runner.main(["--experiments", "bridge", "--dry-run"]
                              + self.fn_args + rank)
        stage1, stage2 = (call.args[0] for call in run.call_args_list)
        for flag in ("--aerial-merge-fn-mask", "--hard-update-rank-ratio"):
            self.assertNotIn(flag, stage1)
            self.assertIn(flag, stage2)

    def test_runner_freeze_name_passthrough_and_default(self):
        base = ["--experiment", "bridge", "--bgm-fallback", "nearest",
                "--eps", "0.6", "--dry-run"] + self.fn_args
        parser = runner.build_parser()
        default = parser.parse_args(base)
        explicit_default = parser.parse_args(base + ["--fn-mask-freeze-epoch", "-1"])
        legacy_name = "agreid_dt_bridge_d0_b1_nnfb_am0.7asfn_channel_off_s2_seed1_eps0.6"
        self.assertEqual(default.fn_mask_freeze_epoch, -1)
        self.assertEqual(runner.default_log_names(default)[1], legacy_name)
        self.assertEqual(runner.default_log_names(default),
                         runner.default_log_names(explicit_default))
        legacy_command = runner.build_stage2_command(default, "X")
        self.assertEqual(legacy_command,
                         runner.build_stage2_command(explicit_default, "X"))
        self.assertNotIn("--fn-mask-freeze-epoch", legacy_command)

        freeze = ["--fn-mask-freeze-epoch", "0"]
        args = parser.parse_args(base + freeze)
        runner.validate_args(args)
        self.assertEqual(runner.default_log_names(args)[1],
                         "agreid_dt_bridge_d0_b1_nnfb_am0.7asfnf0_channel_off_s2_seed1_eps0.6")
        self.assertNotIn(freeze[0], runner.build_stage1_command(args))
        stage2 = runner.build_stage2_command(args, "X")
        self.assertEqual(stage2[stage2.index(freeze[0]) + 1], "0")
        engine_args = engine.build_parser().parse_args(stage2[2:])
        engine._validate_args(engine_args)
        self.assertEqual(engine_args.fn_mask_freeze_epoch, 0)
        with patch.object(batch_runner, "run") as run:
            batch_runner.main(["--experiments", "bridge", "--dry-run"]
                              + self.fn_args + freeze)
        stage1, stage2 = (call.args[0] for call in run.call_args_list)
        self.assertNotIn(freeze[0], stage1)
        self.assertEqual(stage2[stage2.index(freeze[0]) + 1], "0")

    def test_freeze_validation_rejects_invalid_values_and_missing_mask(self):
        runner_parser = runner.build_parser()
        engine_parser = engine.build_parser()
        for parser, validate, base in (
                (runner_parser, runner.validate_args, ["--experiment", "bridge", "--dry-run"]),
                (engine_parser, engine._validate_args, ["--stage1-checkpoint", "X"])):
            with self.assertRaisesRegex(ValueError, "requires --aerial-merge-fn-mask"):
                validate(parser.parse_args(base + ["--fn-mask-freeze-epoch", "0"]))
            with self.assertRaisesRegex(ValueError, "must be >= -1"):
                validate(parser.parse_args(base + self.fn_args
                                           + ["--fn-mask-freeze-epoch", "-2"]))


if __name__ == "__main__":
    unittest.main()
