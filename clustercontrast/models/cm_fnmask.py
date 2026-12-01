"""Opt-in CMhard losses and prototype updates for Stage 2."""

from collections import defaultdict

import torch
from torch.nn import functional as F

from .cm import CM_Hybrid, ClusterMemory, cm_hard, cm_hybrid
from .losses import CrossEntropyLabelSmooth


class CMHybridRanked(CM_Hybrid):
    """Update the hard row using a stable rank in ascending similarity."""

    @staticmethod
    def forward(ctx, inputs, targets, features, momentum, ratio):
        ctx.ratio = ratio
        return CM_Hybrid.forward(ctx, inputs, targets, features, momentum)

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        features = ctx.features
        num_clusters = features.size(0) // 2
        grad_inputs = (grad_outputs.mm(features)
                       if ctx.needs_input_grad[0] else None)

        instances_by_cluster = defaultdict(list)
        for instance, index in zip(inputs, targets.tolist()):
            instances_by_cluster[index].append(instance)

        momentum = ctx.momentum
        for index, instances in instances_by_cluster.items():
            batch = torch.stack(instances)
            order = (batch @ features[index]).argsort(stable=True)
            rank = round(ctx.ratio * (len(instances) - 1))
            selected = batch[order[rank]]
            features[index] = (momentum * features[index]
                               + (1 - momentum) * batch.mean(dim=0))
            features[index] /= features[index].norm()
            hard_index = index + num_clusters
            features[hard_index] = (momentum * features[hard_index]
                                    + (1 - momentum) * selected)
            features[hard_index] /= features[hard_index].norm()
        return grad_inputs, None, None, None, None


def cm_hybrid_ranked(inputs, targets, features, momentum=0.5, ratio=0.0):
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("hard update rank ratio must be in [0, 1]")
    if ratio == 0.0:
        return cm_hybrid(inputs, targets, features, momentum)
    return CMHybridRanked.apply(
        inputs, targets, features, torch.Tensor([momentum]).to(inputs.device),
        ratio)


def _smoothed_masked_cross_entropy(criterion, logits, targets, siblings):
    """Distribute smoothing probability only over unmasked columns."""
    log_probs = criterion.logsoftmax(logits)
    allowed = ~siblings
    smoothing = allowed
    if criterion.k > 1:
        topk = torch.argsort(-log_probs, dim=1)[:, :criterion.k]
        smoothing = torch.zeros_like(allowed).scatter_(1, topk, True) & allowed
    weights = torch.zeros_like(log_probs).scatter_(
        1, targets.unsqueeze(1), 1 - criterion.epsilon)
    weights += smoothing * (criterion.epsilon / smoothing.sum(dim=1, keepdim=True))
    return (-weights * log_probs).mean(0).sum()


class SiblingMaskedClusterMemory(ClusterMemory):
    """CMhard memory that omits sibling negatives from cross entropy."""

    def __init__(self, num_features, num_samples, temp=0.05, momentum=0.2,
                 mode="CMhard", hard_weight=0.5, smooth=0, num_instances=16,
                 *, hard_update_rank_ratio=0.0):
        if mode != "CMhard":
            raise ValueError("SiblingMaskedClusterMemory only supports CMhard")
        if not 0.0 <= hard_update_rank_ratio <= 1.0:
            raise ValueError("hard update rank ratio must be in [0, 1]")
        super().__init__(num_features, num_samples, temp=temp, momentum=momentum,
                         mode=mode, hard_weight=hard_weight, smooth=smooth,
                         num_instances=num_instances)
        self.hard_update_rank_ratio = hard_update_rank_ratio
        self.register_buffer("sibling_groups", None, persistent=False)
        self._has_siblings = False

    def set_sibling_groups(self, group_of_cluster):
        if group_of_cluster is None:
            self.sibling_groups = None
            self._has_siblings = False
            return
        groups = torch.as_tensor(
            group_of_cluster, dtype=torch.long, device=self.features.device)
        if groups.shape != (self.num_samples,):
            raise ValueError("expected one sibling group ID per cluster")
        self.sibling_groups = groups.clone()
        self._has_siblings = groups.unique().numel() != self.num_samples

    def _cross_entropy(self, logits, targets, siblings):
        if siblings is None:
            return self.cross_entropy(logits, targets)
        logits = logits.masked_fill(siblings, -1e4)
        if isinstance(self.cross_entropy, CrossEntropyLabelSmooth):
            return _smoothed_masked_cross_entropy(
                self.cross_entropy, logits, targets, siblings)
        return self.cross_entropy(logits, targets)

    def forward(self, inputs, targets, model_name="encoder"):
        ranked = model_name == "encoder" and self.hard_update_rank_ratio != 0.0
        if not ranked and not self._has_siblings:
            return super().forward(inputs, targets, model_name=model_name)

        siblings = None
        if self._has_siblings:
            groups = self.sibling_groups
            ids = torch.arange(self.num_samples, device=groups.device)
            siblings = ((groups[targets][:, None] == groups[None, :])
                        & (ids[None, :] != targets[:, None]))

        inputs = F.normalize(inputs, dim=1).cuda()
        if model_name == "encoder":
            outputs = cm_hybrid_ranked(
                inputs, targets, self.features, self.momentum,
                self.hard_update_rank_ratio)
            outputs /= self.temp
            mean, hard = torch.chunk(outputs, 2, dim=1)
            return 0.5 * (
                self._cross_entropy(hard, targets, siblings)
                + torch.relu(self._cross_entropy(mean, targets, siblings) - 0.2))
        if model_name == "encoder_ema":
            outputs = cm_hard(inputs, targets, self.features_ema,
                              self.momentum, self.num_instances)
            outputs /= self.temp
            out_list = torch.chunk(outputs, self.num_instances, dim=1)
            out = torch.stack(out_list, dim=0)
            neg = torch.max(out, dim=0)[0]
            pos = torch.min(out, dim=0)[0]
            mask = torch.zeros_like(out_list[0]).scatter_(1, targets.unsqueeze(1), 1)
            return self._cross_entropy(mask * pos + (1 - mask) * neg,
                                       targets, siblings)
