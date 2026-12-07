"""Evaluation of directional pseudo-labels and union-of-edges C1 pairs."""
from collections import Counter

import numpy as np
import torch

from baseline import SIDES, ScoreMatrix, prototypes
from evaluate import association, cluster_info


def match(baseline, centers, matrix=None):
    aerial, ground = centers
    if not len(aerial) or not len(ground):
        return {}, {}
    if matrix is None:
        return baseline.module.pclhd_pgm(aerial, ground)
    scores = matrix if len(aerial) > len(ground) else matrix.T
    with ScoreMatrix(scores.contiguous()) as supplied:
        maps = baseline.module.pclhd_pgm(aerial, ground)
    if not supplied.used:
        raise RuntimeError("PGM did not consume the alternative score matrix")
    return maps


def pair_union(maps):
    aerial, ground = maps
    return sorted(set(aerial.items()) | {(a, g) for g, a in ground.items()})


def image_accuracy(labels, truth, mapping, target_id):
    assigned = np.zeros(len(labels), dtype=bool)
    prediction = np.full(len(labels), -1, dtype=np.int64)
    for source, target in mapping.items():
        if source < 0 or target not in target_id:
            raise ValueError("Directional mapping is outside the cluster index")
        members = labels == source
        assigned[members] = True
        identity = target_id[target]
        if identity is not None:
            prediction[members] = identity
    valid = int(assigned.sum())
    correct = int((assigned & (prediction == truth)).sum())
    return dict(images=len(labels), matched_images=valid, correct_images=correct,
                image_accuracy=correct / len(labels), image_coverage=valid / len(labels),
                matched_image_accuracy=correct / valid if valid else None)


class Scoring:
    def __init__(self, labels, truth):
        self.labels = labels
        self.truth = truth
        self.info = [cluster_info(labels[side], truth[side]) for side in SIDES]

    def score(self, maps):
        pairs = pair_union(maps)
        metrics, _ = association(pairs, *(self.truth[side] for side in SIDES), *self.info)
        image_rows = []
        for side, mapping, opposite in zip(SIDES, maps, reversed(self.info)):
            result = image_accuracy(self.labels[side], self.truth[side], mapping, opposite[0])
            image_rows.append(result)
            metrics.update({f"{side}_{key}": value for key, value in result.items()})
        total = sum(row["images"] for row in image_rows)
        matched = sum(row["matched_images"] for row in image_rows)
        correct = sum(row["correct_images"] for row in image_rows)
        metrics.update(images=total, matched_images=matched, correct_images=correct,
                       image_accuracy=correct / total, image_coverage=matched / total,
                       matched_image_accuracy=correct / matched if matched else None)
        return metrics

    def decomposition(self, maps):
        aerial, ground = (side[0] for side in self.info)
        available = {identity for identity in ground.values() if identity is not None}
        counts = Counter()
        for a, g in pair_union(maps):
            if aerial[a] is not None and aerial[a] == ground[g]:
                counts["correct"] += 1
            elif aerial[a] is not None and aerial[a] in available:
                counts["match_cause"] += 1
            else:
                counts["cluster_cause"] += 1
                counts["tied_aerial_errors"] += int(aerial[a] is None)
        errors = counts["cluster_cause"] + counts["match_cause"]
        total = counts["correct"] + errors
        return dict(
            pairs=total, correct=counts["correct"], errors=errors,
            cluster_cause=counts["cluster_cause"], cluster_share=counts["cluster_cause"] / errors if errors else 0,
            match_cause=counts["match_cause"], match_share=counts["match_cause"] / errors if errors else 0,
            tied_aerial_errors=counts["tied_aerial_errors"],
            precision=counts["correct"] / total,
            upper_bound=(counts["correct"] + counts["match_cause"]) / total,
        )

    def ground_clusters(self, maps):
        a_id, g_id = (side[0] for side in self.info)
        incident = Counter()
        hit = Counter()
        for a, g in pair_union(maps):
            incident[g] += 1
            hit[g] += int(a_id[a] is not None and a_id[a] == g_id[g])
        labels, truth = self.labels["ground"], self.truth["ground"]
        rows = []
        for g in sorted(g_id):
            members = truth[labels == g]
            best = Counter(members).most_common(1)[0][1]
            rows.append(dict(cluster=g, images=len(members), purity=best / len(members),
                             tied_dominant=g_id[g] is None, pairs=incident[g], correct_pairs=hit[g],
                             precision=hit[g] / incident[g] if incident[g] else None))
        return rows


def grouped_merge(merge, features, labels):
    new, _, meta = merge.merge_aerial_clusters(
        torch.from_numpy(features["aerial"]), labels["aerial"], mode="threshold", tau=0.7
    )
    return {**labels, "aerial": new}, meta


def centers_for(features, labels):
    return [prototypes(features[side], labels[side]) for side in SIDES]


def expand_merge(merge, labels, grouped, maps, centers):
    groups = merge.fragment_groups(labels["aerial"], grouped["aerial"])
    return merge.translate_group_mappings(groups, *maps, *centers)


def size_bands(rows):
    sizes = [row["images"] for row in rows]
    splits = np.quantile(sizes, (0.25, 0.5, 0.75), method="nearest")
    ranges = ("≤Q1", "Q1–Q2", "Q2–Q3", ">Q3")
    groups = [[] for _ in ranges]
    for row in rows:
        groups[np.searchsorted(splits, row["images"], side="left")].append(row)
    result = []
    for name, group in zip(ranges, groups):
        count = sum(row["pairs"] for row in group)
        correct = sum(row["correct_pairs"] for row in group)
        result.append(dict(
            band=name, q1=int(splits[0]), q2=int(splits[1]), q3=int(splits[2]), clusters=len(group),
            images=sum(row["images"] for row in group), matched_ground_clusters=sum(row["pairs"]>0 for row in group),
            purity_mean=sum(row["purity"] for row in group) / len(group) if group else None,
            pairs=count, correct_pairs=correct, precision=correct / count if count else None,
        ))
    return result
