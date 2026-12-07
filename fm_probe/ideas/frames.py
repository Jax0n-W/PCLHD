"""Evaluation-only temporal metadata audit."""
from collections import defaultdict
from pathlib import Path
import re

import numpy as np

from baseline import SIDES

LIMITS = (1, 5, 10)
RAW = re.compile(r"P\d+T(?P<session>\d+)A[012]C(?P<camera>[023])F(?P<frame>\d+)", re.I)
VIEW = re.compile(r"P\d+_T(?P<session>\d+)_C[012]?(?P<camera>[023])_F(?P<frame>\d+)", re.I)
ALTITUDE_CAMERA = re.compile(r"_C[012][023]_F", re.I)


def frame_group(path):
    original = Path(path).resolve().stem
    match = RAW.fullmatch(original) or VIEW.fullmatch(original)
    if not match:
        return None
    return (match["camera"], match["session"]), int(match["frame"])


def camera_audit(train):
    return {
        side: {
            "images": len(rows),
            "height_prefixed_camera_fields": sum(bool(ALTITUDE_CAMERA.search(Path(path).stem))
                                                  for path, _, _ in rows),
        }
        for side, rows in train.items()
    }


def within_window(groups, limit):
    pairs = []
    for entries in groups.values():
        entries = np.asarray(sorted(entries), dtype=np.int64)
        frames, indexes = entries.T
        minimum = np.searchsorted(frames, frames, side="right")
        maximum = np.searchsorted(frames, frames + limit, side="right")
        counts = maximum - minimum
        if counts.sum():
            left = np.repeat(indexes, counts)
            right = np.concatenate([indexes[a:b] for a, b in zip(minimum, maximum) if a < b])
            pairs.append(np.column_stack((left, right)))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=np.int64)


def cross_cluster_pairs(labels, pairs):
    source = labels[pairs[:, 0]]
    target = labels[pairs[:, 1]]
    different = (source >= 0) & (target >= 0) & (source != target)
    if not different.any():
        return 0, 0
    links = np.sort(np.column_stack((source[different], target[different])), axis=1)
    return int(different.sum()), len(np.unique(links, axis=0))


def audit(train, truth, original, merged):
    rows = []
    for side in SIDES:
        groups = defaultdict(list)
        for index, (path, _, _) in enumerate(train[side]):
            info = frame_group(path)
            if info is not None:
                sequence, frame = info
                groups[sequence].append((frame, index))
        frame_count = sum(map(len, groups.values()))
        for limit in LIMITS:
            pairs = within_window(groups, limit)
            same = pairs[truth[side][pairs[:, 0]] == truth[side][pairs[:, 1]]]
            candidates, unique = cross_cluster_pairs(original[side], pairs)
            links, valid_unique = cross_cluster_pairs(original[side], same)
            _, remaining_unique = cross_cluster_pairs(merged[side], same)
            rows.append(dict(
                view=side, frame_gap=limit, images=len(train[side]), parsed_frames=frame_count,
                camera_session_groups=len(groups), candidate_image_pairs=len(pairs),
                same_id_image_pairs=len(same), same_id_ratio=len(same) / len(pairs) if len(pairs) else None,
                candidate_cross_cluster_image_pairs=candidates, candidate_unique_cluster_pairs=unique,
                same_id_cross_cluster_image_pairs=links, same_id_unique_B0_cluster_pairs=valid_unique,
                same_id_unique_B1_cluster_pairs=remaining_unique,
            ))
    return rows
