"""The pre-registered analysis of ``PROTOCOL_GROUPS.md`` (H5-G): H5 on a split that no
near-duplicate group crosses, and the audit of H5's leaks.

Like :mod:`protocol`, everything here works on arrays: embeddings, labels, the positions of
the pool and test images, each test image's group. It never reads the simulator's manifest,
which holds the classes of the test images: the runner (``run_perception_neu_groups.py``)
reads it and passes the arrays. ``protocol.py``, the code that ran H5, is not edited: the
bootstraps by group are here, and with one image per group they are H5's, draw for draw.

A group is a set of test images that are crops of one region (or one image alone). The
images of a group are not independent, so a bootstrap resamples groups: a group drawn brings
all its images, as many times as it is drawn.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from steeldefect_perception import protocol

#: SHA-256 of the files this analysis is tied to, checked before any head is fitted.
FROZEN = {
    "steeldefect_perception/protocol.py":
        "953f341cebf6c5046eeb6573e81bc1554dbbdcda0194a5f596535143e86a4f59",
    "outputs_perception_neu_summary.json":
        "ccc736b7414a908dbb9912eaa0829f2c04088418643d2b9798f8899a42d6e2b3",
    "steeldefect_simulator/manifest/neu_images.csv":
        "14209554d9fc637bcfe5dbc3e2539ead7c17b40d439922eabd636d93a3bed509",
    "steeldefect_simulator/manifest/neu_near_duplicates.csv":
        "b2ca2591ed08a1a9b0465fafa64019188f482ec77247c8306f707de2644fec29",
}
#: The readings of the primary interval, fixed before the result.
HOLDS = "H5-G holds: the lower bound is above 0"
NOT_SHOWN = "the gain is not shown on these groups: the interval holds 0"
REVERSED = "EfficientNet-B0 does better: the upper bound is below 0"
#: The level of the per-set McNemar tests.
MCNEMAR_LEVEL = 0.05
#: A temperature this close to the search's lower bound is counted as sitting on it.
TEMPERATURE_FLOOR = 0.05
ECE_TARGET = 0.05


def group_members(groups: Sequence) -> List[np.ndarray]:
    """The positions of each group's images, the groups numbered by their first image in
    the order given (whatever their names), each group's positions ascending."""
    groups = np.asarray(groups)
    if groups.ndim != 1:
        raise ValueError("one group name per test image is needed, as a 1-D sequence")
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=int)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    codes = rank[inverse]
    return [np.flatnonzero(codes == k) for k in range(len(first))]


def _check(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, groups: Sequence) -> None:
    if pred_a.shape != pred_b.shape or pred_a.ndim != 2 or pred_a.shape[1] != len(y):
        raise ValueError(f"predictions {pred_a.shape} and {pred_b.shape} for {len(y)} images")
    if np.ndim(groups) != 1 or len(groups) != len(y):
        raise ValueError(f"{np.shape(groups)} group names for {len(y)} test images")


def two_way_bootstrap_by_group(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray,
                               n_classes: int, groups: Sequence,
                               B: int = protocol.BOOTSTRAP_B, seed: int = protocol.BOOTSTRAP_SEED,
                               alpha: float = 0.05) -> Dict[str, Any]:
    """Δ̄, the mean over labeled sets of macro-F1(A) − macro-F1(B), and its interval when
    the test images come in groups.

    Each replicate draws, from one generator, the D set indices, then G group indices over
    all classes together; its images are those of the groups drawn, in the order drawn. The
    bounds are the (B + 1)p-th of the B replicates. With one image per group these are the
    draws, and the result, of :func:`protocol.two_way_bootstrap`.
    """
    pred_a, pred_b, y = np.asarray(pred_a), np.asarray(pred_b), np.asarray(y)
    _check(pred_a, pred_b, y, groups)
    members = group_members(groups)
    D, G = pred_a.shape[0], len(members)
    delta = (protocol.macro_f1_rows(pred_a, y, n_classes)
             - protocol.macro_f1_rows(pred_b, y, n_classes))
    rng = np.random.default_rng(seed)
    replicates, sizes = np.empty(B), np.empty(B, dtype=int)
    for b in range(B):
        rows, picked = rng.integers(0, D, D), rng.integers(0, G, G)
        cols = np.concatenate([members[k] for k in picked])
        replicates[b] = np.mean(protocol.macro_f1_rows(pred_a[rows][:, cols], y[cols], n_classes)
                                - protocol.macro_f1_rows(pred_b[rows][:, cols], y[cols],
                                                         n_classes))
        sizes[b] = len(cols)
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], method="weibull")
    return {"estimate": float(delta.mean()), "ci_low": float(low), "ci_high": float(high),
            "per_set": delta.tolist(), "B": B, "seed": seed, "alpha": alpha,
            "unit": "group", "groups": G, "replicates_mean": float(replicates.mean()),
            "replicate_images_min": int(sizes.min()), "replicate_images_max": int(sizes.max()),
            "replicate_images_mean": float(sizes.mean())}


def two_way_bootstrap_ece_by_group(probs: np.ndarray, y: np.ndarray, groups: Sequence,
                                   n_bins: int = protocol.ECE_BINS,
                                   B: int = protocol.BOOTSTRAP_B,
                                   seed: int = protocol.BOOTSTRAP_SEED,
                                   alpha: float = 0.05) -> Dict[str, Any]:
    """The mean ECE over labeled sets and its basic interval, the test groups resampled as
    in :func:`two_way_bootstrap_by_group`; ``probs`` is D x N x K."""
    probs, y = np.asarray(probs), np.asarray(y)
    if probs.ndim != 3 or probs.shape[1] != len(y):
        raise ValueError(f"probabilities {probs.shape} for {len(y)} images")
    if np.ndim(groups) != 1 or len(groups) != len(y):
        raise ValueError(f"{np.shape(groups)} group names for {len(y)} test images")
    members = group_members(groups)
    D, G = probs.shape[0], len(members)
    rng = np.random.default_rng(seed)
    replicates = np.empty(B)
    for b in range(B):
        rows, picked = rng.integers(0, D, D), rng.integers(0, G, G)
        cols = np.concatenate([members[k] for k in picked])
        replicates[b] = np.mean([protocol.expected_calibration_error(probs[r][cols], y[cols],
                                                                     n_bins) for r in rows])
    q_low, q_high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], method="weibull")
    estimate = float(np.mean([protocol.expected_calibration_error(probs[d], y, n_bins)
                              for d in range(D)]))
    return {"estimate": estimate, "ci_low": float(2 * estimate - q_high),
            "ci_high": float(2 * estimate - q_low), "replicates_mean": float(replicates.mean()),
            "B": B, "seed": seed, "alpha": alpha, "unit": "group", "groups": G}


def fit_and_score(embeddings: Mapping[str, np.ndarray], y: np.ndarray,
                  draws: Sequence[np.ndarray], test: Sequence[int], n_classes: int
                  ) -> Dict[str, Dict[str, Any]]:
    """Per embedding and labeled set: the head of ``PROTOCOL.md`` fitted on the set, its
    predictions on the test images (D x N), its probabilities scaled by the temperature
    cross-validated within the set (D x N x K), the temperatures, and the per-set macro-F1,
    ECE and Brier score before and after scaling: what :func:`protocol.evaluate` computes
    before its analyses, kept whole."""
    y = np.asarray(y)
    test = np.asarray(test)
    y_test = y[test]
    out: Dict[str, Dict[str, Any]] = {}
    for name, X in embeddings.items():
        X = np.asarray(X, dtype=np.float64)
        preds, scaled_probs, temps = [], [], []
        ece_raw, ece_t, brier_raw, brier_t = [], [], [], []
        for d, labeled in enumerate(draws):
            head = protocol.fit_head(X[labeled], y[labeled])
            logits = protocol.class_logits(head, X[test], n_classes)
            temperature = protocol.cross_validated_temperature(X[labeled], y[labeled],
                                                               n_classes, seed=d)
            raw, scaled = protocol.softmax(logits), protocol.softmax(logits, temperature)
            preds.append(raw.argmax(axis=1))
            scaled_probs.append(scaled)
            temps.append(temperature)
            ece_raw.append(protocol.expected_calibration_error(raw, y_test))
            ece_t.append(protocol.expected_calibration_error(scaled, y_test))
            brier_raw.append(protocol.brier_score(raw, y_test))
            brier_t.append(protocol.brier_score(scaled, y_test))
        preds = np.vstack(preds)
        out[name] = {"predictions": preds, "scaled_probs": np.stack(scaled_probs),
                     "temperature": temps,
                     "macro_f1": protocol.macro_f1_rows(preds, y_test, n_classes).tolist(),
                     "ece": ece_raw, "ece_scaled": ece_t, "brier": brier_raw,
                     "brier_scaled": brier_t}
    return out


def representatives(image_ids: Sequence[str], groups: Sequence) -> np.ndarray:
    """The position of one image per group, the one with the smallest ``image_id``, the
    positions ascending."""
    image_ids = np.asarray(image_ids)
    if len(image_ids) != len(np.asarray(groups)):
        raise ValueError("one image_id and one group per test image are needed")
    picked = [int(m[np.argmin(image_ids[m])]) for m in group_members(groups)]
    return np.sort(np.asarray(picked, dtype=int))


def reading(ci_low: float, ci_high: float) -> str:
    """One of the three readings fixed in the protocol."""
    if ci_low > 0.0:
        return HOLDS
    return REVERSED if ci_high < 0.0 else NOT_SHOWN


def analyse(scores: Mapping[str, Mapping[str, Any]], y_test: np.ndarray, groups: Sequence,
            image_ids: Sequence[str], n_classes: int, primary: Tuple[str, str]
            ) -> Dict[str, Any]:
    """The analyses of H5-G on the heads' scores (:func:`fit_and_score`): the primary
    comparison by group, the same on one image per group, McNemar on those images, the
    calibration with its interval by group, and H5's interval by image beside the primary."""
    y_test = np.asarray(y_test)
    a, b = primary
    pred_a, pred_b = scores[a]["predictions"], scores[b]["predictions"]
    by_group = two_way_bootstrap_by_group(pred_a, pred_b, y_test, n_classes, groups)
    per_set = np.asarray(by_group["per_set"])
    rep = representatives(image_ids, groups)
    one = protocol.two_way_bootstrap(pred_a[:, rep], pred_b[:, rep], y_test[rep], n_classes)
    tests = [protocol.mcnemar_exact(pred_a[d, rep] == y_test[rep], pred_b[d, rep] == y_test[rep])
             for d in range(len(pred_a))]
    by_image = protocol.two_way_bootstrap(pred_a, pred_b, y_test, n_classes)
    per_embedding = {}
    for name, s in scores.items():
        interval = two_way_bootstrap_ece_by_group(s["scaled_probs"], y_test, groups)
        temps = np.asarray(s["temperature"], dtype=float)
        per_embedding[name] = {
            "macro_f1": list(s["macro_f1"]), "macro_f1_mean": float(np.mean(s["macro_f1"])),
            "macro_f1_one_image_per_group_mean": float(np.mean(
                protocol.macro_f1_rows(s["predictions"][:, rep], y_test[rep], n_classes))),
            "temperature": [float(t) for t in temps],
            "temperatures_below_1": int((temps < 1.0).sum()),
            "temperatures_at_lower_bound": int((temps <= TEMPERATURE_FLOOR + 1e-3).sum()),
            "ece": list(s["ece"]), "ece_mean": float(np.mean(s["ece"])),
            "ece_scaled": list(s["ece_scaled"]),
            "ece_scaled_mean": float(np.mean(s["ece_scaled"])),
            "ece_scaled_interval": interval, "ece_target": ECE_TARGET,
            "ece_target_met": bool(np.mean(s["ece_scaled"]) < ECE_TARGET),
            "brier": list(s["brier"]), "brier_mean": float(np.mean(s["brier"])),
            "brier_scaled": list(s["brier_scaled"]),
            "brier_scaled_mean": float(np.mean(s["brier_scaled"]))}
    return {
        "primary": {"a": a, "b": b, **by_group, "passed": bool(by_group["ci_low"] > 0.0),
                    "reading": reading(by_group["ci_low"], by_group["ci_high"]),
                    "sets_where_b_is_better": int((per_set < 0).sum()),
                    "largest_deficit": float(max(0.0, -per_set.min()))},
        "one_image_per_group": {"rule": "the image with the smallest image_id of each group",
                                "images": int(len(rep)), "unit": "image", **one},
        "mcnemar": {"images": int(len(rep)), "level": MCNEMAR_LEVEL, "per_set": tests,
                    "sets_favouring_a": sum(t["p_value"] < MCNEMAR_LEVEL
                                            and t["only_a"] > t["only_b"] for t in tests),
                    "sets_favouring_b": sum(t["p_value"] < MCNEMAR_LEVEL
                                            and t["only_b"] > t["only_a"] for t in tests)},
        "interval_by_image": {k: by_image[k] for k in ("estimate", "ci_low", "ci_high", "B",
                                                       "seed", "alpha")} | {"unit": "image"},
        "per_embedding": per_embedding,
    }


def without_partners(pred_a: np.ndarray, pred_b: np.ndarray, y_test: np.ndarray,
                     test: Sequence[int], draws: Sequence[np.ndarray],
                     pairs: Sequence[Tuple[int, int]], n_classes: int) -> Dict[str, Any]:
    """Δ̄ once each labeled set's partners are left out of its test images.

    ``pairs`` are ``(test image, pool image)`` as image positions (the rows of the
    embeddings): for the set d, a test image with a pair to one of the set's images is left
    out. Returns the per-set counts left out, the per-set differences and their mean."""
    pred_a, pred_b, y_test = np.asarray(pred_a), np.asarray(pred_b), np.asarray(y_test)
    test = np.asarray(test)
    column = {int(i): k for k, i in enumerate(test)}
    partners: Dict[int, set] = {}
    for t, p in pairs:
        if int(t) not in column:
            raise ValueError(f"image {t} of a pair is not a test image")
        partners.setdefault(int(t), set()).add(int(p))
    left_out, delta = [], []
    for d, labeled in enumerate(draws):
        labeled_set = set(int(i) for i in labeled)
        keep = np.array([not (partners.get(int(i), set()) & labeled_set) for i in test])
        left_out.append(int((~keep).sum()))
        delta.append(float(protocol.macro_f1_rows(pred_a[d, keep], y_test[keep], n_classes)[0]
                           - protocol.macro_f1_rows(pred_b[d, keep], y_test[keep],
                                                    n_classes)[0]))
    return {"left_out_per_set": left_out, "left_out_min": min(left_out),
            "left_out_max": max(left_out), "left_out_mean": float(np.mean(left_out)),
            "per_set": delta, "estimate": float(np.mean(delta))}


def audit_parts(test: Sequence[int], draws: Sequence[np.ndarray],
                pairs: Sequence[Tuple[int, int]], groups: Sequence) -> np.ndarray:
    """For each labeled set and test image, its part (D x N array of "a", "b", "c"):
    (a) paired, in either direction, with one of the set's labeled images; (b) not paired
    with one, but in the near-duplicate group of one; (c) neither.

    ``pairs`` are the near-duplicate pairs as image positions; ``groups`` gives every
    image's group (all images, in the order of the embeddings' rows)."""
    test = np.asarray(test)
    groups = np.asarray(groups)
    partners: Dict[int, set] = {}
    for i, j in pairs:
        partners.setdefault(int(i), set()).add(int(j))
        partners.setdefault(int(j), set()).add(int(i))
    parts = np.empty((len(draws), len(test)), dtype="<U1")
    for d, labeled in enumerate(draws):
        labeled_set = set(int(i) for i in labeled)
        labeled_groups = set(groups[np.asarray(labeled)].tolist())
        for k, i in enumerate(test):
            if partners.get(int(i), set()) & labeled_set:
                parts[d, k] = "a"
            elif groups[i] in labeled_groups:
                parts[d, k] = "b"
            else:
                parts[d, k] = "c"
    return parts


def audit(predictions: Mapping[str, np.ndarray], y_test: np.ndarray, parts: np.ndarray,
          n_classes: int, class_names: Sequence[str], primary: Tuple[str, str]
          ) -> Dict[str, Any]:
    """What the leaks of an image split were worth, on its own predictions (exploratory).

    Per embedding and part: the right answers and the images, summed over the labeled sets
    (accuracy = right / images), in total and per class; and the mean macro-F1 difference on
    part (c) alone and on parts (b) and (c) together."""
    y_test = np.asarray(y_test)
    a, b = primary
    counts = {p: {"per_set": [int(n) for n in (parts == p).sum(axis=1)],
                  "cases": int((parts == p).sum()),
                  "per_class": {class_names[c]: int(((parts == p) & (y_test[None, :] == c)).sum())
                                for c in range(n_classes)}}
              for p in ("a", "b", "c")}
    accuracy: Dict[str, Dict[str, Any]] = {}
    for name, pred in predictions.items():
        right = np.asarray(pred) == y_test[None, :]
        accuracy[name] = {}
        for p in ("a", "b", "c"):
            inside = parts == p
            per_class = {}
            for c in range(n_classes):
                sel = inside & (y_test[None, :] == c)
                n = int(sel.sum())
                per_class[class_names[c]] = {"right": int((right & sel).sum()), "images": n,
                                             "accuracy": (float((right & sel).sum() / n)
                                                          if n else None)}
            n = int(inside.sum())
            accuracy[name][p] = {"right": int((right & inside).sum()), "images": n,
                                 "accuracy": float((right & inside).sum() / n) if n else None,
                                 "per_class": per_class}

    def difference(keep_parts: Sequence[str]) -> Dict[str, Any]:
        per_set = []
        for d in range(parts.shape[0]):
            keep = np.isin(parts[d], keep_parts)
            per_set.append(float(
                protocol.macro_f1_rows(np.asarray(predictions[a])[d, keep], y_test[keep],
                                       n_classes)[0]
                - protocol.macro_f1_rows(np.asarray(predictions[b])[d, keep], y_test[keep],
                                         n_classes)[0]))
        return {"per_set": per_set, "estimate": float(np.mean(per_set))}

    return {"exploratory": True,
            "parts": {"a": "paired with one of the set's 50 labeled images",
                      "b": "in the group of a labeled image, without a pair",
                      "c": "neither"},
            "counts": counts, "accuracy": accuracy,
            "difference_on_c": difference(["c"]),
            "difference_on_b_and_c": difference(["b", "c"])}
