"""The coil simulator: NEU-DET images placed on simulated coils, with a true severity.

The images and their labels are real; the coils, the positions, the true severity and the
flatness are simulated, and every row says so in its ``source_version``
(:data:`SOURCE_VERSION`; the flatness profiles keep their generator's,
:data:`FLATNESS_SOURCE_VERSION`). The parameters below are the ones ``SIMULATOR.md``
declares, fixed before the simulator first ran on NEU-DET. Conclusions drawn downstream
hold under this simulator; they are not facts about a plant.

**Severity** (:func:`severity_draws`, :func:`severity_rule`), drawn once per image and
independent of any layout: ``clip(base(class) * (0.5 + 0.8 * area) + noise + outlier, 0, 1)``,
the rule of ``datamining/data/generate_synthetic_coils.py``, with ``area`` the union of the
image's annotated boxes over its area, ``noise ~ N(0, 0.04)`` and ``outlier ~ U(0.10, 0.25)``
with probability 0.05, else 0. The bases per NEU class are :data:`BASE_SEVERITY`.

**Layout** of one subset (:func:`layout`), by near-duplicate group (``SIMULATOR.md``,
Amendment 1): the images of one group are crops of one region of a strip, so they sit on one
coil, within :data:`GROUP_SPREAD_M` of the group's position in each direction. Each coil
draws its length and width (uniform in :data:`COIL_LENGTH_M` and :data:`COIL_WIDTH_M`, the
ranges of datamining's generator), a steel grade and a customer (the flatness generator's
lists), a flatness pattern (uniform over its 14 classes) with the seed of its profile,
whether it has a scrap band (:data:`SCRAP_BAND_P`) and the band's length. These draws do not
depend on alpha: the coils of the three layouts are the same coils, holding other images.
In the pool and the test, each coil then draws a class mixture ``p ~ Dirichlet(alpha, ...,
alpha)`` over the six classes and takes groups one at a time (a class drawn with
probabilities ``p`` among the classes that still have groups, a group counted under its
most frequent class, then one of that class's groups) until it holds at least
:data:`IMAGES_PER_COIL` images; the subset's last coil takes the groups left. A large alpha
gives coils close to the subset's mix; a small one, coils of one or two classes; the
realised concentration is reported. The A/B slice has one coil per group, in a random
order, whatever alpha. Group positions follow each class's pattern on its coil
(datamining's placement functions: inclusion and pitted_surface clustered, as its inclusion
and pit; the others uniform). A coil with a scrap band centres it on one of its images,
drawn at random; every image in the band has a true severity of ``max(rule, U(0.65,
0.85))``.

The streams of random numbers are separate (:func:`_rng`): the severity, the coils and each
subset's layout have their own, so that a layout never shifts another's draws.
"""
from __future__ import annotations

import datetime as _dt
import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from flatness_clustering.data import generate_flatness_data as flatness

SOURCE_VERSION = "neu-det-v1+sim-coil-v1"
FLATNESS_SOURCE_VERSION = flatness.SOURCE_VERSION
DATASET = "neu-det-v1"
SEED = 2026
ALPHAS = (0.1, 1.0, 10.0)
IMAGES_PER_COIL = 20
COIL_LENGTH_M = (500.0, 1500.0)
COIL_WIDTH_M = (1.0, 2.0)
SCRAP_BAND_P = 0.15
SCRAP_BAND_LENGTH_M = (8.0, 25.0)
SCRAP_BAND_SEVERITY = (0.65, 0.85)
#: Half the side of the square around its group's position in which an image lies (m).
GROUP_SPREAD_M = 0.1
SEVERITY_NOISE_SD = 0.04
OUTLIER_P = 0.05
OUTLIER_SHIFT = (0.10, 0.25)
#: Base severity per NEU-DET class. inclusion, pitted_surface, rolled-in_scale and scratches
#: take datamining's base of the same defect (inclusion, pit, scale, scratch); crazing, a
#: network of surface cracks, is set above scale and below an edge crack (0.80); patches,
#: a defect of appearance, as a stain (0.20) or orange peel (0.25).
BASE_SEVERITY: Dict[str, float] = {
    "crazing": 0.60, "inclusion": 0.35, "patches": 0.25, "pitted_surface": 0.30,
    "rolled-in_scale": 0.45, "scratches": 0.40,
}
#: Placement of each class on its coil; a class not listed is placed uniformly.
PLACEMENT: Dict[str, str] = {"inclusion": "clustered", "pitted_surface": "clustered"}
#: Points of a flatness profile across and along the coil (the generator's defaults).
FLATNESS_POINTS = (150, 2000)
SUBSET_CODES = {"pool": 0, "ab_slice": 1, "test": 2}
_SEVERITY, _COILS, _LAYOUT = 1, 2, 3


def parameters() -> Dict[str, Any]:
    """The declared parameters as this code holds them (recorded with the manifest)."""
    return {"seed": SEED, "alphas": list(ALPHAS), "images_per_coil": IMAGES_PER_COIL,
            "coil_length_m": list(COIL_LENGTH_M), "coil_width_m": list(COIL_WIDTH_M),
            "scrap_band_p": SCRAP_BAND_P, "scrap_band_length_m": list(SCRAP_BAND_LENGTH_M),
            "scrap_band_severity": list(SCRAP_BAND_SEVERITY),
            "severity_noise_sd": SEVERITY_NOISE_SD, "outlier_p": OUTLIER_P,
            "outlier_shift": list(OUTLIER_SHIFT), "base_severity": dict(BASE_SEVERITY),
            "placement": dict(PLACEMENT), "flatness_points": list(FLATNESS_POINTS),
            "group_spread_m": GROUP_SPREAD_M}


def _rng(seed: int, stream: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng([seed, stream, *keys])


def _alpha_key(alpha: float) -> int:
    return int(round(alpha * 1000))


def severity_draws(n: int, seed: int = SEED) -> Dict[str, np.ndarray]:
    """The noise and the outlier shift of each of ``n`` images, in the images' order."""
    rng = _rng(seed, _SEVERITY)
    noise = rng.normal(0.0, SEVERITY_NOISE_SD, n)
    hit = rng.random(n) < OUTLIER_P
    shift = rng.uniform(*OUTLIER_SHIFT, n)
    return {"noise": np.round(noise, 6), "outlier": np.round(np.where(hit, shift, 0.0), 6)}


def severity_rule(class_names: Sequence[str], area: Sequence[float], noise: Sequence[float],
                  outlier: Sequence[float], base: Dict[str, float] = None) -> np.ndarray:
    """The rule's severity of each image (``base`` lets an analysis permute the bases)."""
    base = base or BASE_SEVERITY
    b = np.array([base[c] for c in class_names])
    value = b * (0.5 + 0.8 * np.asarray(area)) + np.asarray(noise) + np.asarray(outlier)
    return np.round(np.clip(value, 0.0, 1.0), 6)


def coil_ids(subset: str, n: int) -> List[str]:
    short = {"pool": "pool", "ab_slice": "ab", "test": "test"}[subset]
    return [f"sim-{short}-{k:04d}" for k in range(n)]


def coil_draws(subset: str, n_coils: int, seed: int = SEED, disposition: int = 0
               ) -> List[Dict[str, Any]]:
    """What each coil of a subset is, whatever its images: the same for every alpha."""
    rng = _rng(seed, _COILS, SUBSET_CODES[subset], disposition)
    out = []
    for coil_id in coil_ids(subset, n_coils):
        length = float(np.round(rng.uniform(*COIL_LENGTH_M), 3))
        width = float(np.round(rng.uniform(*COIL_WIDTH_M), 3))
        grade = str(flatness.GRADES[rng.integers(len(flatness.GRADES))])
        customer = str(flatness.CUSTOMERS[rng.integers(len(flatness.CUSTOMERS))])
        pattern_id = int(rng.integers(len(flatness.CLASS_NAMES)))
        profile_seed = int(rng.integers(2 ** 62))
        band = bool(rng.random() < SCRAP_BAND_P)
        band_length = float(np.round(rng.uniform(*SCRAP_BAND_LENGTH_M), 3))
        out.append({"coil_id": coil_id, "length_m": length, "width_m": width, "grade": grade,
                    "customer": customer, "flatness_pattern": flatness.CLASS_NAMES[pattern_id],
                    "flatness_class_id": pattern_id, "flatness_profile_seed": profile_seed,
                    "has_scrap_band": band, "scrap_band_length_m": band_length})
    return out


def _positions(rng, pattern: str, n: int, length: float, width: float):
    from datamining.data.generate_synthetic_coils import _PLACEMENT_FN

    xs, ys = _PLACEMENT_FN[pattern](rng, n, length, width)
    return (np.round(np.clip(xs, 0.0, length), 3), np.round(np.clip(ys, 0.0, width), 3))


def _units(groups: Sequence, names: np.ndarray, classes: Sequence[str]) -> List[Dict]:
    """The subset's groups: their images (by position in the subset) and the class each is
    counted under, its most frequent (ties: the first of ``classes``)."""
    groups = np.asarray(groups)
    out = []
    for g in sorted(set(groups.tolist())):
        idx = [int(i) for i in np.flatnonzero(groups == g)]
        counts = [int((names[idx] == c).sum()) for c in classes]
        out.append({"images": idx, "cls": classes[int(np.argmax(counts))]})
    return out


def layout(image_ids: Sequence[str], class_names: Sequence[str], groups: Sequence,
           subset: str, alpha: Optional[float], severity: Sequence[float], seed: int = SEED,
           disposition: int = 0, classes: Sequence[str] = None) -> Dict[str, Any]:
    """Place the images of one subset on its coils, by near-duplicate group.

    ``image_ids``, ``class_names`` and ``groups`` (any label; one per image) describe the
    subset's images; ``severity`` their rule's severities, which a scrap band raises.
    ``classes`` fixes the order of the mixture's components (default: the sorted class
    names). Returns ``{"coils": [...], "images": [...]}``: per coil, the draws of
    :func:`coil_draws` with ``alpha`` (None on the A/B slice), the mixture drawn (None
    likewise), its images and its scrap band; per image, its coil, position, whether a band
    covers it, and its true severity.
    """
    image_ids = list(image_ids)
    names = np.asarray(class_names)
    classes = list(classes) if classes is not None else sorted(set(names.tolist()))
    n = len(image_ids)
    if len(groups) != n or len(severity) != n:
        raise ValueError("one group and one severity per image are needed")
    one_per_coil = subset == "ab_slice"
    if not one_per_coil and (alpha is None or alpha <= 0):
        raise ValueError(f"{subset} needs a concentration alpha > 0, not {alpha}")
    units = _units(groups, names, classes)
    keys = (SUBSET_CODES[subset], disposition) + (() if one_per_coil else (_alpha_key(alpha),))
    rng = _rng(seed, _LAYOUT, *keys)

    members: List[List[int]] = []          # the units of each coil
    mixtures: List[Optional[List[float]]] = []
    if one_per_coil:
        members = [[int(u)] for u in rng.permutation(len(units))]
        mixtures = [None] * len(units)
    else:
        remaining = {c: [int(u) for u in rng.permutation(
            [k for k, unit in enumerate(units) if unit["cls"] == c])] for c in classes}
        while any(remaining.values()):
            p = rng.dirichlet([alpha] * len(classes))
            taken, size = [], 0
            while size < IMAGES_PER_COIL and any(remaining.values()):
                avail = [k for k, c in enumerate(classes) if remaining[c]]
                w = p[avail]
                q = w / w.sum() if w.sum() > 0 else np.full(len(avail), 1.0 / len(avail))
                c = classes[avail[int(rng.choice(len(avail), p=q))]]
                u = remaining[c].pop()
                taken.append(u)
                size += len(units[u]["images"])
            members.append(taken)
            mixtures.append([round(float(v), 6) for v in p])
    coils = coil_draws(subset, len(members), seed, disposition)

    placed: Dict[int, Dict[str, Any]] = {}
    out_coils = []
    for coil, mixture, coil_units in zip(coils, mixtures, members):
        length, width = coil["length_m"], coil["width_m"]
        for c in classes:
            here = [u for u in coil_units if units[u]["cls"] == c]
            if not here:
                continue
            xs, ys = _positions(rng, PLACEMENT.get(c, "uniform"), len(here), length, width)
            for u, x, y in zip(here, xs, ys):
                for i in units[u]["images"]:
                    dx, dy = rng.uniform(-GROUP_SPREAD_M, GROUP_SPREAD_M, 2)
                    placed[i] = {"image_id": image_ids[i], "coil_id": coil["coil_id"],
                                 "pos_x_m": float(np.round(np.clip(x + dx, 0.0, length), 3)),
                                 "pos_y_m": float(np.round(np.clip(y + dy, 0.0, width), 3)),
                                 "in_scrap_band": False, "severity_true": float(severity[i])}
        idx = sorted(i for u in coil_units for i in units[u]["images"])
        band = None
        if coil["has_scrap_band"]:
            centre = placed[idx[int(rng.integers(len(idx)))]]["pos_x_m"]
            half = coil["scrap_band_length_m"] / 2.0
            band = (round(max(0.0, centre - half), 3), round(min(length, centre + half), 3))
            for i in idx:
                if band[0] <= placed[i]["pos_x_m"] <= band[1]:
                    raised = float(np.round(rng.uniform(*SCRAP_BAND_SEVERITY), 6))
                    placed[i]["in_scrap_band"] = True
                    placed[i]["severity_true"] = max(float(severity[i]), raised)
        out_coils.append({**coil, "alpha": None if one_per_coil else float(alpha),
                          "class_mixture": mixture, "n_images": len(idx),
                          "image_ids": [image_ids[i] for i in idx],
                          "scrap_band_start_m": band[0] if band else None,
                          "scrap_band_end_m": band[1] if band else None})
    return {"coils": out_coils, "images": [placed[i] for i in range(n)]}


def concentration(coils: Sequence[Dict[str, Any]], class_of: Dict[str, str]) -> Dict[str, float]:
    """How concentrated the coils' classes are: the mean share of each coil's most frequent
    class, and the mean number of classes per coil (coils of one image left out)."""
    shares, counts = [], []
    for coil in coils:
        if coil["n_images"] < 2:
            continue
        _, n = np.unique([class_of[i] for i in coil["image_ids"]], return_counts=True)
        shares.append(n.max() / n.sum())
        counts.append(len(n))
    if not shares:
        return {"coils": 0, "top_class_share": float("nan"), "classes_per_coil": float("nan")}
    return {"coils": len(shares), "top_class_share": round(float(np.mean(shares)), 4),
            "classes_per_coil": round(float(np.mean(counts)), 4)}


def flatness_profile(pattern: str, profile_seed: int,
                     points: Sequence[int] = FLATNESS_POINTS) -> np.ndarray:
    """A coil's flatness profile, ``(width points, length points)`` in I-units: generated
    again from its pattern and seed, the same every time."""
    width, length = points
    return flatness.GENERATORS[pattern](np.random.default_rng(profile_seed), width, length)


def run_id(alpha: float, seed: int = SEED, disposition: int = 0) -> str:
    return f"sim-coil-v1-alpha{alpha:g}-seed{seed}-d{disposition}"


def store_rows(images: Sequence[Dict[str, Any]], placed_coils: Sequence[Dict[str, Any]],
               placed_images: Sequence[Dict[str, Any]], alpha: float, seed: int = SEED,
               disposition: int = 0, now: _dt.datetime = None) -> Dict[str, List[Dict]]:
    """The rows of one layout for the contract's tables.

    ``images`` holds each image's frozen attributes (``image_id``, ``sha256``,
    ``subset``, ``group``, ``n_boxes``, ``n_boxes_other_class``, ``defect_area``,
    ``severity_noise``, ``severity_outlier``, ``severity_rule``); ``placed_coils`` and
    ``placed_images`` are the layouts of every subset, together.
    """
    from steeldefect_platform.contract import (
        COILS_TABLE, IMAGES_TABLE, SIM_COILS_TABLE, SIM_FLATNESS_TABLE, SIM_IMAGES_TABLE,
    )

    now = now or _dt.datetime.now(_dt.timezone.utc)
    rid = run_id(alpha, seed, disposition)
    src = {"source_version": SOURCE_VERSION, "run_id": rid, "created_ts": now}
    by_id = {im["image_id"]: im for im in images}
    rows: Dict[str, List[Dict]] = {t: [] for t in (COILS_TABLE, IMAGES_TABLE, SIM_COILS_TABLE,
                                                   SIM_IMAGES_TABLE, SIM_FLATNESS_TABLE)}
    for c in placed_coils:
        rows[COILS_TABLE].append({"coil_id": c["coil_id"], "line_id": None,
                                  "length_m": c["length_m"], "width_m": c["width_m"],
                                  "grade": c["grade"], "customer": c["customer"], **src})
        mixture = c["class_mixture"]
        if mixture is not None and not isinstance(mixture, str):
            mixture = json.dumps(mixture)
        rows[SIM_COILS_TABLE].append({
            "coil_id": c["coil_id"], "alpha": c["alpha"], "disposition": disposition,
            "n_images": c["n_images"], "class_mixture": mixture,
            "scrap_band_start_m": c["scrap_band_start_m"],
            "scrap_band_end_m": c["scrap_band_end_m"], **src})
        rows[SIM_FLATNESS_TABLE].append({
            "coil_id": c["coil_id"], "pattern": c["flatness_pattern"],
            "class_id": c["flatness_class_id"], "profile_seed": c["flatness_profile_seed"],
            "width_points": FLATNESS_POINTS[0], "length_points": FLATNESS_POINTS[1],
            "source_version": FLATNESS_SOURCE_VERSION, "run_id": rid, "created_ts": now})
    for p in placed_images:
        im = by_id[p["image_id"]]
        rows[IMAGES_TABLE].append({"image_id": p["image_id"], "coil_id": p["coil_id"],
                                   "pos_x_m": p["pos_x_m"], "pos_y_m": p["pos_y_m"],
                                   "image_uri": f"sha256:{im['sha256']}", "dataset": DATASET,
                                   "split": im["subset"], **src})
        rows[SIM_IMAGES_TABLE].append({
            "image_id": p["image_id"], "coil_id": p["coil_id"],
            "near_duplicate_group": im["group"], "n_boxes": im["n_boxes"],
            "n_boxes_other_class": im["n_boxes_other_class"],
            "defect_area": im["defect_area"], "severity_noise": im["severity_noise"],
            "severity_outlier": im["severity_outlier"], "severity_rule": im["severity_rule"],
            "in_scrap_band": p["in_scrap_band"], "severity_true": p["severity_true"], **src})
    return rows


def write_store(store, rows: Dict[str, List[Dict]]) -> Dict[str, int]:
    """Create the tables and append the rows of one layout; the row count of each table."""
    for table, table_rows in rows.items():
        store.create_table(table)
        store.append(table, table_rows)
    return {table: len(table_rows) for table, table_rows in rows.items()}
