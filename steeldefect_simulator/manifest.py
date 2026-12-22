"""The coil simulator's frozen manifest: built once from NEU-DET, read by every later run.

Four tracked files in :data:`MANIFEST_DIR` (file names, digests and numbers; no pixel):

* ``neu_images.csv``, one row per image: its opaque ``image_id``, its file (class folder
  and name, as NEU-DET ships it), the SHA-256 of its bytes, its class, its subset, whether
  the A/B gate scores it (one image per group of the A/B slice), its near-duplicate group
  (named after its first image; an image alone is its own group), its boxes and defect
  area, and the draws of the severity rule;
* ``neu_coils.csv``, one row per coil of each layout (``layout_alpha``);
* ``neu_layouts.csv``, one row per image of each layout: coil, position, scrap band, true
  severity;
* ``neu_near_duplicates.csv``, the near-duplicate pairs the pixel search found, with the
  symmetry under which each was found.

``neu_manifest.json`` holds the parameters, the search's thresholds and null, the split's
counts and the files' digests. The layouts are stored, not drawn again: a later run reads
the same coils whatever its NumPy version, whose generators may change between versions.

The ``image_id`` is ``neu-`` and the rank of the image's digest (ties, as the two identical
files of NEU-DET, by file name): it tells nothing of the class, and nor does the
``image_uri`` the store gets, ``sha256:<digest>``. The class is in this manifest, which only
the oracle and the evaluation read.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from steeldefect_simulator import coils as sim
from steeldefect_simulator.split import AB_SLICE, SUBSETS

MANIFEST_DIR = Path(__file__).resolve().parent / "manifest"
IMAGES_CSV, COILS_CSV = "neu_images.csv", "neu_coils.csv"
LAYOUTS_CSV, PAIRS_CSV = "neu_layouts.csv", "neu_near_duplicates.csv"
MANIFEST_JSON = "neu_manifest.json"

IMAGE_COLUMNS = ["image_id", "file", "sha256", "class_name", "subset", "slice_image",
                 "group", "n_boxes", "n_boxes_other_class", "defect_area", "severity_noise",
                 "severity_outlier", "severity_rule"]
COIL_COLUMNS = ["layout_alpha", "coil_id", "subset", "length_m", "width_m", "grade",
                "customer", "alpha", "class_mixture", "n_images", "has_scrap_band",
                "scrap_band_length_m", "scrap_band_start_m", "scrap_band_end_m",
                "flatness_pattern", "flatness_class_id", "flatness_profile_seed"]
LAYOUT_COLUMNS = ["layout_alpha", "image_id", "coil_id", "pos_x_m", "pos_y_m",
                  "in_scrap_band", "severity_true"]
PAIR_COLUMNS = ["image_id_a", "image_id_b", "file_a", "file_b", "symmetry",
                "peak_correlation", "shift_y", "shift_x"]
#: The stream of the draw of each A/B group's scored image.
_SLICE_STREAM = 4


def opaque_ids(files: Sequence[str], digests: Sequence[str]) -> List[str]:
    """``neu-NNNN`` for each image, NNNN its rank by (digest, file)."""
    order = sorted(range(len(files)), key=lambda k: (digests[k], files[k]))
    out = [""] * len(files)
    for rank, k in enumerate(order):
        out[k] = f"neu-{rank:04d}"
    return out


def build(files: Sequence[str], digests: Sequence[str], class_names: Sequence[str],
          boxes: Sequence, groups: Sequence[int], subsets: Sequence[str],
          seed: int = sim.SEED, alphas: Sequence[float] = sim.ALPHAS) -> Dict[str, pd.DataFrame]:
    """The manifest's tables, from each image's file, digest, class, boxes
    (:class:`~steeldefect_simulator.annotations.ImageBoxes`), near-duplicate group (any
    label; an image alone has its own) and subset.

    Images are ordered by ``image_id``; the severity draws follow that order. A group is
    named after its first image_id; in the A/B slice, the image the gate scores is drawn
    among its group's at random.
    """
    n = len(files)
    if not all(len(x) == n for x in (digests, class_names, boxes, groups, subsets)):
        raise ValueError("one value per image is needed in every argument")
    ids = opaque_ids(files, digests)
    order = sorted(range(n), key=lambda k: ids[k])
    group_name: Dict[Any, str] = {}
    for k in order:                                   # a group is named after its first id
        group_name.setdefault(groups[k], ids[k])
    named = [group_name[groups[k]] for k in order]
    draws = sim.severity_draws(n, seed)
    area = [round(boxes[k].area, 6) for k in order]
    names = [class_names[k] for k in order]
    rule = sim.severity_rule(names, area, draws["noise"], draws["outlier"])
    images = pd.DataFrame({
        "image_id": [ids[k] for k in order], "file": [files[k] for k in order],
        "sha256": [digests[k] for k in order], "class_name": names,
        "subset": [subsets[k] for k in order], "slice_image": False, "group": named,
        "n_boxes": [boxes[k].n_boxes for k in order],
        "n_boxes_other_class": [boxes[k].n_other_class for k in order],
        "defect_area": area, "severity_noise": draws["noise"],
        "severity_outlier": draws["outlier"], "severity_rule": rule,
    })[IMAGE_COLUMNS]
    rng = np.random.default_rng([seed, _SLICE_STREAM])
    ab = images[images["subset"] == AB_SLICE]
    for _, members in ab.groupby("group", sort=True):
        images.loc[members.index[int(rng.integers(len(members)))], "slice_image"] = True
    coil_rows, layout_rows = [], []
    for alpha in alphas:
        for subset in SUBSETS:
            part = images[images["subset"] == subset]
            placed = sim.layout(part["image_id"].tolist(), part["class_name"].tolist(),
                                part["group"].tolist(), subset,
                                None if subset == AB_SLICE else alpha,
                                part["severity_rule"].to_numpy(), seed=seed,
                                classes=sorted(set(class_names)))
            for c in placed["coils"]:
                coil_rows.append({
                    "layout_alpha": alpha, "subset": subset,
                    **{k: c[k] for k in COIL_COLUMNS if k in c and k not in ("subset",)},
                    "class_mixture": "" if c["class_mixture"] is None
                    else json.dumps(c["class_mixture"])})
            layout_rows += [{"layout_alpha": alpha, **p} for p in placed["images"]]
    coils_frame = pd.DataFrame(coil_rows)[COIL_COLUMNS]
    layouts = pd.DataFrame(layout_rows)[LAYOUT_COLUMNS].sort_values(
        ["layout_alpha", "image_id"], kind="mergesort").reset_index(drop=True)
    return {"images": images, "coils": coils_frame, "layouts": layouts}


def pairs_frame(files: Sequence[str], digests: Sequence[str], pairs: np.ndarray,
                peaks: np.ndarray, shifts: np.ndarray, symmetries: Sequence[str]
                ) -> pd.DataFrame:
    """The near-duplicate pairs by image_id, as found: image j of pair (i, j), under its
    symmetry, faces image i at its shift (``a[y + dy, x + dx]`` faces ``b[y, x]``)."""
    ids = opaque_ids(files, digests)
    rows = []
    for (i, j), r, (dy, dx), s in zip(pairs, peaks, shifts, symmetries):
        rows.append({"image_id_a": ids[int(i)], "image_id_b": ids[int(j)],
                     "file_a": files[int(i)], "file_b": files[int(j)], "symmetry": s,
                     "peak_correlation": round(float(r), 6), "shift_y": int(dy),
                     "shift_x": int(dx)})
    frame = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    return frame.sort_values(["image_id_a", "image_id_b", "symmetry"],
                             kind="mergesort").reset_index(drop=True)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8")


def write(frames: Dict[str, pd.DataFrame], info: Dict[str, Any], folder=MANIFEST_DIR) -> Dict:
    """Write the manifest's files; ``info`` goes to the JSON with each file's SHA-256."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    digests = {}
    for key, name in (("images", IMAGES_CSV), ("coils", COILS_CSV), ("layouts", LAYOUTS_CSV),
                      ("pairs", PAIRS_CSV)):
        data = csv_bytes(frames[key])
        (folder / name).write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    record = {**info, "files": digests}
    (folder / MANIFEST_JSON).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8",
                                        newline="\n")
    return record


def _exact_floats() -> Dict[str, str]:
    """The ``read_csv`` option under which each float reads back as it was written.

    From pandas 3.1 one converter reads every float and ``float_precision`` is deprecated;
    under pandas 3.1.2 it read back exactly each of three million numbers drawn to check it.
    Before 3.1 the default converter can miss the last bit (it did for one number in five
    drawn in [0, 2000], under pandas 2.2.3), and ``"round_trip"`` is the exact one. Whatever
    the version, :func:`read_table` refuses a table that does not read back as written.
    """
    version = tuple(int(p) for p in re.match(r"(\d+)\.(\d+)", pd.__version__).groups())
    return {} if version >= (3, 1) else {"float_precision": "round_trip"}


def read_table(data: bytes, name: str = "the table") -> pd.DataFrame:
    """One of the manifest's tables, from the bytes of its file.

    A table that does not write back to those bytes is an error: the installed pandas read a
    value otherwise than it was written (a float off by its last bit, a string taken for a
    number), and the contract's checksums would not match the record.
    """
    frame = pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""],
                        dtype={"group": str, "class_mixture": str, "file": str, "file_a": str,
                               "file_b": str, "symmetry": str}, **_exact_floats())
    if "class_mixture" in frame:
        frame["class_mixture"] = frame["class_mixture"].fillna("")
    if csv_bytes(frame) != data:
        raise ValueError(f"{name}: pandas {pd.__version__} does not read it back as it was "
                         f"written")
    return frame


def read(folder=MANIFEST_DIR) -> Dict[str, Any]:
    """The manifest's tables and record; a file whose digest differs from the record is an
    error (it was edited by hand, or comes from another build), and so is a table that does
    not read back as it was written (:func:`read_table`). The bytes read are those checked."""
    folder = Path(folder)
    record = json.loads((folder / MANIFEST_JSON).read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"record": record}
    for key, name in (("images", IMAGES_CSV), ("coils", COILS_CSV), ("layouts", LAYOUTS_CSV),
                      ("pairs", PAIRS_CSV)):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["files"][name]:
            raise ValueError(f"{name} does not match the digest its manifest records")
        out[key] = read_table(data, name)
    return out


def check(frames: Dict[str, pd.DataFrame], per_class: Dict[str, int] = None) -> List[str]:
    """What is wrong with a manifest (an empty list when nothing is).

    Checked: one row per image and unique ids; when ``per_class`` is given, the counts per
    class and subset; no near-duplicate group in two subsets; one scored image per group of
    the A/B slice, and none elsewhere; each layout places every image once, on a coil of its
    own subset, within the coil, each group on one coil and each A/B coil holding one group;
    each coil's image count; no coil in two subsets; the severities in [0, 1], raised only in
    a scrap band; the pairs between known images of one group.
    """
    images, coils_frame, layouts = frames["images"], frames["coils"], frames["layouts"]
    problems: List[str] = []
    if images["image_id"].duplicated().any():
        problems.append("an image_id appears twice")
    if per_class is not None:
        counts = images.groupby(["class_name", "subset"]).size()
        for (cls, subset), n in counts.items():
            if n != per_class[subset]:
                problems.append(f"{cls}: {n} images in {subset}, not {per_class[subset]}")
        if len(counts) != images["class_name"].nunique() * len(SUBSETS):
            problems.append("a class is missing from a subset")
    spans = images.groupby("group")["subset"].nunique()
    if (spans > 1).any():
        problems.append(f"{int((spans > 1).sum())} near-duplicate group(s) span two subsets")
    scored = images[images["slice_image"].astype(bool)]
    if (scored["subset"] != AB_SLICE).any():
        problems.append("an image outside the A/B slice is marked as scored by the gate")
    ab_groups = images.loc[images["subset"] == AB_SLICE, "group"]
    if sorted(scored["group"]) != sorted(set(ab_groups)):
        problems.append("the A/B slice does not score exactly one image per group")
    subset_of = dict(zip(images["image_id"], images["subset"]))
    group_of = dict(zip(images["image_id"], images["group"]))
    for alpha, lay in layouts.groupby("layout_alpha"):
        if sorted(lay["image_id"]) != sorted(images["image_id"]):
            problems.append(f"layout {alpha:g} does not place every image exactly once")
        cl = coils_frame[coils_frame["layout_alpha"] == alpha].set_index("coil_id")
        if cl.index.duplicated().any():
            problems.append(f"layout {alpha:g}: a coil_id appears twice")
            continue
        missing = set(lay["coil_id"]) - set(cl.index)
        if missing:
            problems.append(f"layout {alpha:g}: images on unknown coils {sorted(missing)[:3]}")
            continue
        coil_subsets = lay.assign(subset=lay["image_id"].map(subset_of)).groupby("coil_id")[
            "subset"].nunique()
        if (coil_subsets > 1).any():
            problems.append(f"layout {alpha:g}: {int((coil_subsets > 1).sum())} coil(s) hold "
                            f"images of two subsets")
        with_group = lay.assign(group=lay["image_id"].map(group_of))
        if (with_group.groupby("group")["coil_id"].nunique() > 1).any():
            problems.append(f"layout {alpha:g}: a near-duplicate group lies on two coils")
        ab_coils = with_group[with_group["image_id"].map(subset_of) == AB_SLICE]
        if (ab_coils.groupby("coil_id")["group"].nunique() > 1).any():
            problems.append(f"layout {alpha:g}: an A/B coil holds two groups")
        if (lay["image_id"].map(subset_of).to_numpy()
                != cl.loc[lay["coil_id"], "subset"].to_numpy()).any():
            problems.append(f"layout {alpha:g}: an image sits on a coil of another subset")
        n_here = lay.groupby("coil_id").size()
        if not n_here.reindex(cl.index, fill_value=0).equals(cl["n_images"].astype(n_here.dtype)):
            problems.append(f"layout {alpha:g}: a coil's n_images is not its count of images")
        x_ok = lay["pos_x_m"].between(0, cl.loc[lay["coil_id"], "length_m"].to_numpy())
        y_ok = lay["pos_y_m"].between(0, cl.loc[lay["coil_id"], "width_m"].to_numpy())
        if not (x_ok.all() and y_ok.all()):
            problems.append(f"layout {alpha:g}: an image lies outside its coil")
        rule = lay["image_id"].map(dict(zip(images["image_id"], images["severity_rule"])))
        if ((lay["severity_true"] != rule) & ~lay["in_scrap_band"].astype(bool)).any():
            problems.append(f"layout {alpha:g}: a true severity differs from the rule outside "
                            f"a scrap band")
        if (lay["severity_true"] < rule).any():
            problems.append(f"layout {alpha:g}: a scrap band lowered a severity")
    for col in ("severity_rule",):
        if not images[col].between(0, 1).all():
            problems.append(f"{col} outside [0, 1]")
    if not layouts["severity_true"].between(0, 1).all():
        problems.append("severity_true outside [0, 1]")
    pairs = frames.get("pairs")
    if pairs is not None and len(pairs):
        known = set(images["image_id"])
        if not (set(pairs["image_id_a"]) | set(pairs["image_id_b"])) <= known:
            problems.append("a near-duplicate pair names an unknown image")
        split_pairs = [(a, b) for a, b in zip(pairs["image_id_a"], pairs["image_id_b"])
                       if group_of.get(a) != group_of.get(b)]
        if split_pairs:
            problems.append(f"{len(split_pairs)} near-duplicate pair(s) are not in one group")
    return problems


def store_rows(frames: Dict[str, pd.DataFrame], alpha: float, seed: int = sim.SEED,
               now=None) -> Dict[str, List[Dict]]:
    """The contract's rows of the stored layout ``alpha``: no random draw is made again."""
    if alpha not in set(frames["layouts"]["layout_alpha"]):
        raise ValueError(f"the manifest has no layout for alpha {alpha}")
    images = frames["images"].to_dict("records")
    if any(not isinstance(im["group"], str) for im in images):
        raise ValueError("every image needs the name of its group")
    cl = frames["coils"][frames["coils"]["layout_alpha"] == alpha]
    placed_coils = []
    for c in cl.to_dict("records"):
        placed_coils.append({
            **c, "alpha": None if pd.isna(c["alpha"]) else float(c["alpha"]),
            "class_mixture": c["class_mixture"] or None,
            "scrap_band_start_m": None if pd.isna(c["scrap_band_start_m"])
            else float(c["scrap_band_start_m"]),
            "scrap_band_end_m": None if pd.isna(c["scrap_band_end_m"])
            else float(c["scrap_band_end_m"]),
            "flatness_class_id": int(c["flatness_class_id"]),
            "flatness_profile_seed": int(c["flatness_profile_seed"]),
            "n_images": int(c["n_images"])})
    lay = frames["layouts"][frames["layouts"]["layout_alpha"] == alpha]
    placed_images = [{**p, "in_scrap_band": bool(p["in_scrap_band"])}
                     for p in lay.to_dict("records")]
    for im in images:
        for key in ("n_boxes", "n_boxes_other_class"):
            im[key] = int(im[key])
    return sim.store_rows(images, placed_coils, placed_images, alpha, seed=seed, now=now)


def write_layout(store, frames: Dict[str, pd.DataFrame], alpha: float, seed: int = sim.SEED,
                 now=None) -> Dict[str, int]:
    """Write the stored layout ``alpha`` into ``store``: its coils and images, and the
    simulator's truth, which only the contract's truth readers read; the rows of each table."""
    return sim.write_store(store, store_rows(frames, alpha, seed=seed, now=now))
