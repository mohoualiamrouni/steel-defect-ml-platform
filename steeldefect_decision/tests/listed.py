"""The look-alike list of a defect made again from the tables, one row at a time: what the list is
compared with, on SQLite and on Delta."""
import json

import numpy as np

from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE


def without_rows(look_alikes):
    """The list of a case file as ``alike.look_alikes`` gives it, each line without its rows."""
    def line(of):
        return {"segmentation_id": of["known"]["segmentation_id"], "coil_id": of["coil"]["coil_id"],
                "plan_id": of["piece"]["plan_id"], "piece_idx": of["piece"]["piece_idx"],
                "cosine": of["cosine"], "common": of["common"]}

    return {name: [line(of) for of in held] if name in ("of_the_coil", "of_other_coils") else held
            for name, held in look_alikes.items() if name != "compared"}


def by_hand(store, run_id, defect_id, n):
    """What ``alike.look_alikes`` must give, on a store whose vectors are all of one model."""
    def rows(table):
        return store.query(f"SELECT * FROM {table}").to_dict("records")

    coil_of = {p["plan_id"]: p["coil_id"] for p in rows(contract.PLANS_TABLE)
               if p["run_id"] == run_id}
    grade = {(p["plan_id"], p["piece_idx"]): p["grade"] for p in rows(contract.PLAN_PIECES_TABLE)}
    every, held = {d["segmentation_id"] for d in rows(OBT_TABLE)}, {}
    for d in rows(contract.PLAN_DEFECTS_TABLE):
        piece = (d["plan_id"], d["piece_idx"])
        if d["plan_id"] in coil_of and piece in grade and d["segmentation_id"] in every:
            chances = json.loads(d["class_probabilities"])
            held[d["segmentation_id"]] = piece, max(chances, key=chances.get)
    recorded = {d["segmentation_id"]: d["coil_id"] for d in rows(OBT_TABLE)
                if d["defect_kind"] == "local"}
    ids, vectors, model = store.read_embeddings(segmentation_ids=sorted(held))
    unit = np.array([v / np.sqrt(np.sum(v ** 2)) for v in np.asarray(vectors, dtype=np.float64)])
    coil = [recorded[i] for i in ids]
    mine, (my_piece, my_class) = ids.index(defect_id), held[defect_id]

    def nearest_elsewhere(k):
        return max(np.round(c, 6) for c, its in zip(unit @ unit[k], coil) if its != coil[k])

    elsewhere = [nearest_elsewhere(k) for k, i in enumerate(ids)
                 if coil[k] != coil[mine] and held[i][1] == my_class]
    nearest = {}
    for cosine, i in sorted((-float(np.round(unit[k] @ unit[mine], 6)), i)
                            for k, i in enumerate(ids)):
        if held[i][0] != my_piece and held[i][0] not in nearest:
            nearest[held[i][0]] = {
                "segmentation_id": i, "coil_id": recorded[i], "plan_id": held[i][0][0],
                "piece_idx": held[i][0][1], "cosine": -cosine,
                "common": sum(e >= -cosine for e in elsewhere)}

    def of(here, scrap):
        return [line for piece, line in nearest.items() if (grade[piece] == "scrap") == scrap
                and (line["coil_id"] == coil[mine]) == here]

    others, own_scrap, scrap = of(False, False), of(True, True), of(False, True)
    if others:
        scrap = [s for s in scrap if s["cosine"] >= others[:n][-1]["cosine"]]
    planned = set(coil_of.values())
    return {"defect": defect_id, "model": model, "likeliest_class": my_class,
            "common_of": len(elsewhere), "of_the_coil": of(True, False),
            "of_other_coils": others[:n], "next": others[n] if len(others) > n else None,
            "scrap_of_the_coil": {"pieces": len(own_scrap), "nearest": (own_scrap or [None])[0]},
            "scrap_of_other_coils": {"pieces": len(scrap), "nearest": (scrap or [None])[0]},
            "in_no_piece": sum(c in planned for i, c in recorded.items() if i not in held),
            "lost": sum(d["plan_id"] in coil_of and d["segmentation_id"] not in every
                        for d in rows(contract.PLAN_DEFECTS_TABLE)),
            "coils_not_planned": len(set(recorded.values()) - planned)}
