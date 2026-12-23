"""Evidence records: one per suggested drug, holding every number an explanation may cite.

evidence(part, voc_med, names, ddi, threshold, train_share) -> list of dicts, highest probability first:
  drug, atc3, name, prob,
  contributions: {"baseline", "similar_visits", "persistence"}  (logit units; parts sum to the logit),
  baseline: {"train_share"}                                     (share of training visits with the drug),
  similar: {"k", "n_with_drug", "mean_similarity"} or None      (None when no neighbour received it),
  persistence: {"earlier_visits", "earlier_with_drug", "on_last_visit"} or None  (None at a first visit),
  interactions: [atc3 of other suggested drugs with a known interaction]
"""
import numpy as np


def evidence(part, voc_med, names, ddi, threshold, train_share):
    prob = part["prob"]
    chosen = [int(i) for i in np.flatnonzero(prob >= threshold)]
    chosen.sort(key=lambda i: -prob[i])
    sim = part["similarity"]
    nmeds = part["neighbour_meds"]
    out = []
    for d in chosen:
        has = nmeds[:, d] > 0
        n_with = int(has.sum())
        similar = None
        if n_with:
            similar = {"k": int(len(sim)), "n_with_drug": n_with, "mean_similarity": float(sim[has].mean())}
        persistence = None
        if part["has_history"]:
            n_earlier = int(round(part.get("n_earlier", 0))) or None
            persistence = {"earlier_visits": n_earlier,
                           "earlier_with_drug": int(round(part["freq"][d] * n_earlier)) if n_earlier else None,
                           "on_last_visit": bool(part["last"][d] > 0)}
        out.append({
            "drug": d, "atc3": voc_med[d], "name": names.get(voc_med[d], voc_med[d]), "prob": float(prob[d]),
            "contributions": {"baseline": float(part["base"][d]), "similar_visits": float(part["knn"][d]),
                              "persistence": float(part["persist"][d])},
            "baseline": {"train_share": float(train_share[d])},
            "similar": similar, "persistence": persistence,
            "interactions": [voc_med[o] for o in chosen if o != d and ddi[d, o]],
            "interaction_names": [names.get(voc_med[o], voc_med[o]) for o in chosen if o != d and ddi[d, o]],
        })
    return out
