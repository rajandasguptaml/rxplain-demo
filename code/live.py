"""Live scoring for the app: suggestions for a visit a clinician types in, without torch.

export(build, raw, names) -> writes <build>/live_model.npz (the fitted recommender as plain arrays) and
    <build>/vocab.json (code lists with readable titles, training-set code counts for ranking search results,
    and up to six test patients with earlier admissions for one-click loading). Run once per build, in the
    environment that trained the model:  python -I code/live.py [--build data/processed/demo]
LiveModel(build) loads both files and scores with numpy and scipy only, reproducing OursLite.parts()
    (code/recommender.py) for one visit; tests/test_live.py checks that the two agree.
LiveModel.part(diag_idx, proc_idx, earlier_meds) -> the per-drug parts dict that code/evidence.py expects.
    earlier_meds: one list of drug indices per earlier visit, oldest first; the last one is the previous visit.
"""
import argparse
import csv
import gzip
import json
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-3


def _titles(raw, kind):
    f = Path(raw) / f"d_icd_{kind}.csv.gz"
    if not f.exists():
        return {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        return {f"{r['icd_version']}_{r['icd_code'].strip()}": r["long_title"] for r in csv.DictReader(fh)}


def _label(code, title):
    version, icd = code.split("_", 1) if "_" in code else ("", code)
    tag = f"ICD-{version} {icd}" if version else icd
    return f"{title} ({tag})" if title else tag


def export(build, raw, names_file, metrics=None):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # model.pkl refers to the recommender module
    build = Path(build)
    d = pickle.loads((build / "dataset.pkl").read_bytes())
    m = pickle.loads((build / "model.pkl").read_bytes())
    model = m["model"]
    w = model.weights()
    Xtr = model.Xtr.tocsr()
    np.savez_compressed(
        build / "live_model.npz",
        b=model.b.detach().numpy().astype(np.float64), idf=np.asarray(model.idf, np.float64),
        w=np.array([w["w_knn"], w["w_last"], w["w_freq"], w["b_hist"]], np.float64),
        Xtr_data=Xtr.data, Xtr_indices=Xtr.indices, Xtr_indptr=Xtr.indptr, Xtr_shape=np.array(Xtr.shape),
        Ytr=np.asarray(model.Ytr, np.float32), k=np.array(model.k), sizes=np.array(model.sizes),
        threshold=np.array(m["threshold"]), ddi=np.asarray(d["ddi"], np.int8))
    names = json.loads(Path(names_file).read_text(encoding="utf-8")) if Path(names_file).exists() else {}
    dx, px = _titles(raw, "diagnoses"), _titles(raw, "procedures")
    voc = d["voc"]
    import data as D
    train, _, test = D.split(d["records"], m["split_seed"])
    freq = {"diag": [0] * len(voc["diag"]), "proc": [0] * len(voc["proc"]), "med": [0] * len(voc["med"])}
    for patient in train:
        for dg, pr, md in patient:
            for kind, codes in (("diag", dg), ("proc", pr), ("med", md)):
                for c in codes:
                    freq[kind][c] += 1
    examples = []
    for p_i, patient in enumerate(test):
        if len(patient) < 2:
            continue
        dg, pr, _ = patient[-1]
        first = dx.get(voc["diag"][dg[0]], voc["diag"][dg[0]]) if dg else "no diagnosis codes"
        examples.append({"label": f"Test patient {p_i + 1}, admission {len(patient)}: {first}",
                         "diag": [int(c) for c in dg], "proc": [int(c) for c in pr],
                         "earlier": [[int(c) for c in md] for (_, _, md) in patient[:-1]]})
    vocab = {"diag": [_label(c, dx.get(c)) for c in voc["diag"]],
             "proc": [_label(c, px.get(c)) for c in voc["proc"]],
             "med_code": list(voc["med"]), "med_name": [names.get(c, c) for c in voc["med"]],
             "names": names, "freq": freq, "examples": examples[:6],
             "model_info": model_info(d, m, train, raw, metrics)}
    (build / "vocab.json").write_text(json.dumps(vocab, indent=1), encoding="utf-8")
    return vocab


def model_info(d, m, train, raw, metrics=None):
    """What the About panel shows: data, split sizes, threshold and test results, read from the build's own files."""
    import datetime
    import subprocess
    info = {"data": "MIMIC-IV demo 2.2 (open access, ODbL)" if "demo" in str(raw).lower() else "local build",
            "built": datetime.date.today().isoformat(), "threshold": float(m["threshold"]),
            "train_patients": len(train), "train_visits": sum(len(p) for p in train),
            "n_diag": len(d["voc"]["diag"]), "n_proc": len(d["voc"]["proc"]), "n_med": len(d["voc"]["med"])}
    try:
        info["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                        text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        info["commit"] = None
    mf = Path(metrics) if metrics else None
    if mf and mf.exists():
        r = json.loads(mf.read_text(encoding="utf-8"))
        info["patients"] = r.get("patients")
        t = r.get("test_at_tuned") or {}
        info["test"] = {k: t[k] for k in ("jaccard", "f1", "ddi_rate", "visits") if k in t}
    return info


class LiveModel:
    def __init__(self, build):
        build = Path(build)
        z = np.load(build / "live_model.npz")
        self.b, self.idf, self.w = z["b"], z["idf"], z["w"]
        self.Xtr = sp.csr_matrix((z["Xtr_data"], z["Xtr_indices"], z["Xtr_indptr"]), shape=tuple(z["Xtr_shape"]))
        self.Ytr, self.k = z["Ytr"], int(z["k"])
        self.n_diag, self.n_proc, self.n_med = (int(x) for x in z["sizes"])
        self.threshold, self.ddi = float(z["threshold"]), z["ddi"]
        self.vocab = json.loads((build / "vocab.json").read_text(encoding="utf-8"))
        self.names = self.vocab.get("names", {})

    def train_share(self):
        return self.Ytr.mean(0)

    def weights(self):
        return dict(zip(("w_knn", "w_last", "w_freq", "b_hist"), self.w.tolist()))

    def part(self, diag_idx, proc_idx, earlier_meds=()):
        cols = list(diag_idx) + [self.n_diag + c for c in proc_idx]
        x = sp.csr_matrix((np.ones(len(cols)), ([0] * len(cols), cols)), shape=(1, self.n_diag + self.n_proc))
        x = x.multiply(self.idf).tocsr()
        norm = max(float(np.sqrt(x.multiply(x).sum())), 1e-8)
        x = x / norm
        S = (x @ self.Xtr.T).toarray()
        kk = min(self.k, S.shape[1] - 1)
        idx = np.argsort(-S, axis=1)[:, :kk]
        sim = np.take_along_axis(S, idx, axis=1).clip(min=0)
        wts = sim / sim.sum(1, keepdims=True).clip(min=1e-8)
        prior = np.einsum("qk,qkm->qm", wts, self.Ytr[idx])[0].astype(np.float32)
        t = len(earlier_meds)
        seen = np.zeros(self.n_med, np.float32)
        last = np.zeros(self.n_med, np.float32)
        for meds in earlier_meds:
            last = np.zeros(self.n_med, np.float32)
            last[list(meds)] = 1
            seen += last
        freq = seen / t if t else np.zeros(self.n_med, np.float32)
        hist = 1.0 if t else 0.0
        w_knn, w_last, w_freq, b_hist = self.w.tolist()
        pc = prior.clip(EPS, 1 - EPS)
        knn = w_knn * np.log(pc / (1 - pc))
        persist = hist * (w_last * last + w_freq * freq + b_hist)
        logit = self.b + knn + persist
        return {"base": self.b, "knn": knn, "persist": persist, "logit": logit, "prob": 1 / (1 + np.exp(-logit)),
                "prior": prior, "last": last, "freq": freq, "has_history": bool(t), "neighbours": idx[0],
                "similarity": sim[0], "neighbour_meds": self.Ytr[idx[0]], "n_earlier": t}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=str(ROOT / "data" / "processed" / "demo"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw" / "mimic-iv-demo-2.2" / "hosp"))
    ap.add_argument("--names", default=str(ROOT / "data" / "atc_names.json"))
    ap.add_argument("--metrics", default=str(ROOT / "results" / "demo_metrics.json"))
    a = ap.parse_args()
    v = export(a.build, a.raw, a.names, a.metrics)
    print(f"wrote live_model.npz and vocab.json to {a.build}: {len(v['diag'])} diagnoses, "
          f"{len(v['proc'])} procedures, {len(v['med_code'])} drug classes")
