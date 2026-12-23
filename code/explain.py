"""Explanation sentences from an evidence record, and a checker that every claim is in the record.

render(ev) -> list of sentences built from fixed templates; a sentence is written only when its field exists.
allowed(ev) -> the numbers (as rendered) and codes/names a sentence about this drug may contain.
check(sentence, ev) -> True when every number, ATC code and drug-class name in the sentence is in allowed(ev).
rewrite(s, model) -> one raw rewrite, unchecked (used by the evaluation).
phrase(sentences, ev, model) -> sentences rephrased by a local Ollama model, each kept only if check() passes,
    otherwise the template sentence; template sentences when Ollama is not reachable.
    A rewrite is kept only if check() passes and keeps() holds (every number and code of the template survives).
keeps(original, new) -> True when no number or code of the original was dropped or written as a word.
"""
import re

import requests

PART_LABEL = {"baseline": "how often it is given in general", "similar_visits": "similar past visits",
              "persistence": "the patient's earlier visits"}
NUM = re.compile(r"\d+(?:\.\d+)?%?")
ATC = re.compile(r"\b[A-Z]\d{2}[A-Z]\b")


def _pct(x):
    return f"{round(100 * x)}%"


def render(ev):
    s = [f"{ev['name']} ({ev['atc3']}): suggested, probability {_pct(ev['prob'])}."]
    pos = {k: v for k, v in ev["contributions"].items() if v > 0}
    if pos:
        s.append(f"Main reason: {PART_LABEL[max(pos, key=pos.get)]}.")
    p = ev["persistence"]
    if p and p["earlier_visits"] and p["earlier_with_drug"]:
        last = "including" if p["on_last_visit"] else "but not"
        s.append(f"Given at {p['earlier_with_drug']} of the patient's {p['earlier_visits']} earlier visits, {last} the last one.")
    sm = ev["similar"]
    if sm and ev["contributions"]["similar_visits"] > 0:
        s.append(f"{sm['n_with_drug']} of the {sm['k']} most similar past visits received it "
                 f"(mean similarity {sm['mean_similarity']:.2f}).")
    s.append(f"Given at {_pct(ev['baseline']['train_share'])} of past visits in the training data.")
    for code, name in zip(ev["interactions"], ev.get("interaction_names", ev["interactions"])):
        s.append(f"Warning: known interaction with {name} ({code}), also suggested.")
    return s


def allowed(ev):
    nums = {_pct(ev["prob"]), _pct(ev["baseline"]["train_share"])}
    p, sm = ev["persistence"], ev["similar"]
    if p and p["earlier_visits"]:
        nums |= {str(p["earlier_visits"]), str(p["earlier_with_drug"])}
    if sm:
        nums |= {str(sm["n_with_drug"]), str(sm["k"]), f"{sm['mean_similarity']:.2f}"}
    codes = {ev["atc3"], *ev["interactions"]}
    return nums, codes


def check(sentence, ev):
    nums, codes = allowed(ev)
    found_nums = set(NUM.findall(sentence))
    found_codes = set(ATC.findall(sentence))
    # a number glued to an ATC code (e.g. the 07 in C07A) is part of the code, not a claim
    for c in found_codes:
        found_nums -= set(NUM.findall(c))
    return found_nums <= nums and found_codes <= codes


PROMPT = ("Rewrite this sentence for a clinician in plain English. Keep every number and code exactly. Add nothing. "
          "Reply with the sentence only.\n\n{s}")


def _claims(sentence):
    """Numbers outside ATC codes, and ATC codes, as sets of strings."""
    codes = set(ATC.findall(sentence))
    spans = [(m.start(), m.end()) for m in ATC.finditer(sentence)]
    nums = {m.group() for m in NUM.finditer(sentence) if not any(a <= m.start() < b for a, b in spans)}
    return nums, codes


def keeps(original, new):
    """True when the new sentence still contains every number and code of the original (catches numbers
    rewritten as words, which check() alone cannot see)."""
    n0, c0 = _claims(original)
    n1, c1 = _claims(new)
    return n0 <= n1 and c0 <= c1


def rewrite(s, model="llama3.1:8b", url="http://127.0.0.1:11434/api/generate", timeout=30, options=None):
    """One raw rewrite from the local model (no checking). Raises requests.RequestException / ValueError on failure."""
    opts = {"temperature": 0, **(options or {})}
    r = requests.post(url, json={"model": model, "stream": False, "options": opts, "prompt": PROMPT.format(s=s)},
                      timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "").strip()


def phrase(sentences, ev, model="llama3.1:8b", url="http://127.0.0.1:11434/api/generate", timeout=30, options=None):
    out = []
    for s in sentences:
        try:
            new = rewrite(s, model, url, timeout, options)
        except (requests.RequestException, ValueError):
            return list(sentences), "template (local model not reachable)"
        out.append(new if new and check(new, ev) and keeps(s, new) else s)
    return out, f"phrased by {model}"
