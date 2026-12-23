"""Rxplain (the MedRec Assistant of the paper): suggests drug classes for a hospital admission, with checkable reasons.

Pages (top navigation): New patient, Example visits, Guide, Account. Sign-in is optional (code/accounts.py);
patient details are never stored. Day/night theme from .streamlit/config.toml, switched in the header.
Earlier layout, still the two main views:
  New patient     the clinician searches and adds diagnoses, procedures and the drug classes of earlier admissions
                  (code/search.py: words in any order, abbreviations, everyday terms, codes); the visit is scored
                  live by code/live.py (numpy and scipy only, same results as the fitted model).
  Example visits  pre-computed evidence for the evaluation and test visits (code/export_evidence.py), searchable.
Public mode (default): the open MIMIC-IV demo build. Private mode: the author's own build on their machine.
No mode sends data to an external service (the optional rephrasing uses a local Ollama model).

Run (Streamlit 1.68): streamlit run code/app.py -- [--build data/processed/demo] [--evidence <file>] [--private]
"""
import argparse
import html
import json
import sys
from pathlib import Path

import streamlit as st

try:  # live type-ahead dropdown; without it (or with SEARCHBOX=off) the picker uses a text box with buttons
    from streamlit_searchbox import st_searchbox
except ImportError:
    st_searchbox = None
if __import__("os").environ.get("SEARCHBOX", "on").lower() == "off":
    st_searchbox = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evidence as E  # noqa: E402
import explain as X  # noqa: E402
import search as S  # noqa: E402
import shell as SH  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BANNER_PUBLIC = "Demo data. Suggestions only, not for real patients."
BANNER_PRIVATE = "Research version. Suggestions only; a clinician decides. Do not share this screen outside the study."
PART_NAME = {"baseline": "How often this class is given to inpatients in general",
             "similar_visits": "What was given at past admissions with similar diagnoses and procedures",
             "persistence": "This patient's earlier admissions"}
BODY_SYSTEM = {"A": "Digestive system and metabolism", "B": "Blood and fluids", "C": "Heart and blood vessels",
               "D": "Skin", "G": "Urinary and reproductive system", "H": "Hormones",
               "J": "Infections (systemic anti-infectives)", "L": "Cancer and immune system",
               "M": "Muscles, bones and joints", "N": "Nervous system, pain and sedation", "P": "Parasites",
               "R": "Respiratory system", "S": "Eyes and ears", "V": "Other"}
MAX_EARLIER = 5
NOT_CONSIDERED = ("**Not considered:** age, sex, weight, kidney or liver function, allergies, pregnancy, other "
                  "doses, local guidelines. You choose the medicine and dose.")
DDI_SCOPE = ("Known pairs only (TWOSIDES via SafeDrug, 40 rarest side-effect types). Not a full interaction check; "
             "no severity or dose advice.")
TOP_N = 10
APP_NAME = "Rxplain"
TAGLINE = "Drug-class suggestions with reasons you can check"
KEEP = "session"  # widget values survive page switches


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=str(ROOT / "data" / "processed" / "demo"))
    ap.add_argument("--evidence", default=None, help="default: <build>/evidence.json")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--ollama-model", default="llama3.1:8b")
    return ap.parse_args(sys.argv[1:])


@st.cache_data
def load_evidence(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_eml(path=str(ROOT / "resources" / "who_eml" / "eml_by_atc3.json")):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def load_live(build):
    if not (Path(build) / "live_model.npz").exists():
        return None
    import live as L
    lm = L.LiveModel(build)
    v = lm.vocab
    lm.med_labels = [f"{n} ({c})" for n, c in zip(v["med_name"], v["med_code"])]
    lm.kw = {"diag": S.keywords_for(v["diag"], "diag"), "proc": S.keywords_for(v["proc"], "proc"),
             "med": S.keywords_for(lm.med_labels, "med", v["med_code"])}
    eml = load_eml()
    if eml:  # every essential medicine of a class also finds that class
        lm.kw["med"] = [kw + " " + " ".join(m["name"] for m in eml["classes"].get(c, []))
                        for kw, c in zip(lm.kw["med"], v["med_code"])]
    lm.freq = v.get("freq", {"diag": None, "proc": None, "med": None})
    return lm


def _pct(x):
    return f"{round(100 * x)}%"


def esc(x):
    return html.escape(str(x))


def style():
    css = Path(__file__).with_name("ui.css")
    if css.exists():
        st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# Prescription ink: one accent for actions and scores; amber only for interactions, green only for "given".
INK = {"light": {"ink": "#3E3FC2", "ink-soft": "rgba(62,63,194,.08)", "amber": "#B45309",
                 "amber-soft": "rgba(180,83,9,.08)", "green": "#15803D", "green-soft": "rgba(21,128,61,.08)",
                 "line": "#E3E6EC", "muted": "#5B6372", "panel": "#FFFFFF", "text": "#161A22",
                 "field": "#FFFFFF", "field-line": "#C5CBD7"},
       "dark": {"ink": "#9A9CFF", "ink-soft": "rgba(154,156,255,.12)", "amber": "#F0A044",
                "amber-soft": "rgba(240,160,68,.12)", "green": "#4ADE80", "green-soft": "rgba(74,222,128,.10)",
                "line": "#262D3A", "muted": "#9AA3B2", "panel": "#161B24", "text": "#E8EBF0",
                "field": "#10151D", "field-line": "#38425A"}}


def palette(mode):
    st.markdown("<style>:root,.stApp{" + "".join(f"--rx-{k}:{v};" for k, v in INK[mode].items()) + "}</style>",
                unsafe_allow_html=True)


def step(n, text, tip=None, icon=None):
    """Panel label, top left of a panel: a Material icon (Streamlit's own icon font) or a step number."""
    mark = (f'<span class="ic" aria-hidden="true">{esc(icon)}</span>' if icon else
            f'<span class="n">{n}</span>' if n is not None else "")
    title = f' title="{esc(tip)}"' if tip else ""
    st.markdown(f'<div class="mr-step"{title}>{mark}{esc(text)}</div>', unsafe_allow_html=True)


def summary_line(diag, proc, earlier):
    """What the suggestions are based on, in one quiet line at the top of the results."""
    parts = [f"{len(diag)} diagnos{'is' if len(diag) == 1 else 'es'}",
             f"{len(proc)} procedure{'' if len(proc) == 1 else 's'}",
             f"{sum(1 for m in earlier if m)} earlier admission{'' if sum(1 for m in earlier if m) == 1 else 's'}"]
    st.markdown(f'<div class="mr-basis">Based on {", ".join(parts)}</div>', unsafe_allow_html=True)


def meter(prob, threshold):
    p = min(max(prob, 0.0), 1.0)
    tick = f'<span class="tick" style="left:{100 * threshold:.0f}%"></span>' if threshold is not None else ""
    label = f"Score {_pct(p)}" + (f", suggestion threshold {_pct(threshold)}" if threshold is not None else "")
    return (f'<div class="mr-score" role="img" aria-label="{label}"><span class="val">{_pct(p)}</span>'
            f'<span class="word">{score_word(p)}</span><div class="mr-meter"><span class="fill" '
            f'style="width:{100 * p:.0f}%"></span>{tick}</div></div>')


def score_word(p):
    return "high" if p >= 0.7 else "medium" if p >= 0.5 else "low"


def strength(v):
    a = abs(v)
    return "strongly" if a >= 1 else "moderately" if a >= 0.3 else "slightly"


# ------------------------------------------------------------------ result display
def interaction_pairs(evs):
    pairs = {}
    for e in evs:
        for code, name in zip(e["interactions"], e.get("interaction_names", e["interactions"])):
            key = tuple(sorted((e["atc3"], code)))
            pairs[key] = (f"{e['name']} ({e['atc3']})", f"{name} ({code})")
    return list(pairs.values())


def reasons_block(e, phrase, ollama_model):
    sentences = e.get("sentences") or X.render(e)
    mode = "template"
    if phrase:
        sentences, mode = X.phrase(sentences, e, model=ollama_model)
    st.markdown("**Reasons**")
    for s in sentences:
        st.markdown(f"- {s}")
    contrib = e.get("contributions")
    if contrib:
        st.markdown("**What moved the score**")
        for part, value in sorted(contrib.items(), key=lambda kv: -abs(kv[1])):
            if part == "persistence" and not e.get("persistence"):
                continue
            direction = "raised" if value > 0 else "lowered"
            st.markdown(f"- {PART_NAME[part]}: {direction} it {strength(value)} ({value:+.2f})")
        st.caption("Numbers in brackets are log-odds; they add up to the score.")
    st.caption(f"Every number above is checked against the model's record ({mode} wording).")
    medicines_block(e["atc3"])


def medicines_block(atc3):
    eml = load_eml()
    if not eml:
        return
    st.markdown("**Essential medicines in this class (WHO Model List, 2025)**")
    meds = eml["classes"].get(atc3, [])
    if not meds:
        st.caption("None on the WHO Essential Medicines List (2025).")
        return
    st.markdown(", ".join(m["name"] for m in meds))
    st.caption("Reference list only. Check your national formulary before prescribing.")


def card(e, phrase, ollama_model, given, threshold=None, key="main", status=None):
    with st.container(key=f"rxcard_{key}_{e['atc3']}"):
        badges = [f'<span class="mr-badge {status[0]}">{esc(status[1])}</span>'] if status else []
        if e["interactions"]:
            badges.append('<span class="mr-badge warn">⚠ Known interaction pair</span>')
        if given is not None and e["atc3"] in given:
            badges.append('<span class="mr-badge ok">✓ Given in reality</span>')
        meta = []
        pos = {k: v for k, v in e.get("contributions", {}).items() if v > 0}
        if pos:
            meta.append(f"<b>Main reason:</b> {esc(PART_NAME[max(pos, key=pos.get)].lower())}")
        eml = load_eml()
        meds = eml["classes"].get(e["atc3"], []) if eml else []
        if meds:
            names = ", ".join(m["name"] for m in meds[:3])
            more = f" and {len(meds) - 3} more" if len(meds) > 3 else ""
            meta.append(f"<b>Essential medicines:</b> {esc(names + more)}")
        head = (f'<div><span class="mr-name">{esc(e["name"])}</span><span class="mr-code">{esc(e["atc3"])}</span>'
                + (f'<div class="mr-badges">{"".join(badges)}</div>' if badges else "") + "</div>")
        st.markdown(f'<div class="mr-card-top">{head}{meter(e["prob"], threshold)}</div>'
                    + "".join(f'<div class="mr-meta">{m}</div>' for m in meta), unsafe_allow_html=True)
        with st.expander("Why this suggestion?"):
            reasons_block(e, phrase, ollama_model)


def show_suggestions(evs, phrase, ollama_model, given=None, key="main", threshold=None):
    pairs = interaction_pairs(evs)
    # Order: the interaction warning first (it carries its own count), then one toolbar row with the figures,
    # the sort switch and the filter.
    if pairs:
        listing = "\n".join(f"- {a} **with** {b}" for a, b in pairs)
        note = "\n\nReview before prescribing both. " + DDI_SCOPE
        if len(pairs) <= 5:
            st.warning("**Possible interactions**\n\n" + listing + note, icon=":material/warning:")
        else:
            with st.container(key=f"rxddi_{key}"), \
                    st.expander(f"⚠ {len(pairs)} possible interactions: review"):
                st.markdown(listing + note)
    if not evs:
        st.info("No class reaches the threshold. Add earlier admissions, or check a class below.")
        return
    chips = [(len(evs), "suggestions", "Drug classes whose score reaches the suggestion threshold.", "")]
    if given is not None:
        chips.append((f"{sum(1 for e in evs if e['atc3'] in given)} of {len(evs)}", "given",
                      "Suggested classes that were actually given at this visit (in reality).", ""))
    elif threshold is not None:
        chips.append((_pct(threshold), "threshold", "A class is suggested when its score reaches this value; the "
                      "line on each score bar marks it.", ""))
    c, a, b = st.columns([1.3, 1, 1.1], vertical_alignment="center", gap="small")
    c.markdown('<div class="kv-row">' + "".join(
        f'<span class="kv{cls}" title="{esc(tip)}"><b>{esc(v)}</b>{esc(k)}</span>' for v, k, tip, cls in chips)
        + "</div>", unsafe_allow_html=True)
    arrange = a.segmented_control("Sort", ["By system", "By score"], default="By system",
                                  key=f"arr_{key}", persist_state=KEEP, label_visibility="collapsed") or "By system"
    q = b.text_input("Filter the list", key=f"flt_{key}", placeholder="Filter, e.g. statin",
                     label_visibility="collapsed", icon=":material/filter_list:")
    if q.strip():
        labels = [f"{e['name']} ({e['atc3']})" for e in evs]
        kw = S.keywords_for(labels, "med", [e["atc3"] for e in evs])
        keep = set(S.search(q, labels, kw, k=len(evs)))
        evs = [e for i, e in enumerate(evs) if i in keep]
        st.caption(f"{len(evs)} match.")
    if arrange == "By score":
        shown = evs
        if len(evs) > TOP_N:
            if not st.toggle("Show all", key=f"all_{key}", persist_state=KEEP):
                shown = evs[:TOP_N]
            st.caption(f"Top {len(shown)} of {len(evs)}.")
        for e in shown:
            card(e, phrase, ollama_model, given, threshold, key)
        return
    groups = {}
    for e in evs:
        groups.setdefault(BODY_SYSTEM.get(e["atc3"][0], "Other"), []).append(e)
    order = sorted(groups, key=lambda g: -max(e["prob"] for e in groups[g]))
    for g in order:
        items = groups[g]
        top = max(e["prob"] for e in items)
        warn = ", interaction ⚠" if any(e["interactions"] for e in items) else ""
        st.markdown(f'<div class="mr-group"><b>{esc(g)}</b><span>{len(items)} classes, top {_pct(top)}{warn}</span></div>',
                    unsafe_allow_html=True)
        for e in items:
            card(e, phrase, ollama_model, given, threshold, key)


# ------------------------------------------------------------------ input fields
def _add(key, idx):
    if idx not in st.session_state.get(key, []):
        st.session_state[key] = list(st.session_state.get(key, [])) + [idx]
    st.session_state[f"q_{key}"] = ""


def _box_style():
    """The search box lives in its own frame, so its border and focus glow are set here, not in ui.css."""
    c = INK["dark" if st.context.theme.type == "dark" else "light"]
    return {"searchbox": {"control": {
        "backgroundColor": c["field"], "border": f"1px solid {c['field-line']}", "borderRadius": 8, "minHeight": 42,
        "transition": "border-color .15s ease, box-shadow .15s ease",
        "&:hover": {"border": f"1px solid {c['ink']}"},
        "&:focus-within": {"border": f"1px solid {c['ink']}", "boxShadow": f"0 0 0 3px {c['ink-soft']}"}}}}


def _added_from_box(key, idx):
    """Searchbox submit: add the pick and forget it, so the same item can be picked again after removal."""
    _add(key, idx)
    st.session_state[f"sb_{key}"]["result"] = None


def picker(title, help_text, labels, keywords, freq, key, placeholder, common_n=5):
    st.session_state.setdefault(key, [])
    n = len(st.session_state[key])
    st.markdown(f"**{title}**" + (f"  ·  {n} added" if n else ""), help=help_text)
    chosen = set(st.session_state[key])
    common = ([i for i in sorted(range(len(labels)), key=lambda i: -freq[i]) if i not in chosen][:8]
              if freq is not None and common_n else [])
    if st_searchbox is not None:
        # Live dropdown: the search runs on each keystroke (debounced) and a pick is added at once.
        # Before anything is typed the box lists the most common choices in the training data.
        common_opts = [(labels[i], i) for i in common]
        st_searchbox(lambda q: [(lab, i) for i, lab, _ in S.suggest(q, labels, keywords, freq, 16)
                                if i not in chosen][:8] if q.strip() else common_opts,
                     placeholder=placeholder, key=f"sb_{key}", clear_on_submit=True, default_options=common_opts,
                     submit_function=lambda i: _added_from_box(key, i), debounce=120,
                     style_overrides=_box_style())
        q = ""
    else:
        q = st.text_input(title, key=f"q_{key}", placeholder=placeholder, label_visibility="collapsed")
    if q.strip():
        hits = [h for h in S.search(q, labels, keywords, freq, k=12) if h not in chosen][:6]
        if not hits:
            st.caption("No match. Try a synonym, abbreviation or code.")
        for h in hits:
            st.button(f"＋ {labels[h]}", key=f"add_{key}_{h}", on_click=_add, args=(key, h), width="stretch")
    elif st_searchbox is None and common:
        with st.expander("Common choices in the training data"):
            for h in common[:common_n]:
                st.button(f"＋ {labels[h]}", key=f"com_{key}_{h}", on_click=_add, args=(key, h),
                          width="stretch")
    st.multiselect("Added", range(len(labels)), key=key, persist_state=KEEP, label_visibility="collapsed",
                   format_func=lambda i: labels[i], placeholder="Nothing added")


def _clear():
    for k in list(st.session_state):
        if k.startswith(("np_", "q_np_", "sb_np_", "flt_new", "arr_new", "all_new")):
            del st.session_state[k]


def _load_example(lm, i=None):
    i = st.session_state.get("ex_pick") if i is None else i
    if i is None:
        return
    ex = lm.vocab["examples"][i]
    _clear()
    st.session_state["np_diag"] = list(ex["diag"])
    st.session_state["np_proc"] = list(ex["proc"])
    earlier = list(reversed(ex["earlier"]))[:MAX_EARLIER]  # most recent first, as on screen
    st.session_state["np_n"] = len(earlier)
    for j, meds in enumerate(earlier):
        st.session_state[f"np_prev_{j}"] = list(meds)


def quick_guide(lm):
    """Short steps for the ? popover; the full text is on the Guide page."""
    if not lm:
        return None
    return ("1. **Add** diagnoses, procedures or earlier drug classes. Type a word, abbreviation or code.\n"
            f"2. **Read** the suggestions. The line on each bar is the {_pct(lm.threshold)} threshold.\n"
            "3. **Open** *Why this suggestion?* to check the reasons.")


def guide_text(lm):
    w = lm.weights()
    if True:
        st.markdown(
            "1. **Add** diagnoses, procedures and earlier drug classes on the left. Type a word, abbreviation or "
            "code (e.g. *heart attack*, *HTN*, *I10*, *statin*) and pick a match. Or click an example.\n"
            "2. **Read** the suggestions on the right: drug class (ATC level 3), score and main reason. Possible "
            "interactions are listed first.\n"
            "3. **Open** *Why this suggestion?* to see the reasons and what moved the score.")
        msg = (f"**How it decides:** a class is suggested at a score of {_pct(lm.threshold)} or more. The score "
               "combines how often the class is given in general, this patient's earlier admissions, and what was "
               "given at similar past admissions.")
        if abs(w["w_knn"]) < 0.05:
            msg += (f" In this demo the last part has almost no weight ({w['w_knn']:+.2f}): diagnoses and procedures "
                    "barely change the suggestions; earlier admissions do.")
        st.info(msg)


def example_rows(lm):
    """Examples under the inputs, one click fills the form (the usual pattern in Hugging Face demos)."""
    with st.container(key="rxpanel_ex"):
        step(None, "Examples", "Test patients from the demo data. Click to fill the form.", icon="folder_open")
        for i, ex in enumerate(lm.vocab["examples"]):
            main = ex["label"].split(": ", 1)[-1]
            meta = f"{len(ex['diag'])} dx, {len(ex['proc'])} proc, {len(ex['earlier'])} earlier"
            st.button(f"{main} :gray[({meta})]", key=f"ex_{i}", on_click=_load_example, args=(lm, i),
                      type="tertiary", width="stretch", icon=":material/person:")


def _chat_toggle():
    st.session_state["rxchat_open"] = not st.session_state.get("rxchat_open", False)


def _chat_add(i):
    """A pick from the dock's search box: newest last, no repeats, last 4 kept."""
    log = [x for x in st.session_state.get("rxchat_log", []) if x != i] + [i]
    st.session_state["rxchat_log"] = log[-4:]
    st.session_state["sb_rxchat"]["result"] = None


def _chat_answer(lm, part, evs, i, n, phrase, ollama_model, one):
    e = dict(next(x for x in one if x["drug"] == i))
    suggested = {x["atc3"] for x in evs}
    keep = [(c, m) for c, m in zip(e["interactions"], e["interaction_names"]) if c in suggested]
    e["interactions"], e["interaction_names"] = [c for c, _ in keep], [m for _, m in keep]
    status = (("ink", "Suggested") if e["atc3"] in suggested else
              ("muted", f"Not suggested, below {_pct(lm.threshold)}"))
    card(e, phrase, ollama_model, None, lm.threshold, key=f"chat{n}", status=status)


def chat_dock(lm, part, evs, phrase, ollama_model):
    """"Check a class": a launcher at the bottom right opens a chat-style panel. The search runs as you type
    (BM25 ranking with typo tolerance, code/search.py); each pick adds the question and its answer card. The answers
    are the model's own scores and checked reasons, not generated text."""
    is_open = st.session_state.get("rxchat_open", False)
    with st.container(key="rxchat_fab"):
        st.button("Close" if is_open else "Check a class", key="rxchat_btn", on_click=_chat_toggle, type="primary",
                  icon=":material/close:" if is_open else ":material/search:",
                  help=None if is_open else "Score and reasons for any drug class, for this patient")
    if not is_open:
        return
    with st.container(key="rxchat"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                          key="rxchat_head"):
            step(None, "Check a class", icon="search")
            if st.session_state.get("rxchat_log"):
                st.button("Clear", key="rxchat_clear", type="tertiary", icon=":material/restart_alt:",
                          on_click=lambda: st.session_state.update(rxchat_log=[]))
        log = st.session_state.get("rxchat_log", [])
        one = E.evidence(part, lm.vocab["med_code"], lm.names, lm.ddi, 0.0, lm.train_share()) if log else []
        with st.container(key="rxchat_msgs"):  # column-reverse in ui.css: newest at the bottom, scrolled into view
            for n, i in reversed(list(enumerate(log))):
                with st.container(key=f"rxchat_turn{n}"):
                    st.markdown(f'<div class="rx-q">{esc(lm.med_labels[i])}</div>', unsafe_allow_html=True)
                    _chat_answer(lm, part, evs, i, n, phrase, ollama_model, one)
            if not log:
                st.markdown('<div class="rx-a">Type any drug or class to see its score for this patient and the '
                            'reasons, suggested or not.</div>', unsafe_allow_html=True)
        labels, kw, freq = lm.med_labels, lm.kw["med"], lm.freq.get("med")
        if st_searchbox is not None:
            st_searchbox(lambda q: [(lab, i) for i, lab, _ in S.suggest(q, labels, kw, freq, 8)] if q.strip()
                         else [], placeholder="e.g. warfarin, insulin, N02A", key="sb_rxchat",
                         clear_on_submit=True, submit_function=_chat_add, debounce=100,
                         style_overrides={"searchbox": {**_box_style()["searchbox"], "optionEmpty": "hidden"}})
        else:
            q = st.text_input("Check a drug class", key="q_np_look", label_visibility="collapsed",
                              icon=":material/search:", placeholder="e.g. warfarin, insulin, N02A")
            hits = S.search(q, labels, kw, freq, k=1) if q.strip() else []
            if q.strip() and not hits:
                st.caption("No match. Try a drug name, class or ATC code.")
            if hits:
                one = one or E.evidence(part, lm.vocab["med_code"], lm.names, lm.ddi, 0.0, lm.train_share())
                _chat_answer(lm, part, evs, hits[0], "q", phrase, ollama_model, one)


def new_patient_tab(lm, phrase, ollama_model):
    voc = lm.vocab
    form, out = st.columns([2, 3], gap="large")
    with form, st.container(key="rxpanel_in"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                          key="rxhead_in"):
            step(None, "Patient", icon="person")
            st.button("Clear", on_click=_clear, type="tertiary", icon=":material/restart_alt:", key="clear_form",
                      help="Clear the form")
        with st.container(key="rxsec_diag"):
            picker("Diagnoses", "ICD-9 or ICD-10 codes for this admission.",
                   voc["diag"], lm.kw["diag"], lm.freq.get("diag"), "np_diag",
                   "Search, e.g. sepsis, HTN, I10")
        with st.container(key="rxsec_proc"):
            picker("Procedures", "ICD procedure codes for this admission.",
                   voc["proc"], lm.kw["proc"], lm.freq.get("proc"), "np_proc",
                   "Search, e.g. ventilation, transfusion")
        with st.container(key="rxsec_prev"):
            st.markdown("**Earlier admissions**", help="The strongest signal in this model. Enter the most recent "
                        "first.")
            n_prev = st.number_input("Number of earlier admissions", 0, MAX_EARLIER, key="np_n", persist_state=KEEP)
            earlier = []
            for j in range(int(n_prev)):
                title = "Last admission" if j == 0 else f"Admission {j + 1} back"
                picker(f"{title}: drug classes", "Drug classes given at that admission.", lm.med_labels,
                       lm.kw["med"], lm.freq.get("med"), f"np_prev_{j}",
                       "Search, e.g. statin, insulin, C10A", common_n=5)
                earlier.append(list(st.session_state.get(f"np_prev_{j}", [])))
    if voc.get("examples"):
        with form:
            example_rows(lm)
    diag = list(st.session_state.get("np_diag", []))
    proc = list(st.session_state.get("np_proc", []))
    part = lm.part(diag, proc, list(reversed(earlier)))
    evs = E.evidence(part, voc["med_code"], lm.names, lm.ddi, lm.threshold, lm.train_share())
    with out, st.container(key="rxpanel_out"):
        with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center",
                          key="rxhead_out"):
            step(None, "Suggestions", icon="medication")
            if diag or proc or any(earlier):
                summary_line(diag, proc, earlier)
        st.info(NOT_CONSIDERED, icon=":material/info:")
        if not (diag or proc or any(earlier)):
            # With nothing entered the score is only how often a class is given to inpatients in general, so no
            # suggestions are shown; the general list stays one click away and is labelled as such.
            st.markdown('<div class="mr-empty"><span class="ic" aria-hidden="true">clinical_notes</span>'
                        '<b>Add patient details to see suggestions</b>'
                        '<span>Or pick an example below the form.</span></div>', unsafe_allow_html=True)
            with st.expander("Common inpatient classes (not patient-specific)"):
                show_suggestions(evs, phrase, ollama_model, key="new", threshold=lm.threshold)
        else:
            show_suggestions(evs, phrase, ollama_model, key="new", threshold=lm.threshold)
    chat_dock(lm, part, evs, phrase, ollama_model)  # fixed to the bottom right of the screen (ui.css)


# ------------------------------------------------------------------ example visits
def examples_tab(data, phrase, ollama_model):
    visits = data["visits"]
    texts = [" ".join(v["diagnoses"] + v["procedures"] + v["given"]) for v in visits]
    kw = [" ".join(S.keywords_for(v["diagnoses"], "diag")) + " " +
          " ".join(S.keywords_for(v["given"], "med", [g.rsplit("(", 1)[-1].rstrip(")") for g in v["given"]]))
          for v in visits]

    def label(i):
        v = visits[i]
        first = v["diagnoses"][0] if v["diagnoses"] else "no diagnosis codes"
        return f"{v['split'].title()} patient {v['patient'] + 1}, visit {v['visit'] + 1}: {first[:70]}"

    if st_searchbox is not None:
        # Search as you type over every visit's diagnoses, procedures and drugs given (BM25 ranking with typo
        # tolerance, code/search.py). The list stays empty until something is typed.
        def opt(i, q=""):
            """Option text; while searching it shows the diagnosis, procedure or drug that matched."""
            v = visits[i]
            items = v["diagnoses"] + v["procedures"] + v["given"]
            hit = S.search(q, items, None, k=1) if q.strip() and items else []
            if not hit:
                return (f"{label(i)}  ({len(v['diagnoses'])} dx, {len(v['procedures'])} proc)", i)
            return (f"{v['split'].title()} patient {v['patient'] + 1}, visit {v['visit'] + 1}: "
                    f"{items[hit[0]][:80]}", i)
        i = st_searchbox(lambda q: [opt(h, q) for h in S.search(q, texts, kw, k=12)] if q.strip() else [],
                         placeholder=f"Search {len(visits)} visits: diagnosis, procedure, drug or code "
                                     "(e.g. pneumonia, insulin, A10A)",
                         key="sb_examples", debounce=120,
                         style_overrides={"searchbox": {**_box_style()["searchbox"], "optionEmpty": "hidden"}})
    else:
        q = st.text_input("Search visits", key="q_examples", icon=":material/search:", label_visibility="collapsed",
                          placeholder="Search visits, e.g. pneumonia, insulin, A10A")
        match = S.search(q, texts, kw, k=len(visits)) if q.strip() else list(range(len(visits)))
        if not match:
            st.warning("No visit matches that search.")
            return
        i = st.selectbox("Visit", match, format_func=label, key="ex_visit", persist_state=KEEP, index=None,
                         placeholder=f"Pick a visit ({len(match)} of {len(visits)})", label_visibility="collapsed")
    if i is None:  # nothing until a visit is picked
        st.markdown('<div class="mr-empty"><span class="ic" aria-hidden="true">folder_open</span>'
                    '<b>Search or pick a visit to compare</b><span>Suggestions appear next to what was actually '
                    'given.</span></div>', unsafe_allow_html=True)
        return
    v = visits[i]
    left, right = st.columns([2, 3], gap="large")
    with left, st.container(key="rxpanel_vis"):
        step(None, "This visit", icon="person")
        st.markdown("**Diagnoses**\n\n" + "\n".join(f"- {x}" for x in v["diagnoses"][:15]))
        if len(v["diagnoses"]) > 15:
            st.caption(f"and {len(v['diagnoses']) - 15} more")
        if v["procedures"]:
            st.markdown("**Procedures**\n\n" + "\n".join(f"- {x}" for x in v["procedures"][:10]))
        with st.expander("Drugs actually given"):
            st.markdown("\n".join(f"- {x}" for x in v["given"]))
    with right, st.container(key="rxpanel_sug"):
        step(None, "Suggestions", icon="medication")
        given = {g.rsplit("(", 1)[-1].rstrip(")") for g in v["given"]}
        show_suggestions(v["suggestions"], phrase, ollama_model, given=given, key="example",
                         threshold=data.get("threshold"))


# ------------------------------------------------------------------ page
def model_details(mi):
    lines = [f"- **Data:** {mi['data']}"]
    p = mi.get("patients")
    if p:
        lines.append(f"- **Patients:** {p.get('train')} for training, {p.get('eval')} for tuning, {p.get('test')} for "
                     "testing (split by patient)")
    lines.append(f"- **Training admissions:** {mi['train_visits']}")
    lines.append(f"- **Codes known:** {mi['n_diag']} diagnoses, {mi['n_proc']} procedures, {mi['n_med']} drug classes")
    lines.append(f"- **Suggestion threshold:** {_pct(mi['threshold'])} (tuned on the tuning patients)")
    t = mi.get("test")
    if t:
        lines.append(f"- **Test results** ({t.get('visits')} admissions): Jaccard {t['jaccard']:.2f}, F1 {t['f1']:.2f}, "
                     f"interaction rate among suggestions {t['ddi_rate']:.3f}")
    lines.append(f"- **Built:** {mi['built']}" + (f", code version {mi['commit']}" if mi.get("commit") else ""))
    st.markdown("\n".join(lines))
    st.caption("A small open demo set: results on the full credentialed data will differ.")


def glossary():
    with st.container(border=True):
        st.markdown("#### Glossary")
        st.markdown(
            "- **Drug class**: level 3 of the WHO ATC classification (e.g. C07A, beta blocking agents). The model "
            "suggests classes, not individual drugs or doses.\n"
            "- **Score**: the model's estimated probability that the class is given at this admission. High: 70% or "
            "more; medium: 50 to 69%; low: below 50% but at or above the suggestion threshold.\n"
            "- **Suggestion threshold**: the score from which a class is suggested, chosen on validation visits.\n"
            "- **Known interaction pair**: the two classes form a pair in the interaction table used by the model. "
            + DDI_SCOPE + " Pairs outside that table are not flagged.\n"
            "- **Earlier admissions**: previous hospital admissions of the same patient; the drug classes given at "
            "the last one, and how often each was given before, feed the score.\n"
            "- **Essential medicines in this class**: medicines of that ATC class on the WHO Model List of Essential "
            "Medicines (24th list, 2025). Shown for reference; availability differs by country.\n"
            "- **Checked reasons**: each reason sentence is generated from the model's own numbers and checked "
            "against them before it is shown.")


def banner(a):
    st.warning(BANNER_PRIVATE if a.private else BANNER_PUBLIC, icon=":material/warning:")


def sidebar(a, lm, accounts_on=True):
    with st.sidebar:
        st.markdown('<div class="sb-h">About</div>', unsafe_allow_html=True)
        st.markdown(f"Research prototype. {APP_NAME} suggests drug classes (WHO ATC level 3), shows why, and flags "
                    "known interactions. A clinician decides.")
        st.markdown('<div class="sb-h">Data</div>', unsafe_allow_html=True)
        st.markdown("The author's own build, kept on this machine." if a.private else
                    "The open MIMIC-IV demo (100 patients, ODbL licence).")
        st.markdown('<div class="sb-h">Privacy</div>', unsafe_allow_html=True)
        st.markdown("Nothing you enter is saved or logged. An optional account keeps only your name, role and "
                    "preferences; the password is hashed." if accounts_on else
                    "Nothing you enter is saved or logged. There are no accounts.")
        phrase = False
        if __import__("os").environ.get("OLLAMA", "on").lower() != "off":  # off on the Space: no local model there
            st.markdown('<div class="sb-h">Settings</div>', unsafe_allow_html=True)
            phrase = st.toggle("Rephrase reasons (local Ollama)", value=False, key="phrase", persist_state=KEEP,
                               help="Runs on this computer only. A rephrased sentence is shown only if it keeps "
                                    "every number and code; otherwise the original is shown.")
        st.caption("Nothing is sent to an outside service.")
        if lm and lm.vocab.get("model_info"):
            with st.expander("Model details"):
                model_details(lm.vocab["model_info"])
    return phrase


def main():
    a = args()
    st.set_page_config(page_title=APP_NAME, page_icon=str(ROOT / "resources" / "brand" / "rxplain_icon_light.svg"),
                       layout="wide", initial_sidebar_state="collapsed")
    SH.css(Path(__file__).with_name("ui.css"))
    accounts_on = __import__("os").environ.get("ACCOUNTS", "on").lower() != "off"
    brand = SH.Brand(APP_NAME, TAGLINE, cookie="rxplain_session",
                     accounts_path=Path(__import__("os").environ.get("ACCOUNTS_PATH")
                                        or Path.home() / ".rxplain" / "accounts.json"),
                     page_paths=["", "new", "examples", "guide", "account"],
                     accounts_on=accounts_on)
    mode = "dark" if st.context.theme.type == "dark" else "light"
    palette(mode)
    st.logo(str(ROOT / "resources" / "brand" / f"rxplain_{mode}.svg"), size="large",
            icon_image=str(ROOT / "resources" / "brand" / f"rxplain_{mode}.svg"))
    lm = load_live(a.build)
    data = load_evidence(a.evidence or str(Path(a.build) / "evidence.json"))
    phrase = sidebar(a, lm, accounts_on)
    pages = {}

    def new_patient():
        SH.header(brand, "New patient", "Add the admission. Suggestions update as you type.",
                  account_page=pages.get("account"), guide=quick_guide(lm),
                  links=[(pages["examples"], "Example visits", ":material/folder_open:"),
                         (pages["guide"], "Guide and glossary", ":material/menu_book:")])
        banner(a)
        if lm:
            new_patient_tab(lm, phrase, a.ollama_model)
        else:
            st.error("No model build found. Run code/train_demo.py, code/export_evidence.py and code/live.py first.")

    def example_visits():
        SH.header(brand, "Example visits", "Test admissions, with what was actually given.",
                  account_page=pages.get("account"),
                  guide="1. **Search** a diagnosis, drug or code.\n"
                        "2. **Pick** a visit.\n"
                        "3. **Compare** the suggestions with *Given in reality*.",
                  links=[(pages["new"], "New patient", ":material/stethoscope:")])
        banner(a)
        if data:
            examples_tab(data, phrase, a.ollama_model)
        else:
            st.info("No pre-computed visits in this build. Run code/export_evidence.py to add them.")

    def guide():
        SH.header(brand, "Guide", "How to use Rxplain, how it decides, and key terms.",
                  account_page=pages.get("account"))
        if lm:
            with st.container(border=True):
                guide_text(lm)
        glossary()
        if lm and lm.vocab.get("model_info"):
            with st.container(border=True):
                st.markdown("#### Model details")
                model_details(lm.vocab["model_info"])

    def account():
        signed = SH.current_user(brand) is not None
        SH.header(brand, "Account", "Your profile, password and sign-in." if signed else
                  "Optional. Sign in to keep your name, role and preferences.", account_page=pages.get("account"))
        SH.account_page(brand)

    pages["new"] = st.Page(new_patient, title="New patient", icon=":material/stethoscope:", url_path="new",
                           default=True)
    pages["examples"] = st.Page(example_visits, title="Example visits", icon=":material/folder_open:",
                                url_path="examples")
    pages["guide"] = st.Page(guide, title="Guide", icon=":material/menu_book:", url_path="guide")
    if accounts_on:  # with ACCOUNTS=off (the Space) there is no account page at all
        pages["account"] = st.Page(account, title="Account", icon=":material/account_circle:", url_path="account")
    st.navigation(list(pages.values()), position="top").run()
    SH.footer(brand, [
        "Research prototype, not a medical device. A clinician always decides.",
        "Medicine names: The selection and use of essential medicines, 2025: WHO Model List of Essential Medicines, "
        "24th list. Geneva: WHO; 2025 (CC BY-NC-SA 3.0 IGO), adapted by drug class; ATC codes partly from the WHO "
        "Collaborating Centre for Drug Statistics Methodology ATC/DDD Index. Not created or endorsed by WHO.",
        "Data: MIMIC-IV clinical database demo (PhysioNet, ODbL). Interaction pairs: TWOSIDES as preprocessed by "
        "SafeDrug."])


if __name__ == "__main__":
    main()
