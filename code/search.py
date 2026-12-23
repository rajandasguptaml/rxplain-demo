"""Search for the app's input fields, built like a small search engine (inverted index, BM25 ranking).

Index(labels, keywords, freq).search(query, k) -> indices of the best matches, best first.
search(query, labels, keywords, freq, k) -> the same, with the index built once and cached.
suggest(query, labels, keywords, freq, k) -> [(index, label, label with <mark> highlights)] for a type-ahead box.
keywords_for(labels, kind, codes) -> one string of extra search words per item (synonyms, example drug names).

Words may come in any order and every word must match. A word matches a term exactly, as its start (so results can
follow each keystroke), or inside it (4+ letters). A word that matches nothing that way may match with typos: one for
4-6 letters, two for 7+, first letter kept ("pnemonia" finds pneumonia; "hypertesn" finds hypertension). A word of
3 letters or fewer must start a word ("mi" finds "MI", not "admission"). Label matches rank above synonym matches and
rarer words weigh more. Codes used more often in the training data get a small boost (at most +15%), which
settles near-ties. ATC and ICD codes are part of each
label, so "C10A", "I10" or "I21.4" also work.
"""
import math
import re

# Everyday and abbreviated terms for diagnoses: (extra words, text that must appear in the ICD title, lower case).
DIAG_SYNONYMS = [
    ("high blood pressure htn bp", "hypertens"),
    ("dm sugar", "diabetes"),
    ("heart attack mi stemi nstemi", "myocardial infarction"),
    ("chf hf", "heart failure"),
    ("af afib", "atrial fibrillation"),
    ("ckd renal", "chronic kidney disease"),
    ("aki renal failure", "acute kidney failure"),
    ("copd", "chronic obstructive pulmonary"),
    ("blood infection septicemia", "sepsis"),
    ("high cholesterol", "hyperlipidemia"),
    ("high cholesterol", "hypercholesterolemia"),
    ("uti", "urinary tract infection"),
    ("stroke cva", "cerebral infarction"),
    ("gerd acid reflux heartburn", "reflux"),
    ("cad ihd coronary artery disease", "atherosclerotic heart disease"),
    ("smoker smoking", "nicotine dependence"),
    ("smoker smoking", "tobacco use"),
    ("low sodium", "hyponatremia"),
    ("low potassium", "hypokalemia"),
    ("high potassium", "hyperkalemia"),
    ("dvt clot", "deep vein"),
    ("clot", "thrombosis"),
    ("seizure fits", "epilep"),
    ("osa", "sleep apnea"),
    ("low thyroid", "hypothyroidism"),
    ("liver", "cirrhosis"),
    ("ards breathing", "respiratory failure"),
    ("drinking etoh", "alcohol"),
]

# Common names and example drugs for ATC level-3 classes present in the demo vocabulary.
MED_SYNONYMS = {
    "A02B": "ppi omeprazole pantoprazole h2 blocker famotidine acid ulcer",
    "A04A": "ondansetron nausea vomiting",
    "A06A": "laxative senna docusate lactulose bisacodyl constipation",
    "A07D": "loperamide diarrhoea diarrhea",
    "A10A": "insulin",
    "A10B": "metformin oral diabetes tablets glipizide",
    "A12A": "calcium carbonate",
    "A12B": "potassium chloride",
    "B01A": "blood thinner anticoagulant antiplatelet heparin enoxaparin warfarin aspirin clopidogrel apixaban",
    "B02B": "vitamin k",
    "B03B": "folic acid folate b12",
    "B05B": "iv fluids saline dextrose",
    "B05X": "electrolytes magnesium sulfate potassium chloride iv",
    "C01A": "digoxin",
    "C01B": "amiodarone",
    "C01C": "vasopressor inotrope norepinephrine dopamine dobutamine",
    "C01D": "nitrate nitroglycerin isosorbide",
    "C03A": "thiazide hydrochlorothiazide",
    "C03C": "loop diuretic furosemide water pill",
    "C03D": "spironolactone",
    "C07A": "beta blocker metoprolol carvedilol atenolol",
    "C08C": "ccb amlodipine nifedipine",
    "C08D": "diltiazem verapamil",
    "C09A": "ace inhibitor lisinopril enalapril",
    "C09C": "arb losartan valsartan",
    "C10A": "statin atorvastatin simvastatin cholesterol",
    "G04C": "bph tamsulosin finasteride prostate",
    "H02A": "steroid prednisone hydrocortisone dexamethasone methylprednisolone",
    "H03A": "levothyroxine thyroxine",
    "J01C": "penicillin amoxicillin ampicillin piperacillin antibiotic",
    "J01D": "cephalosporin ceftriaxone cefazolin cefepime carbapenem meropenem antibiotic",
    "J01E": "trimethoprim sulfamethoxazole bactrim antibiotic",
    "J01F": "macrolide azithromycin clindamycin antibiotic",
    "J01G": "aminoglycoside gentamicin antibiotic",
    "J01M": "quinolone ciprofloxacin levofloxacin antibiotic",
    "J01X": "vancomycin linezolid metronidazole antibiotic",
    "J02A": "antifungal fluconazole",
    "J05A": "antiviral acyclovir",
    "L04A": "immunosuppressant tacrolimus",
    "M01A": "nsaid ibuprofen ketorolac naproxen",
    "M04A": "gout allopurinol colchicine",
    "N01A": "propofol general anaesthesia anesthesia",
    "N01B": "lidocaine local anaesthetic",
    "N02A": "opioid morphine oxycodone hydromorphone fentanyl tramadol painkiller",
    "N02B": "paracetamol acetaminophen fever painkiller",
    "N03A": "antiepileptic levetiracetam phenytoin gabapentin seizure",
    "N05A": "antipsychotic haloperidol quetiapine olanzapine",
    "N05B": "benzodiazepine lorazepam diazepam anxiety",
    "N05C": "sedative midazolam zolpidem sleep",
    "N06A": "antidepressant ssri sertraline citalopram trazodone",
    "N07B": "nicotine replacement methadone addiction",
    "R03A": "salbutamol albuterol inhaler bronchodilator",
    "R03B": "ipratropium tiotropium budesonide inhaler",
    "R06A": "antihistamine diphenhydramine cetirizine",
    "S01E": "glaucoma eye drops",
    "V03A": "naloxone antidote",
}

_WORD = re.compile(r"[a-z0-9]+")
_DOT_IN_CODE = re.compile(r"(?<=[a-z0-9])\.(?=[a-z0-9])")   # "I21.4" -> "i214", as the codes are stored

# ranking weights (relative): how a query word matched a term, and in which field
EXACT, PREFIX, INFIX, FUZZY, FUZZY_PREFIX = 1.0, 0.55, 0.3, 0.45, 0.35
LABEL_BOOST, EXTRA_BOOST = 1.0, 0.8
BM25_K1, BM25_B = 1.2, 0.3   # low length normalisation: labels are short titles
FREQ_BOOST = 0.15   # popularity: up to +15% for the most used code (like a log1p field_value_factor)


def tokens(text):
    return _WORD.findall(_DOT_IN_CODE.sub("", text.lower()))


def keywords_for(labels, kind, codes=None):
    if kind == "med":
        return [MED_SYNONYMS.get(c, "") for c in codes]
    if kind == "diag":
        out = []
        for lab in labels:
            low = lab.lower()
            out.append(" ".join(words for words, pattern in DIAG_SYNONYMS if pattern in low))
        return out
    return [""] * len(labels)


def max_edits(token):
    """Typo budget, like Elasticsearch's fuzziness AUTO but one step stricter for short words."""
    n = len(token)
    return 0 if n < 4 else 1 if n < 7 else 2


def edit_distance(a, b, limit):
    """Damerau-Levenshtein distance (a swap of two neighbours counts once); returns limit + 1 when it is larger."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


class Index:
    """An inverted index over item labels (and extra search words such as synonyms) with BM25 ranking.

    Every query word must match each returned item (AND), exactly, as the start of a word, inside a word (words of
    4+ letters) or, when it matches nothing that way, within a small number of typos. Ties go to the items used most
    often in the training data, then to shorter labels."""

    def __init__(self, labels, keywords=None, freq=None):
        self.labels = list(labels)
        keywords = list(keywords) if keywords is not None else [""] * len(self.labels)
        self.freq = [math.log1p(f) for f in freq] if freq is not None else [0.0] * len(self.labels)
        self.post = {}                       # term -> {item: (count in label, count in extra words)}
        self.len_l, self.len_e = [], []
        for i, (lab, extra) in enumerate(zip(self.labels, keywords)):
            lw, ew = tokens(lab), tokens(extra or "")
            self.len_l.append(len(lw)); self.len_e.append(len(ew))
            for field, words in ((0, lw), (1, ew)):
                for w in words:
                    c = self.post.setdefault(w, {}).setdefault(i, [0, 0])
                    c[field] += 1
        n = max(len(self.labels), 1)
        self.avg_l = max(sum(self.len_l) / n, 1.0)
        self.avg_e = max(sum(self.len_e) / n, 1.0)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}
        self.terms = sorted(self.post)
        self.by_first = {}
        for t in self.terms:
            self.by_first.setdefault(t[0], []).append(t)

    # ---- which index terms a query word stands for
    def _prefixed(self, q):
        import bisect
        lo = bisect.bisect_left(self.terms, q)
        out = []
        for t in self.terms[lo:]:
            if not t.startswith(q):
                break
            out.append(t)
        return out

    def expand(self, q, fuzzy=False):
        """[(term, weight)] for one query word. Exact, prefix and (4+ letters) infix matches; with fuzzy=True, terms
        within the typo budget, and terms whose start is within it (for a word still being typed)."""
        out = {}
        if q in self.post:
            out[q] = EXACT
        for t in self._prefixed(q):
            out.setdefault(t, PREFIX)
        if len(q) > 3:
            for t in self.terms:
                if q in t and t not in out:
                    out[t] = INFIX
        if fuzzy and not out:
            d = max_edits(q)
            if d:
                for t in self.by_first.get(q[0], ()):   # like Elasticsearch prefix_length 1: the first letter is kept
                    e = edit_distance(q, t, d)
                    if e <= d:
                        out[t] = max(out.get(t, 0), FUZZY * (1 - 0.25 * (e - 1)))
                    elif len(t) > len(q):
                        e = min(edit_distance(q, t[:m], d) for m in (len(q) - 1, len(q), len(q) + 1) if m > 0)
                        if e <= d:
                            out[t] = max(out.get(t, 0), FUZZY_PREFIX * (1 - 0.25 * (e - 1)))
        return list(out.items())

    def _bm25(self, term, i):
        tl, te = self.post[term][i]
        idf = self.idf[term]
        s = 0.0
        for tf, ln, avg, boost in ((tl, self.len_l[i], self.avg_l, LABEL_BOOST), (te, self.len_e[i], self.avg_e, EXTRA_BOOST)):
            if tf:
                s += boost * idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * ln / avg))
        return s

    def _run(self, qs, fuzzy):
        scores = None
        for q in qs:
            best = {}
            for term, w in self.expand(q, fuzzy):
                for i in self.post[term]:
                    s = w * self._bm25(term, i)
                    if s > best.get(i, 0):
                        best[i] = s
            if not best:
                return {}
            scores = best if scores is None else {i: scores[i] + s for i, s in best.items() if i in scores}
            if not scores:
                return {}
        return scores or {}

    def search(self, query, k=8):
        qs = tokens(query)
        if not qs:
            return []
        scores = self._run(qs, fuzzy=False) or self._run(qs, fuzzy=True)
        fmax = max(self.freq) or 1.0
        scores = {i: s * (1 + FREQ_BOOST * self.freq[i] / fmax) for i, s in scores.items()}
        ranked = sorted(scores, key=lambda i: (-round(scores[i], 9), -self.freq[i], len(self.labels[i]), i))
        return ranked[:k]

    def matched_terms(self, query):
        """The index terms the query matched (for highlighting)."""
        qs = tokens(query)
        exact = [dict(self.expand(q)) for q in qs]
        return {t for q, e in zip(qs, exact) for t in (e or dict(self.expand(q, fuzzy=True)))}


_CACHE = {}


def index_for(labels, keywords=None, freq=None):
    """Build an Index once per distinct list of labels / keywords / frequencies and reuse it."""
    key = (tuple(labels), tuple(keywords) if keywords is not None else None, tuple(freq) if freq is not None else None)
    ix = _CACHE.get(key)
    if ix is None:
        if len(_CACHE) > 32:
            _CACHE.clear()
        ix = _CACHE[key] = Index(labels, keywords, freq)
    return ix


def search(query, labels, keywords, freq=None, k=8):
    """Indices of the best matches, best first (same call as before the index existed)."""
    return index_for(labels, keywords, freq).search(query, k)


def highlight(query, label, keywords=None, labels=None):
    """HTML-escaped label with the words the query matched wrapped in <mark>. Pass the full label list (and keywords)
    so typo matches are judged against the same vocabulary as the search."""
    import html
    ix = index_for(labels if labels is not None else [label], keywords)
    hit = ix.matched_terms(query)
    out, pos = [], 0
    low = label.lower()
    for m in re.finditer(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*", label):
        w = _DOT_IN_CODE.sub("", low[m.start():m.end()])
        out.append(html.escape(label[pos:m.start()]))
        piece = html.escape(m.group())
        out.append(f"<mark>{piece}</mark>" if w in hit else piece)
        pos = m.end()
    out.append(html.escape(label[pos:]))
    return "".join(out)


def suggest(query, labels, keywords=None, freq=None, k=8):
    """For a type-ahead box: [(index, label, label with <mark> highlights)] for the best matches."""
    ix = index_for(labels, keywords, freq)
    return [(i, labels[i], highlight(query, labels[i], keywords, labels)) for i in ix.search(query, k)]
