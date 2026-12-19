"""Shared helpers: text cleaning, scam-signal flags, dataset loaders, prediction."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w-]+\.(?:com|net|org|pk|info|xyz|top|co|ly|me|cc|site)\b\S*)", re.I)
PHONE_RE = re.compile(r"(?:\+?92|\b0)3\d{2}[-\s]?\d{7}|\b\d{10,13}\b")

# English + Roman Urdu scam signals (used for EDA, Power BI and the app's "why" panel)
SUSPICIOUS = [
    "otp", "pin", "cnic", "password", "verify", "blocked", "suspend", "suspended", "expire", "expired",
    "urgent", "immediately", "click", "link", "claim", "prize", "winner", "won", "lottery", "reward",
    "jazzcash", "easypaisa", "bank", "account", "bisp", "ehsaas", "benazir", "free",
    "inaam", "inam", "jeet", "jeeta", "raqam", "band", "fori", "shanakhti", "tasdeeq", "call karen", " khushkhabri", "Jeeto Pakistan",
]


def clean_text(t) -> str:
    """Lowercase, replace URLs/phones/numbers with tokens, strip symbols."""
    t = "" if pd.isna(t) else str(t)
    t = URL_RE.sub(" urltoken ", t)
    t = PHONE_RE.sub(" phonetoken ", t)
    t = t.lower()
    t = re.sub(r"\d+", " num ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def keyword_hits(clean: str):
    words = set(clean.split())
    return [k for k in SUSPICIOUS if k in words]


def signal_flags(raw: str) -> dict:
    raw = "" if pd.isna(raw) else str(raw)
    c = clean_text(raw)
    return {
        "has_url": int(bool(URL_RE.search(raw))),
        "has_phone": int(bool(PHONE_RE.search(raw))),
        "keyword_count": len(keyword_hits(c)),
        "length": len(raw),
    }


# ---------------------------------------------------------------- loaders
TEXT_COLS = ["text", "message", "sms", "body", "msg", "content", "sms_text", "message_text", "raw_text"]
LABEL_COLS = ["label", "class", "category", "type", "target", "labels", "spam", "is_spam"]
MAIN_MAP = {"ham": "ham", "legitimate": "ham", "spam": "spam", "smishing": "smishing", "phishing": "smishing"}
# Pak Spam Guard extra columns kept for Power BI slicing (ignored if the file does not have them)
EXTRA_COLS = ["scam_type", "language", "url_present", "url_harmful"]
SCAM_WORDS = {"spam", "smishing", "phishing", "scam", "fraud", "malicious", "1", "yes"}
HAM_WORDS = {"ham", "legitimate", "legit", "safe", "normal", "benign", "0", "no"}


def _read_any(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    last = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last = e
    raise last


def _pick(df, candidates, what):
    lower = {c.lower().strip(): c for c in df.columns}
    for c in candidates:
        if c in lower:
            return lower[c]
    raise ValueError(f"Could not find the {what} column. Columns found: {list(df.columns)}. "
                     f"Rename one to any of {candidates}.")


def load_main(path) -> pd.DataFrame:
    """Pak Spam Guard (ham/spam) or Mendeley SMS Phishing (ham/spam/smishing) -> text, label (+ scam_type, language if present)."""
    df = _read_any(path)
    t, l = _pick(df, TEXT_COLS, "text"), _pick(df, LABEL_COLS, "label")
    out = pd.DataFrame({"text": df[t], "label": df[l].astype(str).str.strip().str.lower()})
    lowcols = {c.lower().strip(): c for c in df.columns}
    for e in EXTRA_COLS:
        if e in lowcols:
            out[e] = df[lowcols[e]].fillna("").astype(str).str.strip()
    bad = set(out["label"]) - set(MAIN_MAP)
    if bad:
        raise ValueError(f"Unexpected labels {bad}; edit MAIN_MAP in src/common.py")
    out["label"] = out["label"].map(MAIN_MAP)
    return out.dropna(subset=["text"]).reset_index(drop=True)


def load_roman_urdu(path) -> pd.DataFrame:
    """Zenodo Roman Urdu dataset -> columns: text, label (ham/scam). Binary on purpose."""
    df = _read_any(path)
    t, l = _pick(df, TEXT_COLS, "text"), _pick(df, LABEL_COLS, "label")
    lab = df[l].astype(str).str.strip().str.lower()
    unknown = set(lab) - SCAM_WORDS - HAM_WORDS
    if unknown:
        raise ValueError(f"Unknown Roman Urdu labels {unknown}; add them to SCAM_WORDS/HAM_WORDS in src/common.py")
    out = pd.DataFrame({"text": df[t], "label": np.where(lab.isin(SCAM_WORDS), "scam", "ham")})
    return out.dropna(subset=["text"]).reset_index(drop=True)


# ---------------------------------------------------------------- prediction
def predict_with_conf(pipe, texts):
    """Return (labels, confidence, probability matrix) for raw texts."""
    cleaned = [clean_text(x) for x in texts]
    X = pipe.named_steps["tfidf"].transform(cleaned)
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)
    else:  # LinearSVC: softmax over decision scores (a rough confidence, not a calibrated probability)
        d = clf.decision_function(X)
        if d.ndim == 1:  # binary problem: one score -> two columns
            d = np.c_[-d, d]
        e = np.exp(d - d.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
    idx = p.argmax(axis=1)
    return clf.classes_[idx], p.max(axis=1), p
