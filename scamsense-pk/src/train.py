"""Train + evaluate Logistic Regression, Linear SVM and Random Forest, then export CSVs for Power BI.

Usage:
  python src/train.py --main data/expanded_pakistan_spam_dataset_10k.csv --ru data/roman_urdu.csv
  python src/train.py --main data/sample/sample_main.csv --ru data/sample/sample_roman_urdu.csv   # synthetic smoke test
"""
import argparse, json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from common import (clean_text, keyword_hits, load_main, load_roman_urdu,
                    predict_with_conf, signal_flags, SUSPICIOUS)

SEED = 42
ROOT = Path(__file__).resolve().parents[1]


def make_pipe(clf):
    # word n-grams catch scam phrases; char n-grams survive Roman Urdu spelling variation (inaam/inam/inaaam)
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=30000)),
    ])
    return Pipeline([("tfidf", feats), ("clf", clf)])


MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                            {"clf__C": [0.5, 1, 5, 20]}),
    "Linear SVM": (LinearSVC(class_weight="balanced"),
                   {"clf__C": [0.1, 0.5, 1, 5]}),
    "Random Forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1),
                      {"clf__n_estimators": [200], "clf__max_depth": [None, 40]}),
}


def to_binary(arr):
    return np.where(np.asarray(arr) == "ham", "ham", "scam")


def eval_block(model, eval_name, y_true, y_pred, classes):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    sup = pd.Series(y_true).value_counts().reindex(classes).fillna(0).astype(int).values
    cls = pd.DataFrame({"model": model, "eval": eval_name, "class": classes, "precision": p, "recall": r, "f1": f, "support": sup})
    pm, rm, fm, _ = precision_recall_fscore_support(y_true, y_pred, labels=classes, average="macro", zero_division=0)
    yt_b, yp_b = to_binary(y_true), to_binary(y_pred)
    ps, rs, fs, _ = precision_recall_fscore_support(yt_b, yp_b, labels=["scam"], zero_division=0)
    summ = {"model": model, "eval": eval_name, "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": pm, "recall_macro": rm, "f1_macro": fm,
            "scam_precision": ps[0], "scam_recall": rs[0], "scam_f1": fs[0]}
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    cmdf = pd.DataFrame([{"model": model, "eval": eval_name, "actual": a, "predicted": b, "count": int(cm[i, j])}
                         for i, a in enumerate(classes) for j, b in enumerate(classes)])
    return summ, cls, cmdf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--ru", default=None)
    ap.add_argument("--out", default=str(ROOT / "powerbi" / "data"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    a = ap.parse_args()
    out, mdir = Path(a.out), Path(a.models)
    out.mkdir(parents=True, exist_ok=True); mdir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. load, clean, de-duplicate (duplicates across splits would leak) ----------
    df = load_main(a.main)
    df["clean"] = df["text"].map(clean_text)
    n_raw = len(df)
    n_exact = int(df["text"].duplicated().sum())
    # many rows are the same message template with only numbers/phones changed -> group them
    df["template_rows"] = df.groupby("clean")["text"].transform("size")
    df = df[df["clean"].str.len() > 0].drop_duplicates("clean").reset_index(drop=True)
    print(f"main dataset: {n_raw} rows | {n_exact} exact duplicates | {len(df)} unique message templates kept")
    audit = pd.DataFrame([{"raw_rows": n_raw, "exact_duplicate_rows": n_exact, "unique_templates_kept": len(df),
                           "rows_removed_pct": round(100 * (1 - len(df) / n_raw), 1)}])
    df.insert(0, "id", range(1, len(df) + 1))
    flags = pd.DataFrame([signal_flags(t) for t in df["text"]])
    df = pd.concat([df, flags], axis=1)

    # ---------- 2. split FIRST (80/20 stratified); validation = 5-fold CV inside the training set ----------
    tr, te = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    classes = sorted(df["label"].unique())
    df["split"] = np.where(df["id"].isin(tr["id"]), "train", "test")

    # ---------- 3. train / tune (TF-IDF lives inside the pipeline => fit on training folds only) ----------
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    summ, cls_rows, cm_rows, pred_rows, fitted, cvscores, params, lang_rows = [], [], [], [], {}, {}, {}, []
    ru = None
    if a.ru:
        ru = load_roman_urdu(a.ru)
        ru["clean"] = ru["text"].map(clean_text)
        ru = ru[ru["clean"].str.len() > 0].reset_index(drop=True)
        ru.insert(0, "id", range(1, len(ru) + 1))
        ru = pd.concat([ru, pd.DataFrame([signal_flags(t) for t in ru["text"]])], axis=1)
        print(f"roman urdu set: {len(ru)} rows ({(ru.label=='scam').sum()} scam)")

    for name, (clf, grid) in MODELS.items():
        print(f"\n== {name}: tuning ...")
        gs = GridSearchCV(make_pipe(clf), grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(tr["clean"], tr["label"])
        fitted[name], cvscores[name], params[name] = gs.best_estimator_, gs.best_score_, gs.best_params_
        print("   best", gs.best_params_, "cv macro-F1 = %.4f" % gs.best_score_)

        # final held-out TEST evaluation (touched once, after tuning)
        yp, conf, _ = predict_with_conf(gs.best_estimator_, te["text"].tolist())
        s, c, m = eval_block(name, "test (held-out)", te["label"].values, yp, classes)
        summ.append(s); cls_rows.append(c); cm_rows.append(m)
        pred_rows.append(pd.DataFrame({"model": name, "eval": "test (held-out)", "id": te["id"].values, "text": te["text"].values,
                                       "actual": te["label"].values, "predicted": yp, "confidence": conf,
                                       "has_url": te["has_url"].values, "has_phone": te["has_phone"].values,
                                       "keyword_count": te["keyword_count"].values,
                                       "language": te["language"].values if "language" in te else "n/a",
                                       "scam_type": te["scam_type"].values if "scam_type" in te else "n/a"}))
        if "language" in te:  # does it work equally well in English / Roman Urdu / Urdu script?
            for lang, g in te.assign(pred=yp).groupby("language"):
                lm = eval_block(name, f"test / {lang}", g["label"].values, g["pred"].values, classes)[0]
                lm["n_messages"] = len(g); lang_rows.append(lm)
        if ru is not None:  # out-of-domain check: Pakistan-specific Roman Urdu messages, ham vs scam
            ypr, confr, _ = predict_with_conf(gs.best_estimator_, ru["text"].tolist())
            ypr_b = to_binary(ypr)
            s, c, m = eval_block(name, "roman urdu (binary)", ru["label"].values, ypr_b, ["ham", "scam"])
            summ.append(s); cls_rows.append(c); cm_rows.append(m)
            pred_rows.append(pd.DataFrame({"model": name, "eval": "roman urdu (binary)", "id": ru["id"].values, "text": ru["text"].values,
                                           "actual": ru["label"].values, "predicted": ypr_b, "confidence": confr,
                                           "has_url": ru["has_url"].values, "has_phone": ru["has_phone"].values,
                                           "keyword_count": ru["keyword_count"].values,
                                           "language": "roman_urdu", "scam_type": "n/a"}))
        joblib.dump(gs.best_estimator_, mdir / (name.lower().replace(" ", "_") + ".joblib"))

    # ---------- 4. exports for Power BI ----------
    metrics = pd.DataFrame(summ)
    metrics["cv_f1_macro"] = metrics["model"].map(cvscores)
    metrics["best_params"] = metrics["model"].map(lambda m: json.dumps(params[m]))
    metrics.round(4).to_csv(out / "model_metrics.csv", index=False)
    pd.concat(cls_rows).round(4).to_csv(out / "class_metrics.csv", index=False)
    pd.concat(cm_rows).to_csv(out / "confusion_matrix.csv", index=False)
    preds = pd.concat(pred_rows)
    preds["correct"] = (preds["actual"] == preds["predicted"]).astype(int)
    preds["confidence"] = preds["confidence"].round(4)
    preds.to_csv(out / "predictions.csv", index=False)
    df.drop(columns=["clean"]).to_csv(out / "messages_enriched.csv", index=False)
    audit.to_csv(out / "dataset_audit.csv", index=False)
    if lang_rows:
        pd.DataFrame(lang_rows).round(4).to_csv(out / "language_metrics.csv", index=False)
    if "scam_type" in df:
        (df[df["label"] != "ham"].groupby("scam_type").size().rename("templates").reset_index()
           .sort_values("templates", ascending=False).to_csv(out / "scam_type_distribution.csv", index=False))
    dist = [df.groupby("label").size().rename("count").reset_index().assign(dataset="Mendeley SMS (cleaned)")]
    if ru is not None:
        dist.append(ru.groupby("label").size().rename("count").reset_index().assign(dataset="Roman Urdu"))
    pd.concat(dist)[["dataset", "label", "count"]].to_csv(out / "class_distribution.csv", index=False)

    kw = []  # how often each suspicious keyword shows up per class
    for lab, g in df.groupby("label"):
        hits = pd.Series([k for t in g["clean"] for k in keyword_hits(t)]).value_counts()
        kw += [{"label": lab, "keyword": k, "count": int(v), "share_of_class": round(v / len(g), 4)} for k, v in hits.items()]
    pd.DataFrame(kw).to_csv(out / "keyword_frequency.csv", index=False)

    lr = fitted["Logistic Regression"]  # most influential words per class (interpretability)
    names = lr.named_steps["tfidf"].get_feature_names_out()
    coefs = lr.named_steps["clf"].coef_
    rows = []
    cls_names = list(lr.named_steps["clf"].classes_)
    if coefs.shape[0] == 1:  # binary: one weight vector, positive = classes_[1]
        coefs = np.vstack([-coefs[0], coefs[0]])
    for i, cl in enumerate(cls_names):
        idx = [j for j in np.argsort(coefs[i])[::-1] if names[j].startswith("word__")][:20]
        rows += [{"class": cl, "term": names[j].replace("word__", ""), "weight": round(float(coefs[i][j]), 4)} for j in idx]
    pd.DataFrame(rows).to_csv(out / "top_terms_logreg.csv", index=False)

    best = max(cvscores, key=cvscores.get)  # chosen on CV only - never on the test set
    json.dump({"best_by_cv": best, "classes": list(classes), "cv_f1_macro": cvscores, "seed": SEED},
              open(mdir / "meta.json", "w"), indent=2)
    print("\n", metrics.round(3).drop(columns=["best_params"]).to_string(index=False))
    print(f"\nBest model by CV: {best}. Exports -> {out}")


if __name__ == "__main__":
    main()
