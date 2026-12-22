"""Score the keyword baseline and the model on held-out resumes.

Run:  python -m src.evaluate --data path/to/resumes_corpus
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from src.data import load
from src.model import is_skill, make_model, role_terms
from src.roles import TITLES, hide_titles, keyword_roles

MODEL = Path(__file__).resolve().parent.parent / "models" / "resume_model.joblib"


def scores(Y_true, Y_pred, P=None):
    out = {"micro_f1": round(f1_score(Y_true, Y_pred, average="micro"), 3),
           "macro_f1": round(f1_score(Y_true, Y_pred, average="macro"), 3)}
    if P is not None:
        top = P.argmax(1)
        out["top_role_correct_pct"] = round(float(Y_true[np.arange(len(top)), top].mean() * 100), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()

    texts, labels = load(args.data)
    mlb = MultiLabelBinarizer(classes=sorted(TITLES))
    Y = mlb.fit_transform(labels)
    tr, te = train_test_split(np.arange(len(texts)), test_size=0.2, random_state=0)
    X_tr, X_te = [texts[i] for i in tr], [texts[i] for i in te]

    base = mlb.transform([keyword_roles(t) for t in X_te])
    model = make_model().fit(X_tr, Y[tr])
    P = model.predict_proba(X_te)

    # Is the model just reading job titles? Remove every title phrase and train again.
    blind = make_model().fit([hide_titles(t) for t in X_tr], Y[tr])
    P_blind = blind.predict_proba([hide_titles(t) for t in X_te])

    report = {
        "resumes": len(texts),
        "test_resumes": len(te),
        "keyword_baseline": scores(Y[te], base),
        "model": scores(Y[te], (P >= 0.5).astype(int), P),
        "model_with_titles_removed": scores(Y[te], (P_blind >= 0.5).astype(int), P_blind),
        "f1_per_role": dict(zip(mlb.classes_, np.round(f1_score(Y[te], (P >= 0.5).astype(int), average=None), 3).tolist())),
        "top_skill_terms": {r: [t for t in role_terms(blind, mlb.classes_, r, 120) if is_skill(t)][:8]
                            for r in mlb.classes_},
    }

    MODEL.parent.mkdir(exist_ok=True)
    # The title-blind model's strongest words are skills rather than titles,
    # so match.py uses it for the skill-gap list.
    joblib.dump({"model": model, "skills_model": blind, "roles": list(mlb.classes_)}, MODEL)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
