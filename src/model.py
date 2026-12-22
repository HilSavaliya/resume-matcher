"""TF-IDF words and word pairs, one logistic regression per role."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline


def make_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=150_000,
                        sublinear_tf=True, stop_words="english"),
        OneVsRestClassifier(LogisticRegression(max_iter=1000, C=4.0), n_jobs=-1),
    )


def role_terms(model, roles, role, n=40):
    """Words and phrases that push a resume towards one role, strongest first."""
    vec, ovr = model.steps[0][1], model.steps[1][1]
    coef = ovr.estimators_[list(roles).index(role)].coef_.ravel()
    vocab = np.array(vec.get_feature_names_out())
    return list(vocab[np.argsort(-coef)[:n]])


# Words that score high but aren't skills: titles, filler and resume boilerplate.
GENERIC = {"developer", "developers", "engineer", "experience", "years", "year", "skills", "end",
           "manager", "analyst", "admin", "administrator", "administration", "specialist", "intern",
           "entry", "development", "code", "application", "applications", "software", "systems",
           "education", "environment", "using", "used", "programmer", "project", "projects",
           "management", "managed", "director", "coordinator", "pm", "web", "website", "websites",
           "data", "customer", "service", "support", "technical", "access", "network", "networks",
           "security", "database", "databases"}


def is_skill(term: str) -> bool:
    words = term.split()
    return not any(w in GENERIC for w in words) and not (len(words) == 2 and words[0] == words[1])


def missing_terms(model, roles, role, resume_text, n=8):
    """Strong skill terms for the target role that this resume never mentions: a rough skill-gap list."""
    have = set(model.steps[0][1].build_analyzer()(resume_text))
    return [t for t in role_terms(model, roles, role, n=300) if is_skill(t) and t not in have][:n]
