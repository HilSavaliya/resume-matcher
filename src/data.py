"""Load the resume corpus: one text file and one label file per resume.

Corpus: Jiechieu & Tsopze (2020), github.com/florex/resume_corpus. Unzip resumes_corpus.zip
and point --data at the folder of .txt/.lab files.
"""
import hashlib
import re
from pathlib import Path

TAG = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    return SPACE.sub(" ", TAG.sub(" ", text)).strip()


def load(folder: Path):
    """Return (texts, label lists). Resumes with no label are skipped, and near-duplicates
    (same first 400 characters) are kept once, so a copy can't sit in both train and test."""
    texts, labels, seen = [], [], set()
    for lab in sorted(Path(folder).glob("*.lab")):
        roles = [r.strip() for r in lab.read_text(encoding="utf-8", errors="replace").splitlines() if r.strip()]
        if not roles:
            continue
        text = clean(lab.with_suffix(".txt").read_text(encoding="utf-8", errors="replace"))
        key = hashlib.md5(text[:400].lower().encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        texts.append(text)
        labels.append(sorted(set(roles)))
    return texts, labels
