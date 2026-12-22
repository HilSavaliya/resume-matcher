"""Score a resume against the ten roles and list skills it's missing for one of them.

Run:  python match.py my_resume.txt
      python match.py my_resume.txt --target Java_Developer
"""
import argparse
from pathlib import Path

import joblib

from src.data import clean
from src.evaluate import MODEL
from src.model import missing_terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("resume", type=Path)
    ap.add_argument("--target", help="role to check the skill gap for, e.g. Java_Developer")
    args = ap.parse_args()

    if not MODEL.exists():
        raise SystemExit("No trained model yet. Run: python -m src.evaluate --data <corpus folder>")
    saved = joblib.load(MODEL)
    text = clean(args.resume.read_text(encoding="utf-8", errors="replace"))

    fit = saved["model"].predict_proba([text])[0]
    print("How well this resume fits each role:")
    for role, p in sorted(zip(saved["roles"], fit), key=lambda x: -x[1]):
        print(f"  {role.replace('_', ' '):24s} {p * 100:5.1f}%")

    if args.target:
        gaps = missing_terms(saved["skills_model"], saved["roles"], args.target, text)
        print(f"\nStrong signals for {args.target.replace('_', ' ')} that this resume doesn't mention:")
        print("  " + ", ".join(gaps))


if __name__ == "__main__":
    main()
