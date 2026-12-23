# Resume Matcher | NLP & Role Classification

[![Tests](https://github.com/HilSavaliya/resume-matcher/actions/workflows/tests.yml/badge.svg)](https://github.com/HilSavaliya/resume-matcher/actions/workflows/tests.yml)

Reads resume text and estimates scores for ten technical role labels. For a selected
role, it lists common terms missing from the input text. These are NLP model outputs,
not hiring recommendations, applicant suitability scores, or calibrated probabilities.

This AI-assisted learning project started from a job portal idea in a Design Engineering course. It focuses on evaluating role classification and identifying common skill keywords, rather than making hiring decisions.

**Verified end-to-end smoke test:** a self-contained generator creates 240 fictional records for a local training and matching demonstration. [Try the synthetic demo](examples/synthetic-demo.md). The historical real-corpus benchmark below was not independently rerun in that smoke test.

## Historical results

27,477 labelled resumes (after removing near-duplicates), 80/20 split, scored on the 5,496 held out.
Each resume can have several roles; 57% have more than one.

| | Micro F1 | Macro F1 | Right role ranked first |
|---|---|---|---|
| Job title appears anywhere in the resume | 0.775 | 0.815 | |
| TF-IDF + logistic regression per role | **0.886** | **0.868** | **97.2%** |
| Same model, every job title removed from the text | 0.818 | 0.790 | 90.9% |

Top-role accuracy measures whether the highest-scored label is among the dataset's recorded labels. It does not measure hiring suitability or real-world hiring accuracy.

The last row tests how much the model relies on job-title phrases. Resumes usually say their own title, so a model can
look smart by just reading it. With every title phrase removed ("python developer",
"systems administrator" and so on), it still puts the right role first 90.9% of the time, and its
micro F1 (0.818) is still above the keyword baseline, which gets to read the titles. Its macro F1 drops
below the baseline, so the smaller roles lean on titles more. Overall it's learning from the skills and
work described, not only the title.

## Experimental findings

- **The data had copies.** 1,558 resumes started with exactly the same 400 characters as another one.
  Left in, a copy can land in training and its twin in testing, which inflates the score. They're removed
  before the split.
- **Titles carry a lot of the signal.** Hiding them costs about 7 points of micro F1. Worth knowing
  before trusting any resume classifier that never ran this check.
- **The weakest roles overlap the most.** Systems Administrator (F1 0.812) and Project Manager (0.829)
  score lowest. A third of systems administrators are also labelled network administrators, and
  project managers show up alongside developers and admins alike.
- **The skill-gap list needed the title-blind model.** The normal model's strongest words for a role
  were mostly the title itself ("database administrator", "end developer"). The model trained without
  titles gives skills instead: for Database Administrator that's SQL, Oracle, SQL Server, backup,
  RMAN, tuning, recovery, replication.

## Try it

```bash
pip install -r requirements.txt
# data: unzip resumes_corpus.zip from github.com/florex/resume_corpus
python -m src.evaluate --data resumes_corpus     # about 3 minutes, prints the table above
python match.py private/my_resume.txt --target Java_Developer
python -m pip install pytest                     # optional test dependency
python -m pytest                                 # 5 tests
```

Example output for a short Python developer resume, checked against Java Developer:

```
How well this resume fits each role:
  Python Developer          99.7%
  Software Developer        97.3%
  ...
  Java Developer             0.8%

Strong signals for Java Developer that this resume doesn't mention:
  java, j2ee, spring, java j2ee, jsp, hibernate, eclipse, maven
```

## Verified synthetic smoke test

Want to exercise the CLI without downloading or using any real résumés? Follow the [self-contained synthetic demo](examples/synthetic-demo.md), which generates 240 fictional practice records across the ten supported roles and runs the existing training and matching commands.

In a local smoke test (scikit-learn 1.8.0), the matcher ranked the Python-focused fictional sample as Python Developer at 83.7% and returned Java-related missing terms including `spring`, `java`, and `hibernate`. These values are from an artificial training set built solely to test the program's path end to end. They are **not** a new benchmark or evidence of real hiring suitability.

## Limitations

- It matches words, not meaning. A resume that says PostgreSQL still gets "sql" in its gap list.
- Ten roles, all in IT, from US job-site resumes. It knows nothing about other fields, and Indian
  resumes may use different words for the same work.
- The skill-gap list shows what resumes for a role usually mention. It isn't advice to claim
  skills you don't have.
- The source corpus includes real people's resumes collected for research. The repository
  does not contain those records. Use the fictional demo unless you have the rights and a
  legitimate purpose to use real resume data. Keep personal inputs and generated artifacts
  in ignored local directories (`private/`, `models/`). Never publish model vocabularies or
  outputs containing identifying information, and load only trusted joblib models.

Data: Jiechieu & Tsopze, *Skills prediction based on multi-label resume classification using CNN
with model predictions explanation*, Neural Computing and Applications (2020),
corpus at [florex/resume_corpus](https://github.com/florex/resume_corpus).
