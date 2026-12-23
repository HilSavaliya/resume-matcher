# Synthetic smoke test

This is a reproducible, fictional example for exercising the command-line pipeline without any real résumé corpus. The generated records contain made-up technical skill phrases only, not names, contact details or actual applicant data.

**Use a fresh clone or disposable copy of the repository.** The evaluation command writes the trained model to `models/resume_model.joblib`; it would overwrite an existing trained model.

Run the following from the repository root on a POSIX-compatible shell:

```bash
pip install -r requirements.txt

python - <<'PY'
from pathlib import Path

roles = {
    "Database_Administrator": ("database administrator", "sql oracle backup replication tuning postgres mysql recovery"),
    "Front_End_Developer": ("front end developer", "react javascript typescript css html accessibility responsive vite"),
    "Java_Developer": ("java developer", "java spring hibernate maven j2ee servlets jvm junit"),
    "Network_Administrator": ("network administrator", "cisco routing switching firewall vlan tcp ipv4 vpn"),
    "Project_manager": ("project manager", "scrum agile sprint schedule budget jira stakeholder gantt"),
    "Python_Developer": ("python developer", "python django flask pandas numpy pytest pip asyncio"),
    "Security_Analyst": ("security analyst", "siem splunk incident investigation threat detection malware audit"),
    "Software_Developer": ("software developer", "git testing programming algorithm design patterns architecture api"),
    "Systems_Administrator": ("systems administrator", "vmware active directory windows linux systemd bash virtualization"),
    "Web_Developer": ("web developer", "php wordpress html css javascript apache mysql browser"),
}
root = Path("demo_synthetic_corpus")
root.mkdir(exist_ok=True)
for i, (role, (title, words)) in enumerate(roles.items()):
    for trial in range(24):
        p = root / f"{i:02d}-{trial:02d}"
        suffix = ["reviewed test cases", "maintained documentation",
                  "tested sample modules", "created mock examples"][trial % 4]
        text = (f"Fictitious practice record {i}-{trial}. {title}. "
                f"Familiarity with {words}. {suffix}. Exercises in {words}.")
        p.with_suffix(".txt").write_text(text)
        p.with_suffix(".lab").write_text(role)
Path("demo_resume.txt").write_text(
    "Fictitious practice profile. Python Flask Django pandas NumPy pytest pip asyncio. "
    "Built and tested a mock data processing tool."
)
PY

python -m src.evaluate --data demo_synthetic_corpus
python match.py demo_resume.txt --target Java_Developer
```

Actual matcher output from the local run with scikit-learn 1.8.0, NumPy 2.3.5 and joblib 1.5.3:

```text
How well this resume fits each role:
  Python Developer          83.7%
  Network Administrator      1.1%
  Systems Administrator      1.1%
  Security Analyst           1.1%
  Project manager            1.1%
  Java Developer             1.1%
  Software Developer         1.1%
  Front End Developer        1.1%
  Database Administrator     1.1%
  Web Developer              1.0%

Strong signals for Java Developer that this resume doesn't mention:
  servlets, servlets jvm, spring, spring hibernate, junit, java spring, java, hibernate
```

The generated vocabulary is deliberately easy to separate. This exercise confirms training and inference executed with fictitious data; it is not a valid estimate of accuracy for real résumés and does not reproduce the independent corpus benchmark described in the main README. Exact scores and tied rankings may vary by dependency version.
