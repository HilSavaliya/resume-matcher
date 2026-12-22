"""The ten roles in the corpus, the job-title phrases that name them, and a keyword baseline."""
import re

TITLES = {
    "Database_Administrator": ["database administrator", "dba"],
    "Front_End_Developer": ["front end developer", "front-end developer", "frontend developer", "ui developer"],
    "Java_Developer": ["java developer"],
    "Network_Administrator": ["network administrator", "network engineer"],
    "Project_manager": ["project manager"],
    "Python_Developer": ["python developer"],
    "Security_Analyst": ["security analyst"],
    "Software_Developer": ["software developer", "software engineer"],
    "Systems_Administrator": ["systems administrator", "system administrator"],
    "Web_Developer": ["web developer"],
}

PATTERNS = {role: re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.I)
            for role, words in TITLES.items()}
ANY_TITLE = re.compile(r"\b(" + "|".join(re.escape(w) for ws in TITLES.values() for w in ws) + r")\b", re.I)


def keyword_roles(text: str) -> list[str]:
    """Baseline: a resume gets every role whose job title appears anywhere in it."""
    return [role for role, rx in PATTERNS.items() if rx.search(text)]


def hide_titles(text: str) -> str:
    """Remove every job-title phrase, to test whether a model only reads titles."""
    return ANY_TITLE.sub(" ", text)
