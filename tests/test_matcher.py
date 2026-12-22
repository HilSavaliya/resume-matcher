from src.data import clean, load
from src.model import is_skill, make_model, missing_terms
from src.roles import hide_titles, keyword_roles


def test_clean_strips_html_and_spaces():
    assert clean("Python <span class='hl'>Developer</span>\n\n Django") == "Python Developer Django"


def test_load_skips_unlabelled_and_near_duplicates(tmp_path):
    body = "Systems administrator with VMware and Active Directory. " * 20
    for name, text, labels in [("a", body, "Systems_Administrator"),
                               ("b", body + " extra line", "Systems_Administrator"),  # same start
                               ("c", "Java developer, Spring, Hibernate. " * 20, "Java_Developer"),
                               ("d", "No label here. " * 20, "")]:
        (tmp_path / f"{name}.txt").write_text(text)
        (tmp_path / f"{name}.lab").write_text(labels)
    texts, labels = load(tmp_path)
    assert labels == [["Systems_Administrator"], ["Java_Developer"]]


def test_keyword_baseline_and_hiding_titles():
    cv = "Senior Python Developer and part-time web developer"
    assert keyword_roles(cv) == ["Python_Developer", "Web_Developer"]
    assert keyword_roles(hide_titles(cv)) == []


def test_skill_filter():
    assert is_skill("django") and is_skill("sql server")
    assert not is_skill("developer") and not is_skill("experience java") and not is_skill("java java")


def test_skill_gap_on_a_tiny_model():
    texts = ["python django flask rest api"] * 5 + ["java spring hibernate maven"] * 5
    Y = [[1, 0]] * 5 + [[0, 1]] * 5
    vec_min_df = make_model()
    vec_min_df.set_params(tfidfvectorizer__min_df=1)
    model = vec_min_df.fit(texts, Y)
    gaps = missing_terms(model, ["Python_Developer", "Java_Developer"], "Java_Developer", "python django")
    assert "spring" in gaps and "django" not in gaps
