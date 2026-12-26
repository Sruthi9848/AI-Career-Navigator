import io
import os
import sys
from pathlib import Path

os.environ["RF_DISABLE_SBERT"] = "1"
os.environ["GROQ_API_KEY"] = "test"
os.environ["RF_DB"] = ":memory:"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from fake_llm import fake_chat
from recruitflow import db, interview, llm, loops, matching, resume

SAMPLES = Path(__file__).resolve().parents[1] / "sample_resumes"


@pytest.fixture(autouse=True)
def patch_llm(monkeypatch):
    monkeypatch.setattr(llm, "chat", fake_chat)


def test_loop_revises_then_accepts():
    final = loops.run_loop("jd", {"role": "ML Engineer"}, max_iter=3, pass_score=8)
    assert final["status"] == "accepted"
    assert final["round"] == 2
    assert [h["verdict"] for h in final["history"]] == ["reject", "accept"]
    assert "REVISED" in final["draft"]


def test_loop_stops_at_max_iter():
    final = loops.run_loop("jd", {"role": "x ALWAYS_REJECT"}, max_iter=2, pass_score=8,
                           draft="ALWAYS_REJECT draft")
    assert final["status"] == "max_rounds"
    assert final["round"] == 2


def test_human_feedback_starts_at_optimizer():
    nodes = [n for n, _, _ in loops.stream_loop("invite", {"candidate_name": "A"}, draft="Subject: hi\n\nbody",
                                                human_feedback="make it shorter")]
    assert nodes[0] == "optimize"
    final = loops.run_loop("invite", {"candidate_name": "A"}, draft="Subject: hi\n\nbody",
                           human_feedback="make it shorter")
    assert "human comments" in final["draft"]
    assert final["human_feedback"] == ""


def test_generator_first_when_no_draft():
    nodes = [n for n, _, _ in loops.stream_loop("reject", {"candidate_name": "A"})]
    assert nodes[0] == "generate"


def test_read_files_all_types(tmp_path):
    import docx
    import pymupdf

    d = docx.Document()
    d.add_paragraph("Jane Doe")
    d.add_paragraph("Skills: Python, AWS")
    b = io.BytesIO()
    d.save(b)
    assert "Jane Doe" in resume.read_file("a.docx", b.getvalue())

    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "John Smith knows PyTorch")
    assert "PyTorch" in resume.read_file("a.pdf", pdf.tobytes())

    assert "hello" in resume.read_file("a.txt", b"hello")


def test_vocab_and_aliases():
    skills = resume.skills_from_vocab("Used sklearn, K8s and Hugging Face; wrote C++ and a bit of GenAI. Also JS.")
    for s in ["scikit-learn", "kubernetes", "hugging face", "c++", "generative ai", "javascript"]:
        assert s in skills
    assert "r programming" not in skills


def test_profile_extraction_merges_vocab():
    text = (SAMPLES / "Ananya_Rao.txt").read_text()
    p = resume.extract_profile(text, "Ananya_Rao.txt")
    assert p["name"] == "Ananya Rao"
    assert {"python", "pytorch", "aws", "rag"} <= set(p["skills"])


def test_ranking_prefers_relevant_candidates():
    profiles = {}
    for f in sorted(SAMPLES.glob("*.txt")):
        p = resume.extract_profile(f.read_text(), f.name)
        profiles[p["name"]] = p
    reqs = matching.extract_requirements("JD text")
    jd = "Machine learning engineer: python pytorch nlp aws rag docker langchain"
    ranked = matching.rank(profiles, jd, reqs, {"req": 0.6, "sem": 0.3, "pref": 0.1})
    names = [r["name"] for r in ranked]
    assert names[0] in ("Ananya Rao", "Meera Iyer")
    assert names[-1] == "Karan Singh"
    top = ranked[0]
    assert top["evidence"] and all(isinstance(v, str) for v in top["evidence"].values())
    assert all(0 <= r["score"] <= 100 for r in ranked)
    # weights change the result
    only_sem = matching.rank(profiles, jd, reqs, {"req": 0, "sem": 1, "pref": 0})
    assert only_sem[0]["score"] != ranked[0]["score"]


def test_questions_selection_and_sheet():
    from recruitflow import report
    qs = interview.generate_questions({"skills": ["python"], "summary": ""}, "jd", ["aws"], 3)
    assert len(qs) == 3 and all(q["question"] and q["tests"] for q in qs)
    qs[1]["selected"] = False
    qs.append({"question": "Tell me about a hard bug.", "tests": "HR question", "difficulty": "custom", "selected": True})
    row = {"required_matched": [{"skill": "python", "via": "exact"}], "required_missing": ["aws"]}
    sheet = report.build_interview_sheet("Ana Rao", "ML Engineer", {"years_experience": 5, "education": "M.Tech"}, row, qs)
    assert "Interview sheet: Ana Rao" in sheet and "Skill gaps to probe:** aws" in sheet
    assert qs[1]["question"] not in sheet           # unselected question is left out
    assert "Tell me about a hard bug." in sheet     # HR's own question is in
    assert sheet.count("Score (1-5)") == 3


def test_db_log_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "t.db"))
    db.log("x", "y", {"a": 1})
    assert db.recent(1)[0][1] == "x"


def test_extract_json_variants():
    assert llm.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.extract_json('Sure! Here: {"a": [1,2]} done') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        llm.extract_json("no json")


def test_templates_render():
    from recruitflow import templates as tpl
    t = "Subject: Hi\n\nDear {{candidate_name}}, we liked your {{ strengths }}. [Candidate Name] {candidate_name}"
    out = tpl.render(t, {"candidate_name": "Ana", "strengths": "Python and SQL"})
    assert out.count("Ana") == 3 and "Python and SQL" in out and not tpl.leftovers(out)
    assert tpl.missing_placeholders("Dear x") == ["candidate_name"]
    assert tpl.strengths_text(["python", "sql", "aws", "d"]) == "Python, SQL and AWS"
    assert tpl.subject_of(t) == "Hi"


def test_mailer_helpers(monkeypatch):
    from recruitflow import mailer
    assert mailer.split_subject("Subject: Hi\n\nBody") == ("Hi", "Body")
    assert mailer.valid_address("a@b.co") and not mailer.valid_address("nope")
    monkeypatch.delenv("SMTP_USER", raising=False)
    assert not mailer.is_configured()


def test_template_repeat_and_names():
    from recruitflow import templates as tpl
    assert tpl.repeated("a {{strengths}} b {{strengths}}") == ["strengths"]
    assert tpl.repeated("a {{strengths}}") == []
    assert tpl.strengths_text(["python", "pytorch", "nlp"]) == "Python, PyTorch and NLP"
