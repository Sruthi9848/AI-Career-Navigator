"""Click through the whole Streamlit app with a fake LLM (no network, no API key)."""
import os
import sys
from pathlib import Path

os.environ["RF_DISABLE_SBERT"] = "1"
os.environ["GROQ_API_KEY"] = "test"
os.environ["RF_DB"] = str(Path(__file__).resolve().parent / "app_test.db")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from streamlit.testing.v1 import AppTest

from fake_llm import fake_chat
from recruitflow import llm


def btn(at, label):
    found = [b for b in at.button if b.label == label]
    assert found, f"button {label!r} not found; have {[b.label for b in at.button]}"
    return found[0]


def test_full_flow(monkeypatch):
    monkeypatch.setattr(llm, "chat", fake_chat)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception

    # 1. JD loop
    btn(at, "Generate with the loop").click().run()
    assert not at.exception, at.exception
    assert at.session_state["jd_state"]["status"] == "accepted"
    assert at.session_state["jd_state"]["round"] == 2

    # human rejects with comments -> optimizer -> evaluator again
    at.text_area(key="jd_comment").set_value("Add on-call details").run()
    btn(at, "Reject and revise").click().run()
    assert not at.exception, at.exception
    assert "human comments" in at.session_state["jd_state"]["draft"]
    assert not at.session_state["jd_approved"]

    btn(at, "Approve JD").click().run()
    assert at.session_state["jd_approved"]

    # 2. candidates
    btn(at, "Load sample resumes").click().run()
    assert len(at.session_state["resumes"]) == 6
    btn(at, "Analyse candidates").click().run()
    assert not at.exception, at.exception
    scores = at.session_state["scores"]
    assert len(scores) == 6 and scores[0]["score"] >= scores[-1]["score"]
    btn(at, "Confirm shortlist").click().run()
    assert at.session_state["shortlist_confirmed"] and len(at.session_state["shortlist"]) >= 1
    shortlist = at.session_state["shortlist"]

    # 3. emails
    btn(at, "Generate both templates").click().run()
    assert not at.exception, at.exception
    assert set(at.session_state["templates"]) == {"invite", "reject"}
    for kind in ("invite", "reject"):
        [b for b in at.button if b.key == f"tpl_ok_{kind}"][0].click().run()
        assert not at.exception, at.exception
    btn(at, "Prepare all 6 emails").click().run()
    assert not at.exception, at.exception
    emails = at.session_state["emails"]
    assert len(emails) == 6
    for n, e in emails.items():
        assert (e["kind"] == "invite") == (n in shortlist)
        assert "{{" not in e["draft"] and n.split()[0] in e["draft"]
    assert all(e["status"] == "approved" for e in emails.values())

    # 4. interview questions (human interviewer picks the questions)
    btn(at, "Generate for all shortlisted").click().run()
    assert not at.exception, at.exception
    name = [x for x in at.selectbox if x.label == "Candidate"][0].value
    qs = at.session_state["questions"][name]
    assert len(qs) == 3 and all(q.get("selected", True) for q in qs)
    at.checkbox(key=f"selq_{name}_0_3").uncheck().run()
    assert not at.exception, at.exception
    assert at.session_state["questions"][name][0]["selected"] is False
    assert set(at.session_state["questions"]) == set(shortlist)

    # 5. ask why + report
    at.chat_input(key="ask_input").set_value("Why was the top candidate shortlisted?").run()
    assert not at.exception, at.exception
    assert at.session_state["ask_history"][-1]["role"] == "assistant"

    # changing the JD clears the old chat and everything built on it
    btn(at, "Generate with the loop").click().run()
    assert not at.exception, at.exception
    assert at.session_state["ask_history"] == []
    assert at.session_state["emails"] == {} and at.session_state["scores"] == []
