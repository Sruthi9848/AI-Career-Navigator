"""Deterministic stand-in for Groq so the whole app can be tested offline."""
import json
import re


def _after(marker: str, text: str) -> str:
    return text.split(marker, 1)[1] if marker in text else ""


def fake_chat(messages, model=None, temperature=0.4, max_tokens=3000):
    system = messages[0]["content"]
    user = messages[-1]["content"]
    task = system.split("\n", 1)[0].replace("TASK=", "").strip()

    if task == "generate":
        if "job description" in user.lower()[:40]:
            return ("# Machine Learning Engineer\n## Role summary\nBuild LLM systems.\n## Required skills\n"
                    "- python\n- pytorch\n- nlp\n- aws\n- rag\n## Preferred skills\n- docker\n- langchain")
        if "rejection" in user.lower()[:40]:
            return "Subject: Your application\n\nDear {{candidate_name}},\n\nThank you for applying. We are not moving forward.\n\nHR Team"
        return "Subject: Interview invitation\n\nDear {{candidate_name}},\n\nWe loved your {{strengths}} work.\n\nHR Team"
    if task == "optimize":
        human = "Human reviewer comments" in user
        return re.sub(r"\s*\(REVISED.*$", "", user.split("Current draft:\n", 1)[1].split("\n\nEvaluator", 1)[0]
                      .split("\n\nHuman", 1)[0].split("\n\nReturn only", 1)[0], flags=re.S) + (
            " (REVISED with human comments)" if human else " (REVISED)")
    if task == "evaluate":
        draft = user.split("Draft:\n", 1)[1].split("\n\nReturn JSON", 1)[0]
        if "ALWAYS_REJECT" in draft:
            return json.dumps({"score": 3, "feedback": "- still weak"})
        ok = "REVISED" in draft
        return json.dumps({"score": 9 if ok else 5, "feedback": "" if ok else "- add detail\n- be concrete"})
    if task == "extract_profile":
        resume = _after("Resume:\n", user).strip()
        name = next((l.strip() for l in resume.splitlines() if l.strip()), "Unknown")
        return json.dumps({"name": name, "email": "x@example.com", "skills": [], "education": "B.Tech",
                           "years_experience": 3, "summary": f"{name} is an engineer."})
    if task == "extract_requirements":
        return json.dumps({"required": ["python", "pytorch", "nlp", "aws", "rag"],
                           "preferred": ["docker", "langchain"]})
    if task == "interview_questions":
        return json.dumps({"questions": [
            {"question": "Explain how you would build a RAG pipeline.", "tests": "rag", "difficulty": "medium"},
            {"question": "How do you deploy a PyTorch model on AWS?", "tests": "aws", "difficulty": "hard"},
            {"question": "How do you learn a new skill fast?", "tests": "learning", "difficulty": "easy"}]})
    if task == "evaluate_answer":
        weak = "dunno" in user.lower()
        return json.dumps({"score": 3 if weak else 8, "strengths": "clear" if not weak else "",
                           "gaps": "no detail" if weak else "", "follow_up": "Can you give an example?" if weak else ""})
    if task == "interview_summary":
        return "Strong on RAG, weaker on deployment. Probe AWS in the human interview."
    if task == "ask_why":
        return "Because the candidate matched most required skills, per the data."
    raise AssertionError(f"unexpected task {task}")
