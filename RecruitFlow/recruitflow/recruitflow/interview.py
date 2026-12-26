"""Interview question suggestions (a human runs the interview) and the ask-why assistant."""
from __future__ import annotations

from . import llm


def generate_questions(profile: dict, jd_text: str, missing: list[str], n: int = 6) -> list[dict]:
    data = llm.chat_json(
        [
            {"role": "system", "content": "TASK=interview_questions\nYou are a senior technical interviewer."},
            {
                "role": "user",
                "content": (
                    f"Create {n} interview questions for this candidate and role.\n\n"
                    f"Job description:\n{jd_text[:3500]}\n\n"
                    f"Candidate skills: {', '.join(profile.get('skills', [])[:30])}\n"
                    f"Candidate summary: {profile.get('summary', '')}\n"
                    f"Skills the role needs that the candidate lacks: {', '.join(missing) or 'none'}\n\n"
                    "Mix: about 3 on the candidate's strongest relevant skills, 2 on the gaps (to see how they "
                    "learn), 1 problem-solving scenario. Return JSON only: "
                    '{"questions": [{"question": "...", "tests": "skill or trait", '
                    '"difficulty": "easy|medium|hard"}]}'
                ),
            },
        ],
        model=llm.BIG_MODEL,
        temperature=0.6,
    )
    items = data.get("questions", []) if isinstance(data, dict) else data
    out = []
    for q in items:
        if isinstance(q, dict) and q.get("question"):
            out.append({
                "question": str(q["question"]).strip(),
                "tests": str(q.get("tests", "")).strip(),
                "difficulty": str(q.get("difficulty", "medium")).lower(),
            })
    if not out:
        raise llm.LLMError("The model returned no usable questions. Try again.")
    return out[:n]


# ---------------------------------------------------------------- ask-why assistant
def build_context(state: dict) -> str:
    lines = []
    if state.get("jd"):
        lines.append("APPROVED JOB DESCRIPTION:\n" + state["jd"][:3000])
    if state.get("reqs"):
        lines.append(f"Required skills: {', '.join(state['reqs']['required'])}")
        lines.append(f"Preferred skills: {', '.join(state['reqs']['preferred'])}")
    for r in state.get("scores", []):
        tag = "SHORTLISTED" if r["name"] in state.get("shortlist", []) else "not shortlisted"
        prof = state.get("profiles", {}).get(r["name"], {})
        lines.append(
            f"CANDIDATE {r['name']} ({tag}): score {r['score']}/100; semantic match {r['semantic']:.2f}; "
            f"matched required: {', '.join(m['skill'] for m in r['required_matched']) or 'none'}; "
            f"missing required: {', '.join(r['required_missing']) or 'none'}; "
            f"matched preferred: {', '.join(m['skill'] for m in r['preferred_matched']) or 'none'}; "
            f"experience: {prof.get('years_experience', '?')} years; education: {prof.get('education', '?')}; "
            f"evidence: {'; '.join(f'{k}: {v}' for k, v in r['evidence'].items() if v)[:600]}"
        )
    for name, qs in state.get("questions", {}).items():
        chosen = [q["question"] for q in qs if q.get("selected", True)]
        if chosen:
            lines.append(f"INTERVIEW QUESTIONS for {name}: " + " | ".join(c[:90] for c in chosen))
    return "\n".join(lines)


def ask_why(question: str, context: str, history: list[dict]) -> str:
    system = (
        "TASK=ask_why\nYou are an explainable-AI assistant for HR. Answer ONLY from the data below. "
        "If the data does not say, answer that it is not in the data. Cite scores and skills. Never infer or "
        "mention protected traits (gender, age, ethnicity, religion, disability). You assist; humans decide hiring. "
        "Keep answers under 150 words.\n\nDATA:\n" + context
    )
    msgs = [{"role": "system", "content": system}] + history[-6:] + [{"role": "user", "content": question}]
    return llm.chat(msgs, model=llm.BIG_MODEL, temperature=0.2, max_tokens=1500)
