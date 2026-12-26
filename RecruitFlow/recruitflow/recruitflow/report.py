"""Markdown assessment report for HR."""
from __future__ import annotations

import time



def build_report(state: dict) -> str:
    out = [f"# RecruitFlow AI assessment report", f"_Generated {time.strftime('%Y-%m-%d %H:%M')}_", ""]
    out += ["## Approved job description", "", state.get("jd", "_not approved yet_"), ""]
    if state.get("reqs"):
        out += [f"**Required skills:** {', '.join(state['reqs']['required'])}",
                f"**Preferred skills:** {', '.join(state['reqs']['preferred'])}", ""]

    out += ["## Candidate ranking", "", "| Rank | Candidate | Score | Required skills matched | Decision |",
            "| --- | --- | --- | --- | --- |"]
    for i, r in enumerate(state.get("scores", []), 1):
        total = len(r["required_matched"]) + len(r["required_missing"])
        dec = "Shortlisted" if r["name"] in state.get("shortlist", []) else "Not shortlisted"
        out.append(f"| {i} | {r['name']} | {r['score']} | {len(r['required_matched'])}/{total} | {dec} |")
    out.append("")

    for r in state.get("scores", []):
        out += [f"### {r['name']}", "",
                f"- Matched required: {', '.join(m['skill'] for m in r['required_matched']) or 'none'}",
                f"- Missing required (skill gaps): {', '.join(r['required_missing']) or 'none'}",
                f"- Semantic similarity to JD: {r['semantic']:.2f}"]
        for skill, ev in r["evidence"].items():
            if ev:
                out.append(f"  - evidence for {skill}: \"{ev}\"")
        chosen = [q for q in state.get("questions", {}).get(r["name"], []) if q.get("selected", True)]
        if chosen:
            out.append("- Interview questions selected by HR:")
            out += [f"  {i}. {q['question']} ({q['tests']})" for i, q in enumerate(chosen, 1)]
        out.append("")

    emails = state.get("emails", {})
    if emails:
        out += ["## Emails", ""]
        for name, e in emails.items():
            out += [f"### {name} ({e['kind']}, {e['status']})", "", "```", e["draft"], "```", ""]

    out += ["---", "This report assists human recruiters. Final hiring and rejection decisions are made by people."]
    return "\n".join(out)


def build_interview_sheet(name: str, role: str, profile: dict, score_row: dict, questions: list[dict]) -> str:
    """A printable sheet for the human interviewer: selected questions with score and notes lines."""
    chosen = [q for q in questions if q.get("selected", True)]
    out = [f"# Interview sheet: {name}", f"**Role:** {role}", "",
           f"**Experience:** {profile.get('years_experience', '?')} years | **Education:** {profile.get('education', '')}",
           f"**Matched skills:** {', '.join(m['skill'] for m in score_row['required_matched']) or 'none'}",
           f"**Skill gaps to probe:** {', '.join(score_row['required_missing']) or 'none'}", "",
           "Score each answer 1 to 5 on technical content only. Notes help the decision; a human decides.", ""]
    for i, q in enumerate(chosen, 1):
        out += [f"## Q{i}. {q['question']}", f"_Tests: {q['tests']} | Difficulty: {q['difficulty']}_", "",
                "Score (1-5): ____", "Notes: ______________________________", ""]
    out += ["---", "Overall impression: ______________________   Recommend next round: Yes / No / Unsure"]
    return "\n".join(out)
