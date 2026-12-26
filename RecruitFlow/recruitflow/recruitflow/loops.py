r"""Generator -> Evaluator -> Optimizer loop, built with LangGraph.

    START -> generate -> evaluate --accepted--------------> END
                            |  \--max rounds reached------> END
                            \--rejected--> optimize --> evaluate (again)

If a draft already exists (for example after a human rejected it) the graph starts at
`optimize` (when human comments are given) or `evaluate`.
"""
from __future__ import annotations

from typing import Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from . import llm


class LoopState(TypedDict, total=False):
    kind: str            # "jd" | "invite" | "reject"
    inputs: dict
    draft: str
    score: float
    verdict: str         # "accept" | "reject"
    feedback: str
    human_feedback: str
    round: int
    max_iter: int
    pass_score: float
    status: str          # "revising" | "accepted" | "max_rounds"
    history: list


def _inputs_text(inputs: dict) -> str:
    lines = []
    for k, v in inputs.items():
        if v in (None, "", [], {}):
            continue
        if isinstance(v, (list, tuple)):
            v = ", ".join(map(str, v))
        lines.append(f"- {k.replace('_', ' ')}: {v}")
    return "\n".join(lines)


SPECS = {
    "jd": {
        "label": "Job description",
        "gen_system": "You are an expert technical recruiter who writes clear, inclusive job descriptions.",
        "gen_user": lambda i: (
            "Write a job description from these inputs:\n"
            f"{_inputs_text(i)}\n\n"
            "Use markdown with these sections: Role summary, Responsibilities, Required skills, "
            "Preferred skills, Qualifications, What we offer. List each required and preferred skill "
            "as a short bullet naming one concrete skill or tool. Use inclusive language: no age, "
            "gender or other biased wording. Output only the job description."
        ),
        "criteria": (
            "1. Clear structure with all sections. 2. Required skills are concrete and testable, not vague. "
            "3. Requirements are realistic for the seniority. 4. Inclusive, bias-free language. "
            "5. Matches the inputs and context given."
        ),
    },
    "invite": {
        "label": "Interview invitation email",
        "gen_system": "You are an HR coordinator writing warm, professional candidate emails.",
        "gen_user": lambda i: (
            "Write a short interview-invitation email.\n"
            f"{_inputs_text(i)}\n\n"
            "Format: first line 'Subject: ...', blank line, then the body, signed by the sender. "
            "Maximum 170 words. Mention two specific strengths taken from the candidate strengths. "
            "Do not promise a job. Do not mention scores or other candidates." 
            "If a value is written like {{this}}, it is a placeholder: keep it exactly as written and never replace it with a real name or value. Use {{strengths}} exactly once, in one sentence. Output only the email."
        ),
        "criteria": (
            "1. Has a subject line and a signature. 2. Under 170 words. 3. Uses the candidate strengths (or keeps the {{strengths}} placeholder "
            "exactly as written). 4. Professional and warm tone. 5. No promise of employment, no scores, no mention of "
            "other candidates."
        ),
    },
    "reject": {
        "label": "Rejection email",
        "gen_system": "You are an HR coordinator writing respectful, honest candidate emails.",
        "gen_user": lambda i: (
            "Write a short, respectful rejection email.\n"
            f"{_inputs_text(i)}\n\n"
            "Format: first line 'Subject: ...', blank line, then the body, signed by the sender. "
            "Maximum 110 words. Thank the candidate, say we are not moving forward for this role, "
            "welcome future applications. Do not give false hope. Do not mention scores, other candidates, "
            "or personal traits." 
            "If a value is written like {{this}}, it is a placeholder: keep it exactly as written and never replace it with a real name or value. Output only the email."
        ),
        "criteria": (
            "1. Has a subject line and a signature. 2. Under 110 words. 3. Respectful, kind and clear. "
            "4. No false hope, no scores, no comparison with others, nothing about personal traits."
        ),
    },
}


def _generate(s: LoopState) -> dict:
    spec = SPECS[s["kind"]]
    draft = llm.chat(
        [
            {"role": "system", "content": "TASK=generate\n" + spec["gen_system"]},
            {"role": "user", "content": spec["gen_user"](s["inputs"])},
        ],
        model=llm.BIG_MODEL,
        temperature=0.6,
    )
    return {"draft": draft}


def _evaluate(s: LoopState) -> dict:
    spec = SPECS[s["kind"]]
    data = llm.chat_json(
        [
            {"role": "system", "content": "TASK=evaluate\nYou are a strict reviewer. Score drafts honestly."},
            {
                "role": "user",
                "content": (
                    f"Review this {spec['label'].lower()}.\n\nInputs it was written from:\n"
                    f"{_inputs_text(s['inputs'])}\n\nCriteria:\n{spec['criteria']}\n\nDraft:\n{s['draft']}\n\n"
                    'Return JSON only: {"score": <integer 1-10>, "feedback": "<at most 3 short, specific fixes>"}'
                ),
            },
        ],
        model=llm.SMALL_MODEL,
        temperature=0.1,
        max_tokens=1500,
    )
    try:
        score = float(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    feedback = data.get("feedback", "")
    if isinstance(feedback, list):
        feedback = "\n".join(f"- {x}" for x in feedback)
    accept = score >= s.get("pass_score", 8)
    rnd = s.get("round", 0) + 1
    status = "accepted" if accept else ("max_rounds" if rnd >= s.get("max_iter", 3) else "revising")
    history = list(s.get("history", []))
    history.append(
        {"n": len(history) + 1, "score": score, "verdict": "accept" if accept else "reject",
         "feedback": str(feedback), "draft": s["draft"]}
    )
    return {
        "score": score,
        "verdict": "accept" if accept else "reject",
        "feedback": str(feedback),
        "round": rnd,
        "status": status,
        "history": history,
    }


def _optimize(s: LoopState) -> dict:
    spec = SPECS[s["kind"]]
    human = (s.get("human_feedback") or "").strip()
    parts = [
        f"Revise this {spec['label'].lower()}.",
        f"Inputs:\n{_inputs_text(s['inputs'])}",
        f"Current draft:\n{s['draft']}",
    ]
    if s.get("feedback"):
        parts.append(f"Evaluator feedback:\n{s['feedback']}")
    if human:
        parts.append(f"Human reviewer comments (highest priority):\n{human}")
    parts.append("Return only the full revised text, keeping the same format. Keep any {{placeholders}} exactly as written.")
    draft = llm.chat(
        [
            {"role": "system", "content": "TASK=optimize\n" + spec["gen_system"]},
            {"role": "user", "content": "\n\n".join(parts)},
        ],
        model=llm.BIG_MODEL,
        temperature=0.5,
    )
    return {"draft": draft, "human_feedback": ""}


def _route_start(s: LoopState) -> str:
    if s.get("draft"):
        return "optimize" if (s.get("human_feedback") or "").strip() else "evaluate"
    return "generate"


def _after_evaluate(s: LoopState) -> str:
    if s["verdict"] == "accept" or s["round"] >= s["max_iter"]:
        return END
    return "optimize"


def build_graph():
    g = StateGraph(LoopState)
    g.add_node("generate", _generate)
    g.add_node("evaluate", _evaluate)
    g.add_node("optimize", _optimize)
    g.add_conditional_edges(START, _route_start, ["generate", "optimize", "evaluate"])
    g.add_edge("generate", "evaluate")
    g.add_edge("optimize", "evaluate")
    g.add_conditional_edges("evaluate", _after_evaluate, ["optimize", END])
    return g.compile()


GRAPH = build_graph()


def stream_loop(kind: str, inputs: dict, max_iter: int = 3, pass_score: float = 8,
                draft: str | None = None, human_feedback: str = "",
                history: list | None = None) -> Iterator[tuple[str, dict, dict]]:
    """Run the loop and yield (node, update, merged_state) after each step."""
    state: LoopState = {
        "kind": kind,
        "inputs": inputs,
        "max_iter": int(max_iter),
        "pass_score": float(pass_score),
        "round": 0,
        "history": list(history or []),
        "human_feedback": human_feedback or "",
        "status": "revising",
    }
    if draft:
        state["draft"] = draft
    for chunk in GRAPH.stream(state, stream_mode="updates"):
        for node, upd in chunk.items():
            state.update(upd)
            yield node, upd, dict(state)


def run_loop(*args, **kwargs) -> dict:
    final: dict = {}
    for _, _, final in stream_loop(*args, **kwargs):
        pass
    return final
