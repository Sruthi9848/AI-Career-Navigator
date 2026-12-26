"""Reusable email templates: approve one sample, fill in every candidate."""
from __future__ import annotations

import re

PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_]+)\s*\}\}")
REQUIRED = ["candidate_name"]


def render(template: str, values: dict) -> str:
    """Replace {{field}} with values. Also fixes {field} and [Candidate Name] if the model used them."""
    def sub(m: re.Match) -> str:
        return str(values.get(m.group(1).lower(), m.group(0)))

    text = PLACEHOLDER_RE.sub(sub, template)
    for key, val in values.items():
        text = re.sub(r"(?<!\{)\{" + re.escape(key) + r"\}(?!\})", str(val), text)
        text = re.sub(r"\[\s*" + re.escape(key).replace("_", "[ _]") + r"\s*\]", str(val), text, flags=re.I)
    return text


def missing_placeholders(template: str) -> list[str]:
    found = {m.lower() for m in PLACEHOLDER_RE.findall(template)}
    return [f for f in REQUIRED if f not in found]


def leftovers(text: str) -> list[str]:
    return sorted(set(PLACEHOLDER_RE.findall(text)))


NICE = {"pytorch": "PyTorch", "tensorflow": "TensorFlow", "scikit-learn": "scikit-learn", "langchain": "LangChain",
        "langgraph": "LangGraph", "mlops": "MLOps", "javascript": "JavaScript", "postgresql": "PostgreSQL",
        "mysql": "MySQL", "mongodb": "MongoDB", "github": "GitHub", "numpy": "NumPy", "fastapi": "FastAPI",
        "huggingface": "Hugging Face", "opencv": "OpenCV", "power bi": "Power BI", "python": "Python",
        "java": "Java", "docker": "Docker", "kubernetes": "Kubernetes", "spark": "Spark", "pandas": "pandas"}


def nice_skill(skill: str) -> str:
    k = skill.strip().lower()
    if k in NICE:
        return NICE[k]
    return k.upper() if len(k) <= 4 else k.capitalize()


def repeated(template: str) -> list[str]:
    """Placeholders that appear more than once (strengths must appear once)."""
    found = [m.lower() for m in PLACEHOLDER_RE.findall(template)]
    return sorted({f for f in found if f == "strengths" and found.count(f) > 1})


def strengths_text(skills: list[str], k: int = 3) -> str:
    skills = [nice_skill(s) for s in skills if s][:k]
    if not skills:
        return "your background"
    if len(skills) == 1:
        return skills[0]
    return ", ".join(skills[:-1]) + " and " + skills[-1]


def subject_of(text: str) -> str:
    for line in text.splitlines():
        if line.lower().startswith("subject:"):
            return line.split(":", 1)[1].strip()
    return ""
