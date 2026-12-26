"""Resume reading (PDF, DOCX, TXT) and profile extraction."""
from __future__ import annotations

import io
import re
from pathlib import Path

from . import llm

SKILL_VOCAB = [
    # languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "scala", "kotlin", "swift",
    "sql", "bash", "r programming", "matlab",
    # ml / ai
    "machine learning", "deep learning", "nlp", "natural language processing", "computer vision",
    "reinforcement learning", "generative ai", "llm", "rag", "langchain", "langgraph", "transformers",
    "bert", "sentence-bert", "fine-tuning", "lora", "prompt engineering", "mlops", "recommendation systems",
    "time series", "feature engineering", "model evaluation", "a/b testing", "statistics",
    # libs
    "pytorch", "tensorflow", "keras", "scikit-learn", "xgboost", "lightgbm", "pandas", "numpy", "scipy",
    "spacy", "nltk", "hugging face", "opencv", "streamlit", "fastapi", "flask", "django", "react", "node.js",
    # data
    "data analysis", "data visualization", "power bi", "tableau", "excel", "spark", "pyspark", "hadoop",
    "airflow", "dbt", "kafka", "etl", "data engineering", "data modeling", "snowflake", "bigquery",
    # infra
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd", "git", "linux", "microservices",
    "rest api", "graphql", "sagemaker", "databricks",
    # db
    "postgresql", "mysql", "mongodb", "redis", "sqlite", "elasticsearch", "vector databases", "faiss",
    "pinecone", "chromadb",
    # soft / process
    "agile", "scrum", "communication", "leadership", "mentoring", "problem solving",
]

ALIASES = {
    "sklearn": "scikit-learn", "scikit learn": "scikit-learn", "js": "javascript", "ts": "typescript",
    "golang": "go", "postgres": "postgresql", "k8s": "kubernetes", "huggingface": "hugging face",
    "gen ai": "generative ai", "genai": "generative ai", "large language models": "llm",
    "large language model": "llm", "llms": "llm", "ml": "machine learning", "dl": "deep learning",
    "retrieval augmented generation": "rag", "retrieval-augmented generation": "rag",
    "py torch": "pytorch", "tf": "tensorflow", "power-bi": "power bi", "nodejs": "node.js",
    "sentence bert": "sentence-bert", "sbert": "sentence-bert", "amazon web services": "aws",
    "google cloud": "gcp", "recommender systems": "recommendation systems",
    "recommendation engines": "recommendation systems", "cicd": "ci/cd",
}


def normalize_skill(s: str) -> str:
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    return ALIASES.get(s, s)


def _pattern(term: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(term) + r"(?![A-Za-z0-9+#])", re.IGNORECASE)


_VOCAB_PATTERNS = [(s, _pattern(s)) for s in SKILL_VOCAB] + [
    (canon, _pattern(alias)) for alias, canon in ALIASES.items()
]


def skills_from_vocab(text: str) -> list[str]:
    found = {canon for canon, pat in _VOCAB_PATTERNS if pat.search(text)}
    return sorted(found)


def read_file(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        import pymupdf  # noqa: PLC0415

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc).strip()
    if ext == ".docx":
        import docx  # noqa: PLC0415

        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts).strip()
    return data.decode("utf-8", errors="ignore").strip()


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
YEARS_RE = re.compile(r"(\d{1,2})\+?\s*(?:years|yrs)", re.IGNORECASE)


def _fallback_profile(text: str, filename: str) -> dict:
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    name = first if 0 < len(first.split()) <= 5 and "@" not in first else Path(filename).stem.replace("_", " ")
    years = [int(y) for y in YEARS_RE.findall(text)]
    email = EMAIL_RE.search(text)
    return {
        "name": name.title() if name.islower() else name,
        "email": email.group(0) if email else "",
        "skills": [],
        "education": "",
        "years_experience": max(years) if years else 0,
        "summary": "",
    }


def extract_profile(text: str, filename: str) -> dict:
    """Structured profile = LLM extraction (20B) merged with a rule-based skill scan."""
    profile = _fallback_profile(text, filename)
    try:
        data = llm.chat_json(
            [
                {"role": "system", "content": "TASK=extract_profile\nYou extract structured data from resumes."},
                {
                    "role": "user",
                    "content": (
                        "Extract from this resume. Return JSON only with keys: "
                        '"name" (string), "email" (string), "skills" (list of short skill names), '
                        '"education" (string, highest degree and school), "years_experience" (number), '
                        '"summary" (one sentence).\n\nResume:\n' + text[:6000]
                    ),
                },
            ],
            model=llm.SMALL_MODEL,
            temperature=0.0,
            max_tokens=2000,
        )
        if isinstance(data, dict):
            for key in ("name", "email", "education", "summary"):
                if data.get(key):
                    profile[key] = str(data[key]).strip()
            try:
                profile["years_experience"] = float(data.get("years_experience") or profile["years_experience"])
            except (TypeError, ValueError):
                pass
            profile["skills"] = [normalize_skill(s) for s in (data.get("skills") or []) if str(s).strip()]
    except llm.LLMError:
        raise
    except Exception:  # noqa: BLE001 - bad JSON etc.: keep the rule-based fallback
        pass
    profile["skills"] = sorted(set(profile["skills"]) | set(skills_from_vocab(text)))
    profile["filename"] = filename
    profile["text"] = text
    return profile
