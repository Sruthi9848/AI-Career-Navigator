"""Candidate-job matching: Sentence-BERT similarity (TF-IDF fallback) plus skill coverage."""
from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

from . import llm
from .resume import normalize_skill, skills_from_vocab

SKILL_SIM_THRESHOLD = 0.78


class Embedder:
    """Sentence-BERT when available, TF-IDF otherwise. Exposes similarity(a, b)."""

    def __init__(self) -> None:
        self.backend = "tfidf"
        self.model = None
        if os.getenv("RF_DISABLE_SBERT") != "1":
            try:
                from sentence_transformers import SentenceTransformer  # noqa: PLC0415

                self.model = SentenceTransformer(os.getenv("RF_SBERT_MODEL", "all-MiniLM-L6-v2"))
                self.backend = "sbert"
            except Exception:  # noqa: BLE001 - not installed or model download blocked
                self.model = None

    def similarity(self, a: list[str], b: list[str]) -> np.ndarray:
        if not a or not b:
            return np.zeros((len(a), len(b)))
        if self.model is not None:
            ea = self.model.encode(a, normalize_embeddings=True)
            eb = self.model.encode(b, normalize_embeddings=True)
            return np.clip(ea @ eb.T, 0, 1)
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        m = vec.fit_transform(a + b)
        ma, mb = m[: len(a)], m[len(a):]
        return np.clip((ma @ mb.T).toarray(), 0, 1)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


def extract_requirements(jd_text: str) -> dict:
    """Pull required and preferred skills out of the approved JD (20B model, vocab fallback)."""
    req: list[str] = []
    pref: list[str] = []
    try:
        data = llm.chat_json(
            [
                {"role": "system", "content": "TASK=extract_requirements\nYou extract hiring requirements."},
                {
                    "role": "user",
                    "content": (
                        "From this job description return JSON only: "
                        '{"required": [<short skill names>], "preferred": [<short skill names>]}. '
                        "Use short names like 'python', 'aws', 'machine learning'. Max 12 required.\n\n"
                        + jd_text[:6000]
                    ),
                },
            ],
            model=llm.SMALL_MODEL,
            temperature=0.0,
            max_tokens=1500,
        )
        if isinstance(data, dict):
            req = [normalize_skill(s) for s in data.get("required", []) if str(s).strip()]
            pref = [normalize_skill(s) for s in data.get("preferred", []) if str(s).strip()]
    except llm.LLMError:
        raise
    except Exception:  # noqa: BLE001
        pass
    if not req:
        req = skills_from_vocab(jd_text)
    req = list(dict.fromkeys(req))[:15]
    pref = [p for p in dict.fromkeys(pref) if p not in req][:10]
    return {"required": req, "preferred": pref}


def find_evidence(text: str, skill: str) -> str:
    pat = re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(skill) + r"(?![A-Za-z0-9+#])", re.IGNORECASE)
    for line in text.splitlines():
        if pat.search(line):
            line = line.strip(" -*\u2022\t")
            return line[:160]
    return ""


def _match_skills(wanted: list[str], have: list[str], emb: Embedder) -> tuple[list[dict], list[str]]:
    """Return (matched [{skill, via}], missing). Exact first, then semantic when SBERT is on."""
    have_set = set(have)
    matched: list[dict] = []
    missing: list[str] = []
    sims = emb.similarity(wanted, have) if (emb.backend == "sbert" and have) else None
    for i, skill in enumerate(wanted):
        if skill in have_set:
            matched.append({"skill": skill, "via": "exact"})
        elif sims is not None and sims[i].max() >= SKILL_SIM_THRESHOLD:
            matched.append({"skill": skill, "via": f"similar to '{have[int(sims[i].argmax())]}'"})
        else:
            missing.append(skill)
    return matched, missing


def score_candidate(profile: dict, jd_text: str, reqs: dict, weights: dict,
                    emb: Embedder | None = None) -> dict:
    emb = emb or get_embedder()
    have = profile.get("skills", [])
    req_matched, req_missing = _match_skills(reqs["required"], have, emb)
    pref_matched, pref_missing = _match_skills(reqs["preferred"], have, emb)
    req_cov = len(req_matched) / len(reqs["required"]) if reqs["required"] else 0.0
    pref_cov = len(pref_matched) / len(reqs["preferred"]) if reqs["preferred"] else 0.0
    semantic = float(emb.similarity([profile["text"]], [jd_text])[0, 0])

    w_req, w_sem, w_pref = weights["req"], weights["sem"], weights["pref"]
    total_w = (w_req + w_sem + w_pref) or 1.0
    score = 100 * (w_req * req_cov + w_sem * semantic + w_pref * pref_cov) / total_w
    evidence = {m["skill"]: find_evidence(profile["text"], m["skill"]) for m in req_matched}
    return {
        "name": profile["name"],
        "score": round(score, 1),
        "required_coverage": round(req_cov, 3),
        "preferred_coverage": round(pref_cov, 3),
        "semantic": round(semantic, 3),
        "required_matched": req_matched,
        "required_missing": req_missing,
        "preferred_matched": pref_matched,
        "preferred_missing": pref_missing,
        "evidence": evidence,
        "backend": emb.backend,
    }


def rank(profiles: dict[str, dict], jd_text: str, reqs: dict, weights: dict) -> list[dict]:
    emb = get_embedder()
    scored = [score_candidate(p, jd_text, reqs, weights, emb) for p in profiles.values()]
    return sorted(scored, key=lambda r: r["score"], reverse=True)
