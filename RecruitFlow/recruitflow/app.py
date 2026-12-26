"""RecruitFlow AI - interactive Streamlit app.

Run:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from recruitflow import db, interview, llm, loops, matching, report, resume
from recruitflow import mailer
from recruitflow import templates as tpl

st.set_page_config(page_title="RecruitFlow AI", page_icon="🧭", layout="wide")

SAMPLE_DIR = Path(__file__).parent / "sample_resumes"

st.markdown(
    """
<style>
.block-container,[data-testid="stMainBlockContainer"]{padding-top:4.5rem !important;max-width:1180px}
.rf-head{display:flex;align-items:center;gap:1rem;margin:3.2rem 0 1rem;background:#fff;border:1px solid #e6e3f3;border-radius:20px;padding:1.1rem 1.5rem;box-shadow:0 8px 22px rgba(91,63,208,.10)}
.rf-logo{width:54px;height:54px;flex-shrink:0;border-radius:16px;background:linear-gradient(135deg,#5b3fd0,#8b5cf6);color:#fff;font-weight:800;font-size:1.6rem;display:flex;align-items:center;justify-content:center}
.rf-head h1{margin:0;font-size:2rem;line-height:1.15;font-weight:800;letter-spacing:-.6px;color:#1c1b29;padding:0}
.rf-head h1 span{color:#5b3fd0}
.rf-head p{margin:.25rem 0 0;font-size:.95rem;color:#5d5b73;line-height:1.4}
.rf-steps{display:flex;gap:.5rem;flex-wrap:wrap;margin:.2rem 0 1rem}
.rf-step{padding:.4rem .95rem;border-radius:999px;font-size:.85rem;font-weight:600;border:1px solid #e0ddf0;color:#5d5b73;background:#fff}
.rf-step.done{background:#e7f6ec;border-color:#bfe5cc;color:#17623a}
.rf-step.now{background:#5b3fd0;border-color:#5b3fd0;color:#fff}
.st-key-pills .stButton>button{width:100%;border-radius:999px;font-weight:600;padding:.45rem 1rem;white-space:nowrap}
[data-testid="stMetric"]{background:#fff;border:1px solid #e6e3f3;border-radius:16px;padding:.9rem 1.1rem}
[data-testid="stMetricValue"]{font-weight:800}
[data-testid="stExpander"]{background:#fff;border:1px solid #e6e3f3;border-radius:14px}
[data-testid="stForm"]{background:#fff;border:1px solid #e6e3f3;border-radius:16px}
.stButton>button,.stDownloadButton>button{border-radius:12px;font-weight:600}
.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:#5b3fd0;border-color:#5b3fd0}
.chip{display:inline-block;padding:3px 11px;border-radius:999px;margin:2px;font-size:.8rem;font-weight:600}
.chip.ok{background:#e7f6ec;color:#17623a}.chip.miss{background:#fdecea;color:#9b1c1c}
.chip.pref{background:#e8e4fb;color:#3d27a3}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- state
DEFAULTS = {
    "jd_state": None, "jd_inputs": None, "jd_approved": False, "reqs": None,
    "resumes": {}, "profiles": {}, "scores": [], "shortlist": [], "shortlist_confirmed": False,
    "emails": {}, "email_ver": {}, "templates": {}, "questions": {}, "ask_history": [],
    "celebrated": False,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v
S = st.session_state


def reset_downstream(from_stage: str) -> None:
    order = ["jd", "candidates", "emails", "interview"]
    idx = order.index(from_stage)
    if idx <= 0:
        S.jd_approved = False
    if idx <= 1:
        S.ask_history = []  # the chat was about the old JD / old candidates
        S.reqs, S.profiles, S.scores, S.shortlist, S.shortlist_confirmed = None, {}, [], [], False
    if idx <= 2:
        S.emails, S.email_ver, S.templates, S.celebrated = {}, {}, {}, False
        st.session_state.pop("spot_pick", None)
    if idx <= 3:
        S.questions = {}


def key_ok() -> bool:
    if not llm.has_key():
        st.error("Add GROQ_API_KEY to the .env file and restart the app to run the AI steps.")
        return False
    return True


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    if llm.has_key():
        st.success("Groq API key loaded from .env")
        st.caption(f"Key: `{llm.key_hint()}`")
        if st.button("Test my key"):
            err = llm.test_key()
            if err:
                st.error("Groq rejected this key. Create a new one at console.groq.com and replace it in .env. "
                         f"Details: {err}")
            else:
                st.success("Groq accepted the key.")
    else:
        st.error("No Groq API key found. Put GROQ_API_KEY=gsk_... in the .env file, then restart the app.")
    st.caption(("Key found" if llm.has_key() else "No key yet") + f" | Generator/optimizer: `{llm.BIG_MODEL}`  \n"
               f"Evaluator/extraction: `{llm.SMALL_MODEL}`")
    st.subheader("Loop")
    max_iter = st.slider("Max rounds (max_iter)", 1, 5, 3)
    pass_score = st.slider("Evaluator pass score", 6, 10, 8)
    st.subheader("Matching weights")
    w_req = st.slider("Required skills", 0.0, 1.0, 0.6, 0.05)
    w_sem = st.slider("Semantic similarity (SBERT)", 0.0, 1.0, 0.3, 0.05)
    w_pref = st.slider("Preferred skills", 0.0, 1.0, 0.1, 0.05)
    weights = {"req": w_req, "sem": w_sem, "pref": w_pref}
    st.subheader("Shortlist")
    top_k = st.slider("Top K", 1, 10, 3)
    min_score = st.slider("Minimum score", 0, 100, 40)
    st.subheader("Email details")
    company = st.text_input("Company", "Acme Labs")
    hr_name = st.text_input("Sender name", "HR Team")
    with st.expander("Audit log (SQLite)"):
        rows = db.recent(15)
        if rows:
            st.dataframe(pd.DataFrame(rows, columns=["time", "event", "subject", "detail"]),
                         hide_index=True)
        else:
            st.caption("Nothing logged yet.")

# --------------------------------------------------------------------------- header + navigation
PAGES = ["1 Job description", "2 Candidates", "3 Emails", "4 Interview", "5 Ask and report"]
if "page" not in st.session_state:
    st.session_state["page"] = PAGES[0]


def goto_page(page: str) -> None:
    st.session_state["page"] = page


st.markdown(
    '<div style="background:#e8e4fb;border:1px solid #cfc7f5;border-radius:22px;padding:26px 34px;'
    'margin:3.2rem 0 1rem;display:flex;align-items:center;gap:22px;flex-wrap:wrap">'
    '<div style="width:76px;height:76px;border-radius:22px;background:#5b3fd0;color:#ffffff;'
    'display:flex;align-items:center;justify-content:center;font-size:42px;font-weight:700;flex-shrink:0">R</div>'
    '<div style="flex:1;min-width:260px">'
    '<div style="font-size:60px;line-height:1.04;font-weight:800;color:#26215c;letter-spacing:-1.8px">RecruitFlow</div>'
    '<div style="font-size:15px;color:#3c3489;margin-top:8px;line-height:1.5">Generate the JD, shortlist by skills, '
    'approve emails, pick interview questions. Humans approve every key step.</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

all_emails_done = bool(S.emails) and all(e["status"] == "approved" for e in S.emails.values())
interviewed = any(q.get("selected", True) for qs in S.questions.values() for q in qs)
stage_done = [S.jd_approved, S.shortlist_confirmed, all_emails_done, interviewed, False]
try:
    pill_box = st.container(key="pills")
except TypeError:  # very old Streamlit
    pill_box = st.container()
with pill_box:
    pill_cols = st.columns(len(PAGES))
    for i, (col, name) in enumerate(zip(pill_cols, PAGES)):
        label = ("✓ " + name) if stage_done[i] and st.session_state["page"] != name else name
        col.button(label, key=f"pill_{i}", on_click=goto_page, args=(name,),
                   type="primary" if st.session_state["page"] == name else "secondary")
page = st.session_state["page"]


# --------------------------------------------------------------------------- helpers
def run_with_trace(label: str, kind: str, inputs: dict, draft=None, human_feedback="", history=None) -> dict | None:
    """Run the LangGraph loop and show every step live."""
    final = None
    try:
        with st.status(label, expanded=True) as status:
            for node, _upd, state in loops.stream_loop(
                kind, inputs, max_iter=max_iter, pass_score=pass_score,
                draft=draft, human_feedback=human_feedback, history=history,
            ):
                if node == "generate":
                    st.write(f"**Generator** ({llm.BIG_MODEL.split('/')[-1]}) wrote the first draft")
                elif node == "evaluate":
                    h = state["history"][-1]
                    icon = "✅" if h["verdict"] == "accept" else "❌"
                    st.write(f"{icon} **Evaluator** ({llm.SMALL_MODEL.split('/')[-1]}) round {state['round']}: "
                             f"score **{h['score']:.0f}/10**")
                    if h["verdict"] == "reject" and h["feedback"]:
                        st.caption(h["feedback"])
                elif node == "optimize":
                    st.write(f"**Optimizer** ({llm.BIG_MODEL.split('/')[-1]}) rewrote the draft")
                final = state
            if final:
                msg = {"accepted": "accepted by the evaluator",
                       "max_rounds": f"stopped at max_iter = {max_iter}, sent to human review"}.get(
                    final["status"], final["status"])
                status.update(label=f"{label}: {msg}", state="complete")
    except llm.LLMError as e:
        st.error(f"Model error: {e}")
        return None
    if final:
        for h in final["history"][-final["round"]:]:
            db.log(f"loop_{kind}_round", inputs.get("candidate_name", inputs.get("role", "")),
                   {"score": h["score"], "verdict": h["verdict"], "feedback": h["feedback"]})
    return final


def show_history(state: dict) -> None:
    hist = state.get("history", [])
    if len(hist) > 1:
        st.line_chart(pd.DataFrame({"Evaluator score": [h["score"] for h in hist]},
                                   index=[f"Round {h['n']}" for h in hist]), height=160)
    with st.expander("See every draft and the feedback"):
        for h in hist:
            st.markdown(f"**Round {h['n']}**: {h['score']:.0f}/10, {h['verdict']}")
            if h["feedback"]:
                st.caption(h["feedback"])
            st.code(h["draft"], language="markdown")


def chips(items: list[str], cls: str) -> str:
    return "".join(f'<span class="chip {cls}">{i}</span>' for i in items) or "<i>none</i>"




def nav_buttons(i: int, done: bool, hint: str) -> None:
    """Back / Next buttons at the bottom of a page, so nobody scrolls up to change tab."""
    st.divider()
    c1, c2, c3 = st.columns([1, 3, 1])
    if i > 0:
        c1.button(f"← Back to {PAGES[i - 1][2:]}", key=f"back_{i}", on_click=goto_page, args=(PAGES[i - 1],))
    if i < len(PAGES) - 1:
        c2.caption("Step complete. Continue to the next tab." if done else hint)
        c3.button(f"Next: {PAGES[i + 1][2:]} →", key=f"next_{i}", on_click=goto_page, args=(PAGES[i + 1],),
                  type="primary" if done else "secondary")


# =========================================================================== 1. JD
if page == PAGES[0]:
    st.subheader("Create the job description")
    with st.form("jd_form"):
        c1, c2, c3 = st.columns(3)
        role = c1.text_input("Role", "Machine Learning Engineer")
        seniority = c2.selectbox("Seniority", ["Junior", "Mid-level", "Senior", "Lead"], index=1)
        location = c3.text_input("Location", "Bengaluru (hybrid)")
        must = st.text_input("Must-have skills (comma separated)", "Python, PyTorch, NLP, AWS")
        context = st.text_area("Context", "Team builds search and recommendation features. "
                                          "The role works on LLM and RAG systems.")
        go = st.form_submit_button("Generate with the loop", type="primary")
    if go and key_ok():
        inputs = {"role": role, "seniority": seniority, "company": company, "location": location,
                  "must_have_skills": must, "context": context}
        final = run_with_trace("Writing the job description", "jd", inputs)
        if final:
            reset_downstream("jd")
            S.jd_inputs, S.jd_state = inputs, final

    if S.jd_state:
        st_ = S.jd_state
        m1, m2, m3 = st.columns(3)
        m1.metric("Rounds used", st_["round"])
        m2.metric("Evaluator score", f"{st_['score']:.0f}/10")
        m3.metric("Status", {"accepted": "Accepted", "max_rounds": "Max rounds"}.get(st_["status"], st_["status"]))
        show_history(st_)
        st.markdown("---")
        st.markdown(st_["draft"])
        st.markdown("---")
        if S.jd_approved:
            st.success("JD approved. Go to the Candidates tab.")
        else:
            st.info("Human review: approve this JD, or reject it with comments for the optimizer.")
            a, b = st.columns([1, 3])
            if a.button("Approve JD", type="primary"):
                S.jd_approved = True
                db.log("jd_approved", S.jd_inputs["role"])
                st.rerun()
            with b:
                comment = st.text_area("Rejection comments", key="jd_comment",
                                       placeholder="e.g. Add a line about on-call, cut the PhD requirement")
                if st.button("Reject and revise"):
                    if not comment.strip():
                        st.warning("Write a comment first so the optimizer knows what to change.")
                    elif key_ok():
                        db.log("jd_rejected", S.jd_inputs["role"], comment)
                        final = run_with_trace("Revising with your comments", "jd", S.jd_inputs,
                                               draft=st_["draft"], human_feedback=comment,
                                               history=st_["history"])
                        if final:
                            S.jd_state = final
                            st.rerun()

if page == PAGES[0]:
    nav_buttons(0, S.jd_approved, "Approve the job description to continue.")

# =========================================================================== 2. Candidates
if page == PAGES[1]:
    if not S.jd_approved:
        st.info("Approve the job description first.")
    else:
        st.subheader("Add resumes and shortlist by skills")
        c1, c2 = st.columns([3, 1])
        files = c1.file_uploader("Upload resumes (PDF, DOCX, TXT)", type=["pdf", "docx", "txt", "md"],
                                 accept_multiple_files=True)
        if c2.button("Load sample resumes"):
            for p in sorted(SAMPLE_DIR.glob("*.txt")):
                S.resumes[p.name] = resume.read_file(p.name, p.read_bytes())
            S.profiles, S.shortlist_confirmed = {}, False
        for f in files or []:
            if f.name not in S.resumes:
                S.resumes[f.name] = resume.read_file(f.name, f.getvalue())
                S.profiles = {}
        st.caption(f"{len(S.resumes)} resume(s) loaded")

        if S.resumes and st.button("Analyse candidates", type="primary") and key_ok():
            try:
                with st.status("Reading the JD and resumes", expanded=True) as status:
                    st.write("Extracting required and preferred skills from the approved JD")
                    S.reqs = matching.extract_requirements(S.jd_state["draft"])
                    profiles = {}
                    bar = st.progress(0.0)
                    for i, (fname, text) in enumerate(S.resumes.items(), 1):
                        st.write(f"Extracting profile: {fname}")
                        p = resume.extract_profile(text, fname)
                        profiles[p["name"]] = p
                        bar.progress(i / len(S.resumes))
                    S.profiles = profiles
                    S.shortlist_confirmed = False
                    reset_downstream("emails")
                    status.update(label="Analysis complete", state="complete")
                db.log("candidates_analysed", "", {"count": len(S.profiles)})
            except llm.LLMError as e:
                st.error(f"Model error: {e}")

        if S.profiles and S.reqs:
            S.scores = matching.rank(S.profiles, S.jd_state["draft"], S.reqs, weights)
            scores = S.scores
            auto = [r["name"] for r in scores[:top_k] if r["score"] >= min_score]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Candidates", len(scores))
            s2.metric("Best score", f"{scores[0]['score']:.0f}")
            s3.metric("Average", f"{sum(r['score'] for r in scores) / len(scores):.0f}")
            s4.metric("Similarity engine", "Sentence-BERT" if scores[0]["backend"] == "sbert" else "TF-IDF")

            st.markdown(f"**Required:** {chips(S.reqs['required'], 'ok')}", unsafe_allow_html=True)
            st.markdown(f"**Preferred:** {chips(S.reqs['preferred'], 'pref')}", unsafe_allow_html=True)

            df = pd.DataFrame([{
                "Candidate": r["name"], "Score": r["score"],
                "Required matched": f"{len(r['required_matched'])}/{len(S.reqs['required'])}",
                "Semantic": r["semantic"],
            } for r in scores])
            st.dataframe(df, hide_index=True, column_config={
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
                "Semantic": st.column_config.NumberColumn(format="%.2f"),
            })
            st.bar_chart(df.set_index("Candidate")["Score"], height=220)

            for r in scores:
                prof = S.profiles[r["name"]]
                with st.expander(f"{r['name']}: {r['score']:.0f}/100"):
                    st.caption(f"{prof.get('education', '')} | {prof.get('years_experience', '?')} years | "
                               f"{prof.get('summary', '')}")
                    st.markdown("Matched: " + chips([m["skill"] for m in r["required_matched"]], "ok"),
                                unsafe_allow_html=True)
                    st.markdown("Skill gaps: " + chips(r["required_missing"], "miss"), unsafe_allow_html=True)
                    for skill, ev in r["evidence"].items():
                        if ev:
                            st.caption(f"**{skill}**: \"{ev}\"")

            st.markdown("### Shortlist (you decide)")
            default = [n for n in (S.shortlist if S.shortlist else auto) if n in S.profiles]
            chosen = st.multiselect("Shortlisted candidates", [r["name"] for r in scores], default=default,
                                    help=f"Suggested: top {top_k} with score of at least {min_score}.")
            if st.button("Confirm shortlist", type="primary"):
                if not chosen:
                    st.warning("Pick at least one candidate.")
                else:
                    S.shortlist = chosen
                    S.ask_history = []
                    S.shortlist_confirmed = True
                    reset_downstream("emails")
                    db.log("shortlist_confirmed", "", chosen)
                    st.rerun()
            if S.shortlist_confirmed:
                st.success(f"Shortlist confirmed: {', '.join(S.shortlist)}. Go to the Emails tab.")

if page == PAGES[1]:
    nav_buttons(1, S.shortlist_confirmed, "Confirm the shortlist to continue.")

# =========================================================================== 3. Emails
if page == PAGES[2]:
    if not S.shortlist_confirmed:
        st.info("Confirm a shortlist first.")
    else:
        n_inv, n_rej = len(S.shortlist), len(S.scores) - len(S.shortlist)
        st.subheader("Approve two email templates, not every email")
        st.caption(f"The AI writes one invitation and one rejection with placeholders. You approve each once. "
                   f"The app then fills in every candidate's name and strengths: {n_inv} invitations and "
                   f"{n_rej} rejections. This app does not send mail: download the emails and send them "
                   f"from your mail system.")
        TPL_LABEL = {"invite": "Invitation template", "reject": "Rejection template"}

        if len(S.templates) < 2 and st.button("Generate both templates", type="primary") and key_ok():
            for kind in ("invite", "reject"):
                if kind in S.templates:
                    continue
                inputs = {"candidate_name": "{{candidate_name}}", "role": S.jd_inputs["role"],
                          "company": company, "sender": hr_name}
                if kind == "invite":
                    inputs["candidate_strengths"] = "{{strengths}}"
                    inputs["next_step"] = "a 45-minute technical interview; reply with your availability"
                final = run_with_trace(TPL_LABEL[kind], kind, inputs)
                if final is None:
                    break
                S.templates[kind] = {"draft": final["draft"], "status": "pending", "inputs": inputs,
                                     "history": final["history"], "state": final, "ver": 0}
            st.rerun()

        for kind, t in S.templates.items():
            badge = "Approved" if t["status"] == "approved" else "Waiting for HR"
            with st.expander(f"{TPL_LABEL[kind]} | {badge}", expanded=t["status"] != "approved"):
                st.caption("Keep {{candidate_name}}" + (" and {{strengths}}" if kind == "invite" else "")
                           + " in the text. They are replaced for each candidate.")
                text = st.text_area("Template text (you can edit it)", t["draft"], height=260,
                                    key=f"tpl_{kind}_{t['ver']}", disabled=t["status"] == "approved")
                show_history(t["state"])
                if t["status"] == "approved":
                    if st.button("Undo approval", key=f"tpl_undo_{kind}"):
                        t["status"] = "pending"
                        S.emails, S.celebrated = {}, False
                        st.rerun()
                else:
                    miss = tpl.missing_placeholders(text)
                    if miss:
                        st.warning("Missing placeholder: " + ", ".join("{{" + m + "}}" for m in miss))
                    dup = tpl.repeated(text)
                    if dup:
                        st.warning("{{strengths}} appears more than once, so the email will repeat the skills. "
                                   "Edit the text so it appears only once.")
                    miss = miss + dup
                    a, b = st.columns([1, 3])
                    if a.button("Approve template", key=f"tpl_ok_{kind}", type="primary", disabled=bool(miss)):
                        t["draft"], t["status"] = text, "approved"
                        db.log("template_approved", kind, "")
                        st.rerun()
                    with b:
                        note = st.text_input("Rejection comment", key=f"tpl_note_{kind}_{t['ver']}",
                                             placeholder="What should change?")
                        if st.button("Reject and rewrite", key=f"tpl_rej_{kind}"):
                            if not note.strip():
                                st.warning("Add a comment first.")
                            elif key_ok():
                                db.log("template_rejected", kind, note)
                                final = run_with_trace(f"Rewriting {TPL_LABEL[kind].lower()}", kind, t["inputs"],
                                                       draft=text, human_feedback=note, history=t["history"])
                                if final:
                                    t.update(draft=final["draft"], history=final["history"], state=final,
                                             ver=t["ver"] + 1)
                                    st.rerun()

        both = len(S.templates) == 2 and all(t["status"] == "approved" for t in S.templates.values())
        if both and not S.emails:
            if st.button(f"Prepare all {len(S.scores)} emails", type="primary"):
                for r in S.scores:
                    name = r["name"]
                    kind = "invite" if name in S.shortlist else "reject"
                    vals = {"candidate_name": name.split()[0] if name else name, "strengths":
                            tpl.strengths_text([m["skill"] for m in r["required_matched"]]),
                            "role": S.jd_inputs["role"], "company": company, "sender": hr_name}
                    S.emails[name] = {"kind": kind, "draft": tpl.render(S.templates[kind]["draft"], vals),
                                      "status": "approved", "from_template": True}
                db.log("emails_prepared", "", len(S.emails))
                st.rerun()

        if S.emails:
            st.success(f"{len(S.emails)} emails are ready: {sum(e['kind'] == 'invite' for e in S.emails.values())} "
                       f"invitations and {sum(e['kind'] == 'reject' for e in S.emails.values())} rejections, "
                       f"all built from your approved templates.")
            bad = [n for n, e in S.emails.items() if tpl.leftovers(e["draft"])]
            if bad:
                st.warning("These emails still contain an unfilled placeholder, please check: " + ", ".join(bad))
            st.markdown("**Spot check**")
            labels = {f"{n} ({em['kind']})": n for n, em in S.emails.items()}
            pick = labels[st.selectbox("Preview a candidate's email", list(labels), key="spot_pick")]
            e = S.emails[pick]
            new_text = st.text_area("Email for this candidate (edit only if needed)", e["draft"], height=220,
                                    key=f"mail_{pick}_{hash(e['draft']) % 10**6}")
            if new_text != e["draft"] and st.button("Save changes to this email"):
                e["draft"], e["edited"] = new_text, True
                db.log("email_edited", pick, "")
                st.rerun()
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for n, em in S.emails.items():
                    z.writestr(f"{n.replace(' ', '_')}_{em['kind']}.txt", em["draft"])
                z.writestr("_all_emails.csv", "name,type,subject\n" + "\n".join(
                    f"{n},{em['kind']},{tpl.subject_of(em['draft']).replace(',', ' ')}" for n, em in S.emails.items()))
            st.download_button("Download all emails (.zip)", buf.getvalue(), "approved_emails.zip",
                               "application/zip", type="primary")
            st.divider()
            st.markdown("**Send from here (optional)**")
            if not mailer.is_configured():
                st.info("To send directly, add SMTP_USER and SMTP_PASSWORD to the .env file and restart. "
                        "For Gmail use an App Password, not your normal password. See the README.")
            else:
                cfg = mailer.config()
                st.caption(f"Sending as {cfg['user']} via {cfg['host']}.")
                rows = []
                for n, em in S.emails.items():
                    addr = (S.profiles.get(n, {}).get("email") or "").strip()
                    rows.append({"name": n, "type": em["kind"], "to": addr,
                                 "status": "sent" if em.get("sent") else
                                           ("no valid address" if not mailer.valid_address(addr) else "ready")})
                st.dataframe(pd.DataFrame(rows), hide_index=True)
                t1, t2 = st.columns([2, 1])
                test_to = t1.text_input("Test address", value=cfg["user"], key="test_to")
                if t2.button("Send a test email to this address"):
                    try:
                        r = mailer.send_many([(test_to, "Subject: RecruitFlow test\n\nYour SMTP settings work.")])[0]
                        st.success("Test sent. Check the inbox.") if r["ok"] else st.error(r["error"])
                    except Exception as ex:
                        st.error(f"Could not log in or connect: {ex}")
                todo = [r for r in rows if r["status"] == "ready"]
                fake = [r["to"] for r in todo if r["to"].lower().endswith(("@example.com", "@example.org"))]
                if fake:
                    st.warning(f"{len(fake)} addresses end in example.com (the sample resumes). They are not real "
                               "inboxes and will bounce. Use your own test resumes first.")
                sure = st.checkbox(f"I approve sending {len(todo)} emails now. This cannot be undone.", key="send_ok")
                if st.button(f"Send {len(todo)} emails", type="primary", disabled=not (sure and todo)):
                    bar = st.progress(0.0, text="Connecting")
                    try:
                        res = mailer.send_many(
                            [(r["to"], S.emails[r["name"]]["draft"]) for r in todo],
                            on_progress=lambda i, n: bar.progress(i / n, text=f"Sent {i} of {n}"))
                    except Exception as ex:
                        st.error(f"Could not log in or connect: {ex}")
                        res = []
                    for r, out in zip(todo, res):
                        if out["ok"]:
                            S.emails[r["name"]]["sent"] = True
                            db.log("email_sent", r["name"], r["to"])
                        else:
                            st.error(f"{r['name']}: {out['error']}")
                    st.rerun()
            if not S.celebrated:
                S.celebrated = True
                st.balloons()

if page == PAGES[2]:
    nav_buttons(2, bool(S.emails), "Prepare the emails to continue.")

# =========================================================================== 4. Interview
if page == PAGES[3]:
    if not S.shortlist_confirmed:
        st.info("Confirm a shortlist first.")
    else:
        st.subheader("Interview questions for your interviewer")
        st.caption("The AI suggests questions for each shortlisted candidate. HR picks the ones to use, adds "
                   "their own, and a human runs the real interview.")
        n_q = st.slider("Suggested questions per candidate", 3, 10, 6)

        def gen_for(names: list[str]) -> None:
            bar = st.progress(0.0, text="Starting")
            try:
                for i, nm in enumerate(names):
                    row = next(x for x in S.scores if x["name"] == nm)
                    S.questions[nm] = interview.generate_questions(
                        S.profiles[nm], S.jd_state["draft"], row["required_missing"], n_q)
                    bar.progress((i + 1) / len(names), text=f"Questions ready for {nm}")
                    db.log("questions_generated", nm)
            except llm.LLMError as e:
                st.error(f"Model error: {e}")

        if st.button("Generate for all shortlisted", type="primary") and key_ok():
            gen_for(S.shortlist)
            st.rerun()

        name = st.selectbox("Candidate", S.shortlist)
        r = next(x for x in S.scores if x["name"] == name)
        qs = S.questions.get(name)
        if qs is None:
            st.info("No questions yet for this candidate.")
        else:
            st.markdown("Skill gaps to probe: " + chips(r["required_missing"], "miss"), unsafe_allow_html=True)
            for i, q in enumerate(qs):
                q["selected"] = st.checkbox(
                    f"{q['question']}", value=q.get("selected", True), key=f"selq_{name}_{i}_{len(qs)}",
                    help=f"Tests: {q['tests']} | Difficulty: {q['difficulty']}")
            with st.form(f"add_{name}_{len(qs)}", clear_on_submit=True):
                own = st.text_input("Add your own question")
                if st.form_submit_button("Add question") and own.strip():
                    qs.append({"question": own.strip(), "tests": "HR question", "difficulty": "custom",
                               "selected": True})
                    st.rerun()
            picked = sum(q["selected"] for q in qs)
            st.caption(f"{picked} of {len(qs)} questions selected")
            if st.button("Regenerate for this candidate") and key_ok():
                gen_for([name])
                st.rerun()
            sheet = report.build_interview_sheet(name, S.jd_inputs["role"], S.profiles[name], r, qs)
            st.download_button("Download interview sheet for this candidate", sheet,
                               f"interview_{name.replace(' ', '_')}.md", "text/markdown")
        ready = [n for n in S.shortlist if S.questions.get(n)]
        if len(ready) > 1:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for n in ready:
                    row = next(x for x in S.scores if x["name"] == n)
                    z.writestr(f"interview_{n.replace(' ', '_')}.md", report.build_interview_sheet(
                        n, S.jd_inputs["role"], S.profiles[n], row, S.questions[n]))
            st.download_button("Download all interview sheets (.zip)", buf.getvalue(),
                               "interview_sheets.zip", "application/zip")

if page == PAGES[3]:
    nav_buttons(3, interviewed, "Select interview questions to continue.")

# =========================================================================== 5. Ask + report
if page == PAGES[4]:
    if not S.scores:
        st.info("Analyse candidates first, then you can ask why anyone was shortlisted.")
    else:
        st.subheader("Ask why")
        ctx = interview.build_context({
            "jd": S.jd_state["draft"] if S.jd_state else "", "reqs": S.reqs, "scores": S.scores,
            "shortlist": S.shortlist, "profiles": S.profiles, "questions": S.questions})
        names = [r["name"] for r in S.scores]
        suggestions = [f"Why was {names[0]} ranked first?", "Compare the top two candidates",
                       "What skills is each shortlisted candidate missing?"]
        cols = st.columns(len(suggestions))
        picked = None
        for c, s_ in zip(cols, suggestions):
            if c.button(s_, key=f"sug_{s_}"):
                picked = s_
        if S.ask_history and st.button("Clear chat", key="clear_chat"):
            S.ask_history = []
            st.rerun()
        for m in S.ask_history:
            with st.chat_message(m["role"]):
                st.write(m["content"])
        typed = st.chat_input("Ask about a candidate, a score or a skill gap", key="ask_input")
        q = typed or picked
        if q and key_ok():
            S.ask_history.append({"role": "user", "content": q})
            try:
                with st.spinner("Checking the data"):
                    a = interview.ask_why(q, ctx, S.ask_history[:-1])
                S.ask_history.append({"role": "assistant", "content": a})
            except llm.LLMError as e:
                st.error(f"Model error: {e}")
            st.rerun()

        st.markdown("---")
        st.subheader("Assessment report")
        md = report.build_report({
            "jd": S.jd_state["draft"] if S.jd_state else "", "reqs": S.reqs, "scores": S.scores,
            "shortlist": S.shortlist, "questions": S.questions, "emails": S.emails})
        st.download_button("Download report (.md)", md, "recruitflow_report.md", "text/markdown")
        with st.expander("Preview"):
            st.markdown(md)

if page == PAGES[4]:
    nav_buttons(4, False, "")
