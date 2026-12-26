# RecruitFlow AI

Interactive multi-agent recruitment assistant. Humans approve every key step.

```
JD generator -> Evaluator -> Optimizer (loop, max_iter)  ->  Human approves JD
  -> Candidate selection (skills + Sentence-BERT)         ->  Human confirms shortlist
  -> Email loop (invite + rejection)                      ->  HR approves each email
  -> AI suggests interview questions                      ->  HR selects / adds questions
  -> Interview sheets (a human runs the interview)        ->  Ask-why chat + report
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # put your GROQ_API_KEY in it
streamlit run app.py
```

Then: **1** generate the JD, **2** load the sample resumes (or upload your own), analyse, confirm the shortlist,
**3** generate and approve emails, **4** generate interview questions, tick the ones you want, add your own, download the interview sheets, **5** ask why and download the report.

## Models

| Role | Default model | Override |
| --- | --- | --- |
| Generator, optimizer, interviewer | `openai/gpt-oss-120b` on Groq | `RF_BIG_MODEL` |
| Evaluator, extraction, answer grading | `openai/gpt-oss-20b` on Groq | `RF_SMALL_MODEL` |
| Semantic matching | Sentence-BERT `all-MiniLM-L6-v2` | `RF_SBERT_MODEL` |

If `sentence-transformers` is missing or cannot download its model, matching falls back to TF-IDF automatically
(the Candidates tab shows which engine is active). Set `RF_DISABLE_SBERT=1` to force TF-IDF.

## Project layout

```
app.py                  Streamlit UI (5 tabs, live loop trace, charts, chat)
recruitflow/loops.py    LangGraph generator -> evaluator -> optimizer graph
recruitflow/llm.py      Groq wrapper (retries, JSON parsing)
recruitflow/resume.py   PDF / DOCX / TXT reading, skill vocabulary, profile extraction
recruitflow/matching.py Requirements extraction, skill coverage, SBERT similarity, ranking, evidence
recruitflow/interview.py Question suggestions and the ask-why assistant
recruitflow/report.py   Markdown report
recruitflow/db.py       SQLite audit log (optional, shown in the sidebar)
sample_resumes/         Six fictional resumes
tests/                  Offline tests using a fake LLM (no key needed)
```

## How the score works

`score = 100 * (w_req * required_skill_coverage + w_sem * cosine(resume, JD) + w_pref * preferred_coverage) / (w_req + w_sem + w_pref)`

The weights are sliders in the sidebar, so you can see the ranking change live. A required skill counts as matched
if it is in the resume's skills, or (with Sentence-BERT) is semantically close to one.

## Tests

```bash
pip install pytest
python -m pytest tests -q      # fully offline
```

## Notes

- Resume text is sent to Groq for extraction and grading. Use sample or consented data.
- The app does not send email. Approved emails are downloaded as a zip.
- AI scores assist reviewers. They never reject a candidate on their own.
- A human conducts the interview. The AI only suggests questions.


## Emails: approve two templates, not every email
The AI writes one invitation and one rejection with `{{candidate_name}}` and `{{strengths}}` placeholders. HR approves each once (or rewrites with a comment). One click then fills in all candidates, so 500 emails need two approvals. A spot-check box lets HR read or edit any single email, and any leftover placeholder is flagged.

## API key
The key is read only from the `.env` file next to `app.py` (`GROQ_API_KEY=gsk_...`, no quotes, no spaces). It overrides any key already set in the terminal. Restart Streamlit after editing `.env`.

## Sending emails from the app (optional)
Add to `.env`: `SMTP_USER`, `SMTP_PASSWORD` (and optionally `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM_NAME`).
For Gmail: turn on 2-step verification, create an App Password at myaccount.google.com/apppasswords, and use that
16-character password. Then in the Emails tab: send a test email to yourself, tick the approval box, and press Send.
Addresses come from each resume. Emails without a valid address are skipped. Gmail allows about 500 emails a day.
