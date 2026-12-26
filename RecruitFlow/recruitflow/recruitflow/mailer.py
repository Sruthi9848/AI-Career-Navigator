"""Send approved emails over SMTP. Settings come from the .env file."""
from __future__ import annotations

import os
import re
import smtplib
import ssl
from email.message import EmailMessage

EMAIL_OK = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def config() -> dict:
    return {
        "host": os.getenv("SMTP_HOST", "smtp.gmail.com"),
        "port": int(os.getenv("SMTP_PORT", "587")),
        "user": os.getenv("SMTP_USER", ""),
        "password": os.getenv("SMTP_PASSWORD", "").replace(" ", ""),
        "from_name": os.getenv("SMTP_FROM_NAME", ""),
    }


def is_configured() -> bool:
    c = config()
    return bool(c["user"] and c["password"])


def split_subject(draft: str) -> tuple[str, str]:
    lines = draft.strip().splitlines()
    if lines and lines[0].lower().startswith("subject:"):
        return lines[0].split(":", 1)[1].strip(), "\n".join(lines[1:]).strip()
    return "Your application", draft.strip()


def valid_address(addr: str) -> bool:
    return bool(addr and EMAIL_OK.match(addr.strip()))


def send_many(items: list[tuple[str, str]], on_progress=None) -> list[dict]:
    """items = [(to_address, draft_text)]. One SMTP connection, one result row per email."""
    c = config()
    results = []
    ctx = ssl.create_default_context()
    with smtplib.SMTP(c["host"], c["port"], timeout=30) as s:
        s.starttls(context=ctx)
        s.login(c["user"], c["password"])
        for i, (to, draft) in enumerate(items):
            subject, body = split_subject(draft)
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = f'{c["from_name"]} <{c["user"]}>' if c["from_name"] else c["user"]
            msg["To"] = to
            msg.set_content(body)
            try:
                s.send_message(msg)
                results.append({"to": to, "ok": True, "error": ""})
            except Exception as e:  # keep going, report per email
                results.append({"to": to, "ok": False, "error": str(e)[:200]})
            if on_progress:
                on_progress(i + 1, len(items))
    return results
