"""Gmail via app password: SMTP to send, IMAP to read the owner's replies.

Secrets come from the environment (GitHub Actions secrets). They are never printed."""
from __future__ import annotations

import email
import imaplib
import os
import re
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import make_msgid, parseaddr
from pathlib import Path

SMTP_HOST, SMTP_PORT = "smtp.gmail.com", 465
IMAP_HOST = "imap.gmail.com"


class MissingSecret(RuntimeError):
    pass


def require(*names: str) -> dict:
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise MissingSecret("missing GitHub Actions secret(s): " + ", ".join(missing))
    return {n: os.environ[n] for n in names}


def can_email() -> bool:
    return all(os.environ.get(n) for n in ("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL"))


def send(subject: str, html: str, text: str, inline: dict[str, str] | None = None,
         attachments: list[str] | None = None, outbox: Path | None = None) -> str:
    """Send to OWNER_EMAIL. If BB_MAIL_OUTBOX is set (dry run), write .eml there instead."""
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["Message-ID"] = make_msgid(domain="bouncebreakout.local")
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    html_part = msg.get_payload()[1]
    for cid, path in (inline or {}).items():
        data = Path(path).read_bytes()
        sub = "png" if path.endswith(".png") else "jpeg"
        html_part.add_related(data, maintype="image", subtype=sub, cid=f"<{cid}>")
    for path in attachments or []:
        msg.add_attachment(Path(path).read_bytes(), maintype="application", subtype="octet-stream",
                           filename=Path(path).name)
    box = outbox or (Path(os.environ["BB_MAIL_OUTBOX"]) if os.environ.get("BB_MAIL_OUTBOX") else None)
    if box is not None:
        box.mkdir(parents=True, exist_ok=True)
        msg["From"] = "studio@dry-run"
        msg["To"] = "owner@dry-run"
        name = re.sub(r"[^A-Za-z0-9]+", "_", subject)[:80] + ".eml"
        (box / name).write_bytes(bytes(msg))
        return str(box / name)
    s = require("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL")
    msg["From"] = f"Bounce Breakout Studio <{s['GMAIL_ADDRESS']}>"
    msg["To"] = s["OWNER_EMAIL"]
    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, context=ssl.create_default_context(), timeout=60) as smtp:
        smtp.login(s["GMAIL_ADDRESS"], s["GMAIL_APP_PASSWORD"])
        smtp.send_message(msg)
    return msg["Message-ID"]


def _body_text(msg) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and "attachment" not in str(part.get("Content-Disposition", "")):
                return part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", "replace")
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                html = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", "replace")
                return re.sub(r"<[^>]+>", "\n", html)
        return ""
    return msg.get_payload(decode=True).decode(msg.get_content_charset() or "utf-8", "replace")


def strip_quoted(text: str) -> str:
    """Keep only the new part of a reply."""
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(">"):
            continue
        if re.match(r"^On .+wrote:$", s) or s.startswith("-----Original Message") or re.match(r"^เมื่อ .+เขียนว่า", s):
            break
        if s.startswith("From:") and out:
            break
        out.append(line)
    return "\n".join(out)


def fetch_replies(batch_id: str, since_days: int = 3) -> list[dict]:
    """Replies from OWNER_EMAIL that mention batch_id (subject or body)."""
    s = require("GMAIL_ADDRESS", "GMAIL_APP_PASSWORD", "OWNER_EMAIL")
    owner = s["OWNER_EMAIL"].lower()
    since = (datetime.now(timezone.utc) - timedelta(days=since_days)).strftime("%d-%b-%Y")
    found = []
    with imaplib.IMAP4_SSL(IMAP_HOST, timeout=60) as im:
        im.login(s["GMAIL_ADDRESS"], s["GMAIL_APP_PASSWORD"])
        for box in ["INBOX"] + _junk_boxes(im):
            try:
                typ, _ = im.select(box, readonly=True)
            except imaplib.IMAP4.error:
                continue
            if typ != "OK":
                continue
            found.extend(_scan(im, since, owner, batch_id))
    return found


def _junk_boxes(im) -> list[str]:
    """Spam folder name(s); Gmail localizes them (e.g. [Gmail]/สแปม), so find them by the \\Junk flag."""
    try:
        typ, rows = im.list()
    except imaplib.IMAP4.error:
        return []
    out = []
    for row in rows or []:
        line = row.decode("utf-8", "replace") if isinstance(row, bytes) else str(row)
        if "\\Junk" in line:
            m = re.search(r'"([^"]+)"\s*$', line) or re.search(r"(\S+)\s*$", line)
            if m:
                out.append('"' + m.group(1) + '"')
    return out


def _scan(im, since: str, owner: str, batch_id: str) -> list[dict]:
    found = []
    typ, data = im.search(None, "SINCE", since, "FROM", f'"{owner}"')
    for num in (data[0].split() if data and data[0] else []):
        typ, msg_data = im.fetch(num, "(RFC822)")
        msg = email.message_from_bytes(msg_data[0][1])
        sender = parseaddr(msg.get("From", ""))[1].lower()
        if sender != owner:
            continue
        subject = str(email.header.make_header(email.header.decode_header(msg.get("Subject", ""))))
        body = _body_text(msg)
        if batch_id not in subject and batch_id not in body:
            continue
        found.append({"message_id": msg.get("Message-ID", f"num-{num.decode()}"), "date": msg.get("Date", ""),
                      "subject": subject, "text": strip_quoted(body)})
    return found


CMD_RE = re.compile(r"^\s*(APPROVE|REJECT|REGEN|อนุมัติ|ปฏิเสธ|ทำใหม่)(?![A-Za-z])(.*)$", re.IGNORECASE)
THAI_CMDS = {"อนุมัติ": "APPROVE", "ปฏิเสธ": "REJECT", "ทำใหม่": "REGEN"}


def parse_commands(text: str, n_videos: int) -> list[dict]:
    """APPROVE (all) · APPROVE 1 3 · REJECT 2 <reason> · REGEN 2"""
    cmds = []
    for line in text.splitlines():
        m = CMD_RE.match(line)
        if not m:
            continue
        verb, rest = THAI_CMDS.get(m.group(1), m.group(1).upper()), m.group(2).strip()
        if verb == "APPROVE":
            nums = [int(x) for x in re.findall(r"\b\d+\b", rest)]
            nums = nums or list(range(1, n_videos + 1))
            cmds.append({"cmd": "APPROVE", "numbers": [x for x in nums if 1 <= x <= n_videos]})
        else:
            mm = re.match(r"^(\d+(?:[\s,]+\d+)*)\s*(.*)$", rest)
            if not mm:
                continue
            nums = [int(x) for x in re.findall(r"\d+", mm.group(1))]
            cmds.append({"cmd": verb, "numbers": [x for x in nums if 1 <= x <= n_videos],
                         "reason": mm.group(2).strip()})
    return cmds
