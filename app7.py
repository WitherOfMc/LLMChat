"""
Fast streaming chat frontend for any OpenAI-compatible LLM API.

Install:
    pip install fastapi "uvicorn[standard]" httpx pypdf

Run:
    python app.py        then open http://127.0.0.1:8000

Settings:
  - THREE connection profiles (A, B and C), each with its own base URL, API key,
    model, temperature, system prompt, retry phrases and retry count.
  - The active profile is used for chat / test / preview / refine and is
    restored on reload (persisted in config.json).
  - A compact switcher in the header flips between them instantly.
  - A "System" toggle button (left of the A/B/C switcher) enables / disables the
    system prompt for all requests with one click, with a small popup notification.
    The state is persisted in config.json.

Optional env vars (first-run defaults / to relocate files):
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
    LLM_BASE_URL_B, LLM_API_KEY_B, LLM_MODEL_B,
    LLM_BASE_URL_C, LLM_API_KEY_C, LLM_MODEL_C,
    LLM_CONFIG (path to json file), LLM_CHATS_DIR, LLM_NOTEPAD, HOST, PORT

Temporary chat:
  - the "Temp" header button starts a chat that is never written to chats/, never
    listed or searched, and gets no automatic title. Leaving it (Temp, New, opening
    a chat) or reloading the page discards it. Text put in the greeting / tag boxes
    during a temporary chat is not remembered either.

Chat features:
  - GREETING STARTER (new chat screen): paste a character profile into a box and
    press one of four greeting buttons (introduces herself / teases {{user}} /
    pats {{user}}'s head / "you think of one"). Each button's instruction sits in its
    own editable box. The style line ("simpler language, 2 paragraphs ...") and the
    greeting example are attached automatically (and are editable too). There is also a
    "Generate all 4 at once" button. Everything is remembered in localStorage.
  - BRANCHING message tree: every message can have several versions (1/3 ‹ ›).
    Resend / Edit & resend on a user message creates a NEW version of that message
    and keeps the old version together with ALL the messages that followed it.
    Switching versions with ‹ › swaps the whole conversation below that message
    (bot replies, follow-ups, etc.) just like ChatGPT / Claude.
    Regenerate and Refine on assistant messages work the same way.
  - BEST OF N: the "Best of 6" button (next to Send) generates 6 replies one after
    another in a pop-up with live streaming cards. Choose your favorite (click or
    press 1-6, even while the rest are still generating), reject them all, stop early,
    or generate again. Optionally keep the other replies as alternate versions (‹ ›).
    The pop-up also has an optional INSTRUCTION box: type e.g. "make it shorter" or
    "more formal" and press "Generate again" (or Enter in the box) to get a new round
    of 6 replies that follow that extra instruction.
    The same "Best of 6" action is available on any assistant message.
  - edit, delete, copy, regenerate / resend any message
  - toggle hide/unhide per message (hidden messages remain in chat UI but are excluded from API requests)
  - Left-hand Table of Contents (TOC) to navigate quickly to the top of any message (including hidden ones)
  - live stats rail updates automatically when messages are hidden, unhidden, or switched to previous versions
  - "View request" shows the exact request that will be sent (API key masked)
  - role labels, timestamps and per-message timing/TPS stats
  - REFINE: edit an assistant message in place by streaming a diff, not a full
    regeneration. The model returns only <edit><old>…</old><new>…</new></edit>
    blocks; the bubble is patched live as each edit completes.
  - Code block copy buttons at both top-right and bottom-right of every code block.

ComfyUI character tags (new chat screen):
  - paste character text and get image tags (normal clothes, standing); the
    instruction and tag example are editable and remembered in localStorage

Live stats rail (always visible on the left):
  - generation speed, tokens sent (context size), tokens received
  - ETA: prompt-processing countdown, then remaining-generation estimate
  - learns averages from every completion (persisted in localStorage) and
    switches to real values when the API reports `usage` in the stream

Persistence features:
  - every conversation auto-saves to chats/<id>.json next to this script
    (inactive branches are stored inside the `tail` of each message version)
  - a left sidebar lists saved chats (hide it, or drag the divider to resize it and the index); click to open, rename inline, delete
  - search in the chat list covers the complete history of ALL chats (every message,
    every version and every inactive branch), with a snippet of the first match
  - the chat list is ordered by the last NEW message; opening, switching versions,
    hiding or renaming never changes the order
  - the last-opened chat is restored on reload (via localStorage)

Notepad:
  - sits in the empty space right of the chat; open / close with the "Notes" header button or Alt+N
  - auto-saves to notepad.json next to this script while you type, paste, cut
    or drop text (Ctrl/Cmd+S saves immediately)
  - five separate note pages (tabs 1-5 at the top of the notepad)
  - toolbar: bold, italic, underline, strikethrough, heading, highlight,
    bulleted list, numbered list and clear formatting

Attachments:
  - add images, PDFs and text files with the paperclip button, by pasting or by
    dropping them on the chat; images need a model that can see them, PDFs are
    sent as their text (pictures and scanned pages in them are not)

Organising:
  - every chat can have one folder and any number of tags ("Organize" on the chat),
    and the list can be filtered by both

Thinking:
  - the menu next to the message box sets it per profile: Auto sends nothing (the
    server decides; DeepSeek then thinks at high effort), Off sends
    {"thinking": {"type": "disabled"}}, Low / High / Max send "enabled" plus
    "reasoning_effort"
  - reasoning_content is shown in a fold-out box above the reply and saved with it;
    it is not sent back to the API

Pinned chats and titles:
  - "Pin" keeps a chat at the top of the list
  - after the first reply the model writes a short title (one extra request to the
    active profile); it can be switched off in Settings and never replaces a name
    you chose
  - the ✨ button on a saved chat names it on demand, from the first or last
    exchange, the whole chat and more; "Revert" brings back the previous name

Console window:
  - prints a line for every reply and takes commands (type help); see terminal.py

Continue:
  - "Continue" on a reply carries on where it stopped, as a new version

Observability:
  - in-app console drawer logs every request/stream/retry/save/error event
  - everything also goes to the browser devtools console with colors

Performance notes:
  - fully async (uvicorn + uvloop + httptools), one pooled keep-alive HTTP client
  - SSE chunks are forwarded as they arrive; the upstream request is cancelled the
    moment the browser disconnects or a retry is triggered
  - phrase validation only buffers the first few characters of a response, then
    streams the rest straight through
  - browser repaints at most once per animation frame, no frameworks
"""

import asyncio
import base64
import io
import json
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from pypdf import PdfReader
import terminal
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

# Data lives next to the script, or next to the .exe when packaged (PyInstaller
# unpacks the code into a temporary folder that is deleted on exit).
APP_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent

CONFIG_PATH = Path(os.getenv("LLM_CONFIG") or APP_DIR / "config.json")
CHATS_DIR = Path(os.getenv("LLM_CHATS_DIR") or APP_DIR / "chats")

NOTEPAD_PATH = Path(os.getenv("LLM_NOTEPAD") or APP_DIR / "notepad.json")

# Bundled into the .exe (see build.yml), so it is looked up beside the code.
ICON_PATH = Path(__file__).resolve().parent / "icon.ico"

CHAT_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


# ----------------------------------------------------------------------------
# Profiles
# ----------------------------------------------------------------------------
PROFILE_LETTERS = ("A", "B", "C")
PROFILE_FIELDS = ("base_url", "api_key", "model", "temperature", "system_prompt",
                  "trigger_phrases", "max_retries", "thinking", "reasoning_effort")


def _profile_defaults(suffix: str, *, fb_base: str, fb_key: str, fb_model: str) -> dict:
    env = lambda name, d: os.getenv(name + suffix, d)
    return {
        "base_url": env("LLM_BASE_URL", fb_base),
        "api_key": env("LLM_API_KEY", fb_key),
        "model": env("LLM_MODEL", fb_model),
        "temperature": None,
        "system_prompt": "",
        "trigger_phrases": "",
        "max_retries": 3,
        "thinking": None,       # None = send nothing, True / False = on / off
        "reasoning_effort": None,       # "low" / "high" / "max", only sent with thinking on
    }


DEFAULTS = {
    "active_profile": "A",
    "system_prompt_enabled": True,
    "auto_title": True,
    "confirm_delete": True,
    "profiles": {
        "A": _profile_defaults(
            "",
            fb_base="https://api.openai.com/v1",
            fb_key="",
            fb_model="gpt-4o-mini",
        ),
        "B": _profile_defaults(
            "_B",
            fb_base="http://localhost:8080/v1",
            fb_key="",
            fb_model="gpt-3.5-turbo",
        ),
        "C": _profile_defaults(
            "_C",
            fb_base="http://localhost:8081/v1",
            fb_key="",
            fb_model="gpt-3.5-turbo",
        ),
    },
}


# ----------------------------------------------------------------------------
# Config persistence
# ----------------------------------------------------------------------------
def load_config() -> dict:
    """Load config, migrating the old flat shape (v1) into profiles if needed."""
    cfg = {
        "active_profile": "A",
        "system_prompt_enabled": True,
        "auto_title": True,
        "confirm_delete": True,
        "profiles": {letter: dict(DEFAULTS["profiles"][letter]) for letter in PROFILE_LETTERS},
    }
    try:
        data = json.loads(CONFIG_PATH.read_text("utf-8"))
    except (OSError, ValueError):
        return cfg
    if not isinstance(data, dict):
        return cfg

    # v2 shape
    if "profiles" in data and isinstance(data["profiles"], dict):
        for letter in PROFILE_LETTERS:
            src = data["profiles"].get(letter) or {}
            if isinstance(src, dict):
                for k in PROFILE_FIELDS:
                    if k in src:
                        cfg["profiles"][letter][k] = src[k]
        ap = str(data.get("active_profile") or "A").upper()
        if ap not in PROFILE_LETTERS:
            ap = "A"
        cfg["active_profile"] = ap
        if "system_prompt_enabled" in data:
            cfg["system_prompt_enabled"] = bool(data["system_prompt_enabled"])
        cfg["auto_title"] = bool(data.get("auto_title", True))
        cfg["confirm_delete"] = bool(data.get("confirm_delete", True))
        return cfg

    flat_keys = set(PROFILE_FIELDS)
    if any(k in data for k in flat_keys):
        for k in PROFILE_FIELDS:
            if k in data:
                cfg["profiles"]["A"][k] = data[k]
        for k in ("base_url", "api_key", "model"):
            if k in data:
                cfg["profiles"]["B"][k] = data[k]
    return cfg


def save_config(cfg: dict) -> None:
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2), "utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, CONFIG_PATH)


def sanitize_profile(body: dict, cur: dict) -> dict:
    new = dict(cur)
    if "base_url" in body:
        new["base_url"] = str(body["base_url"]).strip().rstrip("/") or cur["base_url"]
    if body.get("clear_api_key"):
        new["api_key"] = ""
    elif body.get("api_key"):
        new["api_key"] = str(body["api_key"]).strip()
    if "model" in body:
        new["model"] = str(body["model"]).strip() or cur["model"]
    if "temperature" in body:
        t = body["temperature"]
        try:
            new["temperature"] = None if t in (None, "") else max(0.0, min(2.0, float(t)))
        except (TypeError, ValueError):
            new["temperature"] = None
    if "thinking" in body:
        t = str(body["thinking"]).lower()
        new["thinking"] = True if t == "true" else False if t == "false" else None
    if "reasoning_effort" in body:
        e = body["reasoning_effort"]
        new["reasoning_effort"] = e if e in ("low", "high", "max") else None
    if "system_prompt" in body:
        new["system_prompt"] = str(body["system_prompt"])
    if "trigger_phrases" in body:
        new["trigger_phrases"] = str(body["trigger_phrases"])
    if "max_retries" in body:
        try:
            new["max_retries"] = max(0, min(20, int(body["max_retries"])))
        except (TypeError, ValueError):
            new["max_retries"] = cur["max_retries"]
    return new


def sanitize_config(body: dict, cur: dict) -> dict:
    new = {
        "active_profile": cur["active_profile"],
        "system_prompt_enabled": bool(cur.get("system_prompt_enabled", True)),
        "auto_title": bool(cur.get("auto_title", True)),
        "confirm_delete": bool(cur.get("confirm_delete", True)),
        "profiles": {k: dict(v) for k, v in cur["profiles"].items()},
    }
    if "active_profile" in body:
        ap = str(body["active_profile"] or "").upper()
        if ap in PROFILE_LETTERS:
            new["active_profile"] = ap
    if "system_prompt_enabled" in body:
        new["system_prompt_enabled"] = bool(body["system_prompt_enabled"])
    if "auto_title" in body:
        new["auto_title"] = bool(body["auto_title"])
    if "confirm_delete" in body:
        new["confirm_delete"] = bool(body["confirm_delete"])
    target = str(body.get("profile") or new["active_profile"]).upper()
    if target not in PROFILE_LETTERS:
        target = new["active_profile"]
    fields = body.get("fields") if isinstance(body.get("fields"), dict) else body
    new["profiles"][target] = sanitize_profile(fields, new["profiles"][target])
    return new


def key_hint(key: str) -> str:
    if not key:
        return ""
    return "••••" + key[-4:] if len(key) > 8 else "••••"


def public_profile(p: dict) -> dict:
    key = p.get("api_key") or ""
    out = {k: v for k, v in p.items() if k != "api_key"}
    out["api_key_set"] = bool(key)
    out["api_key_hint"] = key_hint(key)
    return out


def public_view(cfg: dict) -> dict:
    return {
        "active_profile": cfg["active_profile"],
        "system_prompt_enabled": bool(cfg.get("system_prompt_enabled", True)),
        "profiles": {k: public_profile(v) for k, v in cfg["profiles"].items()},
        "auto_title": bool(cfg.get("auto_title", True)),
        "confirm_delete": bool(cfg.get("confirm_delete", True)),
        "config_exists": CONFIG_PATH.exists(),
    }


def active(cfg: dict) -> dict:
    return cfg["profiles"][cfg["active_profile"]]


def sys_enabled(cfg: dict) -> bool:
    return bool(cfg.get("system_prompt_enabled", True))


def make_headers(key: str) -> dict:
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def extract_content(m: dict) -> str:
    if "content" in m and isinstance(m["content"], str):
        return m["content"]
    versions = m.get("versions")
    if isinstance(versions, list) and len(versions) > 0:
        idx = int(m.get("active_version") or 0)
        idx = max(0, min(len(versions) - 1, idx))
        v = versions[idx]
        if isinstance(v, dict):
            return str(v.get("content") or "")
        elif isinstance(v, str):
            return v
    return ""


def extract_attachments(m: dict) -> list:
    """Attachments of a message: on the message itself or on its active version."""
    atts = m.get("attachments")
    versions = m.get("versions")
    if atts is None and isinstance(versions, list) and versions:
        idx = int(m.get("active_version") or 0)
        v = versions[max(0, min(len(versions) - 1, idx))]
        if isinstance(v, dict):
            atts = v.get("attachments")
    if not isinstance(atts, list):
        return []
    return [a for a in atts if isinstance(a, dict) and isinstance(a.get("data"), str) and a["data"]]


MAX_PDF_CHARS = 500_000


@lru_cache(maxsize=16)
def pdf_text(data_url: str) -> str:
    """The text of a PDF given as a base64 data URL. Raises ValueError with a
    message for the user if there is nothing that can be sent."""
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("is password protected")
        pages, size = [], 0
        for page in reader.pages:
            pages.append((page.extract_text() or "").strip())
            size += len(pages[-1])
            if size > MAX_PDF_CHARS:
                raise ValueError("has too much text to send")
    except ValueError as e:
        if str(e).startswith(("is ", "has ")):
            raise
        raise ValueError("is not a readable PDF") from e
    except Exception as e:  # pypdf raises many types for damaged files
        raise ValueError("is not a readable PDF") from e
    if not any(pages):
        raise ValueError("has no text (it may be a scan), attach screenshots of the pages instead")
    text = "\n\n".join(f"[Page {n}]\n{t}" for n, t in enumerate(pages, 1) if t)
    # lone surrogates from odd fonts cannot be sent or saved
    return text.encode("utf-8", "replace").decode("utf-8")


def wire_content(m: dict):
    """What the API gets for one message: a string, or a list of parts if it has
    images. Text files and PDFs are pasted into the text, so any model can read them."""
    text = extract_content(m)
    if m.get("role") != "user":
        return text
    texts = [text] if text else []
    parts = []
    for a in extract_attachments(m):
        kind, data = a.get("kind"), a["data"]
        name = str(a.get("name") or "file")
        if kind == "pdf" and data.startswith("data:application/pdf"):
            # saved by an earlier version, which kept the file itself
            try:
                data = pdf_text(data)
            except ValueError as e:
                data = f"(This PDF could not be included: it {e}.)"
        if kind in ("text", "pdf"):
            texts.append(f'<file name="{name}">\n{data}\n</file>')
        elif kind == "image" and data.startswith("data:image/"):
            parts.append({"type": "image_url", "image_url": {"url": data}})
    joined = "\n\n".join(texts)
    if not parts:
        return joined
    return ([{"type": "text", "text": joined}] if joined else []) + parts


def shorten_data_urls(value):
    """Keep the request preview readable: cut long base64 data."""
    if isinstance(value, dict):
        return {k: shorten_data_urls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shorten_data_urls(v) for v in value]
    if isinstance(value, str) and value.startswith("data:") and len(value) > 80:
        return f"{value[:40]}… ({len(value) // 1024} KB of base64)"
    return value


def thinking_param(value, effort=None) -> dict:
    if value is None:
        return {}
    out = {"thinking": {"type": "enabled" if value else "disabled"}}
    if value and effort:
        out["reasoning_effort"] = effort
    return out


def build_payload(p: dict, messages, use_system: bool = True) -> dict:
    msgs = []
    for m in messages if isinstance(messages, list) else []:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant", "system"):
            content = wire_content(m)
            if content and not m.get("hidden", False):
                msgs.append({"role": m["role"], "content": content})
    if use_system and p["system_prompt"].strip():
        msgs.insert(0, {"role": "system", "content": p["system_prompt"]})
    payload = {"model": p["model"], "messages": msgs}
    if p["temperature"] is not None:
        payload["temperature"] = p["temperature"]
    payload.update(thinking_param(p.get("thinking"), p.get("reasoning_effort")))
    payload["stream"] = True
    return payload


# ----------------------------------------------------------------------------
# Chat persistence helpers
# ----------------------------------------------------------------------------
def valid_id(cid: str) -> bool:
    return bool(cid) and bool(CHAT_ID_RE.match(cid))


def ensure_chats_dir() -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)


def chat_path(cid: str) -> Path:
    return CHATS_DIR / f"{cid}.json"


def read_chat(cid: str) -> dict:
    p = chat_path(cid)
    data = json.loads(p.read_text("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("chat file is not an object")
    return data


def write_chat(cid: str, data: dict) -> None:
    ensure_chats_dir()
    p = chat_path(cid)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), "utf-8")
    os.replace(tmp, p)


def title_history(data: dict) -> list:
    old = data.get("title_history")
    return [str(t) for t in old if t][-20:] if isinstance(old, list) else []


def retitle(data: dict, title: str) -> None:
    """Set a new title, keeping the old one so it can be brought back."""
    old = str(data.get("title") or "")
    if old and old != title:
        data["title_history"] = (title_history(data) + [old])[-20:]
    data["title"] = title


def clean_folder(raw) -> str:
    return " ".join(str(raw or "").split())[:60]


def clean_tags(raw) -> list:
    tags, seen = [], set()
    for t in raw if isinstance(raw, list) else []:
        t = " ".join(str(t).split()).lstrip("#").strip()[:40]
        if t and t.lower() not in seen:
            seen.add(t.lower())
            tags.append(t)
    return tags[:20]


def count_message_versions(messages) -> int:
    """Count every message version in a chat, including inactive branches (tails).

    This number only grows when a genuinely new message / version is added
    (send, reply, regenerate, edit & resend, refine ...). Opening a chat,
    switching versions, hiding, renaming or deleting never increases it.
    """
    total = 0
    if not isinstance(messages, list):
        return 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        versions = m.get("versions")
        if isinstance(versions, list) and versions:
            for v in versions:
                total += 1
                if isinstance(v, dict) and isinstance(v.get("tail"), list):
                    total += count_message_versions(v["tail"])
        else:
            total += 1
    return total


def iter_chat_texts(messages):
    """Yield every piece of text in a chat: all versions and all inactive branches."""
    if not isinstance(messages, list):
        return
    for m in messages:
        if not isinstance(m, dict):
            continue
        versions = m.get("versions")
        if isinstance(versions, list) and versions:
            for v in versions:
                if isinstance(v, dict):
                    yield str(v.get("content") or "")
                    for a in v.get("attachments") or []:
                        if isinstance(a, dict):
                            yield str(a.get("name") or "")
                    if isinstance(v.get("tail"), list):
                        yield from iter_chat_texts(v["tail"])
                else:
                    yield str(v or "")
        else:
            yield str(m.get("content") or "")


# ----------------------------------------------------------------------------
# Notepad persistence
# ----------------------------------------------------------------------------
NOTE_PAGES = 5


def clean_pages(raw) -> list:
    """Always exactly NOTE_PAGES pages of {"text", "html"}."""
    pages = []
    for page in raw[:NOTE_PAGES]:
        if not isinstance(page, dict) or not isinstance(page.get("text"), str):
            raise ValueError("notepad page has an unexpected format")
        html = page.get("html")
        pages.append({"text": page["text"], "html": html if isinstance(html, str) else None})
    return pages + [{"text": "", "html": None} for _ in range(NOTE_PAGES - len(pages))]


def read_notepad() -> dict:
    try:
        data = json.loads(NOTEPAD_PATH.read_text("utf-8"))
    except FileNotFoundError:
        return {"pages": clean_pages([])}
    if not isinstance(data, dict):
        raise ValueError("notepad file has an unexpected format")
    # an older single-note file becomes page 1
    return {"pages": clean_pages(data["pages"] if isinstance(data.get("pages"), list) else [data])}


def write_notepad(pages: list) -> None:
    NOTEPAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = NOTEPAD_PATH.with_name(NOTEPAD_PATH.name + ".tmp")
    data = {"pages": pages, "updated_at": int(time.time())}
    tmp.write_text(json.dumps(data, indent=2), "utf-8")
    os.replace(tmp, NOTEPAD_PATH)


# ----------------------------------------------------------------------------
# Retry / validation helpers
# ----------------------------------------------------------------------------
def parse_phrases(raw: str) -> list:
    parts = raw.replace("\r", "\n").replace(",", "\n").split("\n")
    return [p.strip().lower() for p in parts if p.strip()]


def check_start(text: str, phrases: list, final: bool):
    t = text.lstrip().lower()
    for p in phrases:
        if t.startswith(p):
            return "match", p
    if final:
        return "ok", None
    if not t:
        return "wait", None
    for p in phrases:
        if p.startswith(t):
            return "wait", None
    return "ok", None


def delta_text(data: str) -> str:
    try:
        j = json.loads(data)
        return j["choices"][0]["delta"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return ""


def has_reasoning(data: str) -> bool:
    try:
        d = json.loads(data)["choices"][0]["delta"]
        return bool(d.get("reasoning_content") or d.get("reasoning")) and not d.get("content")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False


async def logged(stream, kind: str, cfg: dict):
    """Pass a reply stream through and tell the console how it went."""
    profile = cfg["active_profile"]
    model = cfg["profiles"][profile]["model"]
    t0, chars, error, finished = time.perf_counter(), 0, "", False
    try:
        async for chunk in stream:
            if chunk.startswith("data:"):
                data = chunk[5:].strip()
                if '"error"' in data or '"retry"' in data:
                    try:
                        event = json.loads(data)
                        if event.get("error"):
                            e = event["error"]
                            error = str(e.get("message", e) if isinstance(e, dict) else e)
                        elif event.get("retry"):
                            chars = 0
                    except (ValueError, AttributeError):
                        pass
                chars += len(delta_text(data))
            yield chunk
        finished = True
    finally:
        terminal.record(kind, profile, model, time.perf_counter() - t0, chars,
                        error=" ".join(error.split()), stopped=not finished)


def err_message(r: httpx.Response) -> str:
    try:
        j = r.json()
        e = j.get("error", j) if isinstance(j, dict) else j
        if isinstance(e, dict):
            return str(e.get("message") or json.dumps(e))[:300]
        return str(e)[:300]
    except Exception:
        return r.text[:300]


def sse(obj: dict) -> str:
    return "data: " + json.dumps(obj) + "\n\n"


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.cfg = load_config()
    app.state.lock = asyncio.Lock()
    app.state.client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0),
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )
    try:
        ensure_chats_dir()
    except OSError:
        pass
    yield
    await app.state.client.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML


@app.get("/favicon.ico")
async def favicon():
    if not ICON_PATH.is_file():
        return Response(status_code=404)
    return FileResponse(ICON_PATH, media_type="image/x-icon")


@app.get("/api/config")
async def get_config(request: Request):
    return JSONResponse(public_view(request.app.state.cfg))


@app.put("/api/config")
async def put_config(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
    async with request.app.state.lock:
        new = sanitize_config(body, request.app.state.cfg)
        try:
            await asyncio.to_thread(save_config, new)
        except OSError as e:
            return JSONResponse({"error": f"Could not write {CONFIG_PATH}: {e}"}, status_code=500)
        request.app.state.cfg = new
    return JSONResponse(public_view(new))


@app.post("/api/test")
async def test_connection(request: Request):
    body = await request.json()
    cfg = request.app.state.cfg
    prof = str(body.get("profile") or cfg["active_profile"]).upper()
    if prof not in PROFILE_LETTERS:
        prof = cfg["active_profile"]
    saved = cfg["profiles"][prof]

    base = (str(body.get("base_url") or "").strip().rstrip("/")) or saved["base_url"]
    key = (str(body.get("api_key") or "").strip()) or saved["api_key"]
    model = (str(body.get("model") or "").strip()) or saved["model"]
    t0 = time.perf_counter()
    try:
        r = await request.app.state.client.post(
            base + "/chat/completions",
            headers=make_headers(key),
            json={"model": model, "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
                  **thinking_param(saved.get("thinking"), saved.get("reasoning_effort"))},
            timeout=30.0,
        )
    except httpx.HTTPError as e:
        return JSONResponse({"ok": False, "message": f"Connection failed: {e!r}", "profile": prof})
    ms = int((time.perf_counter() - t0) * 1000)
    if r.status_code < 400:
        return JSONResponse({"ok": True, "latency_ms": ms, "message": f"Connected · {ms} ms", "profile": prof})
    hint = " (check your API key)" if r.status_code in (401, 403) else ""
    return JSONResponse({"ok": False, "latency_ms": ms, "message": f"HTTP {r.status_code}{hint}: {err_message(r)}", "profile": prof})


@app.post("/api/preview")
async def preview(request: Request):
    body = await request.json()
    cfg = request.app.state.cfg
    prof = cfg["active_profile"]
    p = cfg["profiles"][prof]
    use_sys = sys_enabled(cfg)
    headers = {"Content-Type": "application/json"}
    if p["api_key"]:
        headers["Authorization"] = "Bearer " + key_hint(p["api_key"])
    return JSONResponse(
        {
            "profile": prof,
            "system_prompt_enabled": use_sys,
            "method": "POST",
            "url": p["base_url"] + "/chat/completions",
            "headers": headers,
            "body": shorten_data_urls(build_payload(p, body.get("messages", []), use_sys)),
            "retry": {
                "trigger_phrases": parse_phrases(p["trigger_phrases"]),
                "max_retries": int(p["max_retries"]),
            },
        }
    )


def clean_title(raw: str) -> str:
    raw = re.sub(r"<think>.*?(</think>|$)", "", raw, flags=re.S)
    line = next((x for x in raw.splitlines() if x.strip()), "")
    line = re.sub(r"^\W*title\s*:", "", line.strip(), flags=re.I)
    line = " ".join(line.split()).strip(" \"'`*#“”‘’").rstrip(".")
    return line[:60]


TITLE_PROMPT = "Write a title of at most 6 words for the conversation below, in its language."
TITLE_STYLES = {
    # style: (which messages to read, instruction)
    "first": (lambda m: m[:2], TITLE_PROMPT),
    "last": (lambda m: m[-2:], TITLE_PROMPT),
    "all": (lambda m: m, "Write a title of at most 6 words that sums up the whole conversation below, in its language."),
    "mine": (lambda m: [x for x in m if x[0] == "user"],
             "Write a title of at most 6 words for what the user asked for below, in their language."),
    "recent": (lambda m: m[-6:], "Write a title of at most 6 words for what the conversation below is about now, in its language."),
    "short": (lambda m: m, "Write a title of 2 or 3 words for the conversation below, in its language."),
    "emoji": (lambda m: m, "Write a title of at most 5 words for the conversation below, in its language, "
                           "starting with one fitting emoji."),
    "funny": (lambda m: m, "Write a playful, funny title of at most 7 words for the conversation below, in its language."),
}


def title_excerpt(messages: list, budget: int = 12000) -> str:
    """The chosen messages as text, cut down so long chats stay a cheap request."""
    if not messages:
        return ""
    if len(messages) > 40:          # keep the start and the newest part
        messages = messages[:10] + messages[-30:]
    limit = min(1500, budget // len(messages))
    return "\n\n".join(f"{role.upper()}: {text[:limit]}" for role, text in messages)


@app.post("/api/title")
async def make_title(request: Request):
    """Ask the active model for a short name for a new chat."""
    body = await request.json()
    cfg = request.app.state.cfg
    p = cfg["profiles"][cfg["active_profile"]]
    pick, instruction = TITLE_STYLES.get(str(body.get("style")), TITLE_STYLES["first"])
    messages = []
    for m in body.get("messages") or []:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            text = extract_content(m) or " ".join(str(a.get("name") or "") for a in extract_attachments(m))
            messages.append((m["role"], text))
    excerpt = title_excerpt(pick(messages))
    if not excerpt:
        return JSONResponse({"title": ""})
    payload = {
        "model": p["model"],
        "stream": False,
        "messages": [{"role": "user", "content":
                      f"{instruction} Reply with the title only, without quotes.\n\n{excerpt}"}],
    }
    # A title needs no thinking; servers that reject the setting get a second try without it.
    for extra in (thinking_param(False), {}):
        try:
            r = await request.app.state.client.post(
                p["base_url"] + "/chat/completions", headers=make_headers(p["api_key"]),
                json={**payload, **extra}, timeout=60.0)
        except httpx.HTTPError as e:
            return JSONResponse({"error": f"Connection error: {e!r}"}, status_code=502)
        if r.status_code not in (400, 422):
            break
    if r.status_code >= 400:
        return JSONResponse({"error": f"HTTP {r.status_code}: {err_message(r)}"}, status_code=502)
    try:
        title = clean_title(r.json()["choices"][0]["message"]["content"] or "")
    except (ValueError, KeyError, IndexError, TypeError):
        return JSONResponse({"error": "Unexpected reply to the title request"}, status_code=502)
    return JSONResponse({"title": title})


@app.post("/api/refine")
async def refine(request: Request):
    body = await request.json()
    cfg = request.app.state.cfg
    p = cfg["profiles"][cfg["active_profile"]]
    use_sys = sys_enabled(cfg)
    client: httpx.AsyncClient = request.app.state.client

    original = str(body.get("original") or "")
    instruction = str(body.get("instruction") or "").strip()
    history = body.get("history") or []
    if not original or not instruction:
        return JSONResponse({"error": "original and instruction required"}, status_code=400)

    edit_system = (
        "You are a precise text editor. The user will give you an ORIGINAL text and "
        "an INSTRUCTION. Apply the INSTRUCTION to the ORIGINAL and output ONLY the "
        "changes, in this exact format, with no explanation, no markdown, no fences:\n"
        "<edit><old>EXACT text from ORIGINAL to replace</old><new>REPLACEMENT</new></edit>\n"
        "Rules:\n"
        "- The text inside <old> must appear verbatim in ORIGINAL (same whitespace).\n"
        "- Keep <old> as short as possible while still unique in ORIGINAL.\n"
        "- Use multiple <edit> blocks for multiple changes.\n"
        "- If no change is needed, output exactly: <edit><old></old><new></new></edit>\n"
        "- Output nothing else."
    )

    msgs = []
    if use_sys and p["system_prompt"].strip():
        msgs.append({"role": "system", "content": p["system_prompt"]})
    msgs.append({"role": "system", "content": edit_system})

    for m in history if isinstance(history, list) else []:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            content = wire_content(m)
            if content and not m.get("hidden", False):
                msgs.append({"role": m["role"], "content": content})

    msgs.append({
        "role": "user",
        "content": f'ORIGINAL:\n"""\n{original}\n"""\n\nINSTRUCTION: {instruction}',
    })

    payload = {"model": p["model"], "messages": msgs, "stream": True, **thinking_param(p.get("thinking"), p.get("reasoning_effort"))}
    if p["temperature"] is not None:
        payload["temperature"] = p["temperature"]

    url = p["base_url"] + "/chat/completions"
    headers = make_headers(p["api_key"])

    async def gen():
        try:
            async with client.stream("POST", url, headers=headers, json=payload) as r:
                if r.status_code >= 400:
                    text = (await r.aread()).decode(errors="replace")
                    yield sse({"error": f"HTTP {r.status_code}: {text[:600]}"})
                    return
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    yield line + "\n\n"
        except httpx.HTTPError as e:
            yield sse({"error": f"Connection error: {e!r}"})

    return StreamingResponse(
        logged(gen(), "refine", cfg),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ----------------------------------------------------------------------------
# Chat persistence endpoints
# ----------------------------------------------------------------------------
def chat_preview(messages) -> str:
    """Short plain-text excerpt of the most recent message, for the chat list."""
    for m in reversed(messages if isinstance(messages, list) else []):
        if not isinstance(m, dict):
            continue
        text = " ".join(re.sub(r"[*#`]+", "", extract_content(m)[:600]).split())
        if not text:
            text = " ".join("📎 " + str(a.get("name") or "file") for a in extract_attachments(m))
        if text:
            who = "You: " if m.get("role") == "user" else "AI: "
            return who + text[:140] + ("…" if len(text) > 140 else "")
    return ""


@app.get("/api/chats")
async def list_chats():
    try:
        ensure_chats_dir()
    except OSError as e:
        return JSONResponse({"error": f"Could not create {CHATS_DIR}: {e}"}, status_code=500)
    items = []
    for f in CHATS_DIR.glob("*.json"):
        if not valid_id(f.stem):
            continue
        try:
            data = json.loads(f.read_text("utf-8"))
            if not isinstance(data, dict):
                continue
            items.append(
                {
                    "id": f.stem,
                    "title": str(data.get("title") or "Untitled"),
                    "updated_at": int(data.get("updated_at") or 0),
                    "created_at": int(data.get("created_at") or 0),
                    "message_count": len(data.get("messages") or []),
                    "preview": chat_preview(data.get("messages")),
                    "folder": clean_folder(data.get("folder")),
                    "tags": clean_tags(data.get("tags")),
                    "pinned": bool(data.get("pinned")),
                    "previous_title": (title_history(data) or [""])[-1],
                }
            )
        except (OSError, ValueError, TypeError):
            continue
    items.sort(key=lambda x: (x["pinned"], x["updated_at"]), reverse=True)
    return JSONResponse(items)


@app.get("/api/chats/search")
async def search_chats(q: str = ""):
    """Full-text search across the complete history of every saved chat."""
    q = (q or "").strip().lower()
    if not q:
        return JSONResponse([])
    try:
        ensure_chats_dir()
    except OSError as e:
        return JSONResponse({"error": f"Could not create {CHATS_DIR}: {e}"}, status_code=500)
    results = []
    for f in CHATS_DIR.glob("*.json"):
        if not valid_id(f.stem):
            continue
        try:
            data = json.loads(f.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        title = str(data.get("title") or "Untitled")
        labels = [clean_folder(data.get("folder")), *clean_tags(data.get("tags"))]
        title_hit = any(q in x.lower() for x in [title, *labels])
        snippet = ""
        hits = 0
        for text in iter_chat_texts(data.get("messages")):
            low = text.lower()
            pos = low.find(q)
            if pos < 0:
                continue
            hits += 1
            if not snippet:
                a = max(0, pos - 40)
                b = min(len(text), pos + len(q) + 80)
                snippet = ("…" if a > 0 else "") + text[a:b].replace("\n", " ") + ("…" if b < len(text) else "")
        if title_hit or hits:
            results.append({"id": f.stem, "snippet": snippet, "hits": hits, "title_hit": title_hit})
    return JSONResponse(results)


@app.get("/api/chats/{cid}")
async def get_chat(cid: str):
    if not valid_id(cid):
        return JSONResponse({"error": "Invalid chat id"}, status_code=400)
    try:
        data = read_chat(cid)
    except FileNotFoundError:
        return JSONResponse({"error": "Not found"}, status_code=404)
    except (OSError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    data.setdefault("id", cid)
    return JSONResponse(data)


@app.put("/api/chats/{cid}")
async def put_chat(cid: str, request: Request):
    if not valid_id(cid):
        return JSONResponse({"error": "Invalid chat id"}, status_code=400)
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "Expected a JSON object"}, status_code=400)

    title = str(body.get("title") or "Untitled").strip()[:200] or "Untitled"
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list):
        return JSONResponse({"error": "messages must be a list"}, status_code=400)

    clean = []
    for m in raw_msgs:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
            versions = m.get("versions")
            msg_obj = {"role": m["role"]}
            if isinstance(versions, list) and len(versions) > 0:
                # versions may carry an inactive branch in version["tail"]; pass through untouched
                msg_obj["versions"] = versions
                try:
                    msg_obj["active_version"] = int(m.get("active_version") or 0)
                except (TypeError, ValueError):
                    msg_obj["active_version"] = 0
            else:
                msg_obj["content"] = str(m.get("content") or "")
                if isinstance(m.get("attachments"), list):
                    msg_obj["attachments"] = m["attachments"]
            if bool(m.get("hidden")):
                msg_obj["hidden"] = True
            clean.append(msg_obj)

    now = int(time.time())
    created = now
    updated = now
    folder, tags, pinned = "", [], False
    names = {}
    try:
        old = read_chat(cid)
        folder, tags = clean_folder(old.get("folder")), clean_tags(old.get("tags"))
        pinned = bool(old.get("pinned"))
        names = {"title": old.get("title"), "title_history": title_history(old)}
        try:
            created = int(old.get("created_at") or now)
        except (TypeError, ValueError):
            pass
        # Keep the old timestamp unless a NEW message / version was added.
        # (opening, switching versions, hiding, renaming, deleting don't count)
        try:
            old_updated = int(old.get("updated_at") or created)
        except (TypeError, ValueError):
            old_updated = created
        if count_message_versions(clean) > count_message_versions(old.get("messages")):
            updated = now
        else:
            updated = old_updated
    except (FileNotFoundError, OSError, ValueError):
        pass

    now = updated
    retitle(names, title)
    data = {
        "id": cid,
        "title": title,
        "title_history": title_history(names),
        "created_at": created,
        "updated_at": updated,
        "folder": clean_folder(body["folder"]) if "folder" in body else folder,
        "tags": clean_tags(body["tags"]) if "tags" in body else tags,
        "pinned": bool(body["pinned"]) if "pinned" in body else pinned,
        "messages": clean,
    }
    try:
        write_chat(cid, data)
    except OSError as e:
        return JSONResponse({"error": f"Could not write chat: {e}"}, status_code=500)
    return JSONResponse(
        {"id": cid, "title": title, "created_at": created, "updated_at": now, "message_count": len(clean)}
    )


@app.patch("/api/chats/{cid}")
async def organize_chat(cid: str, request: Request):
    """Change folder / tags / pin / title of a chat, leaving its messages alone."""
    if not valid_id(cid):
        return JSONResponse({"error": "Invalid chat id"}, status_code=400)
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "Expected a JSON object"}, status_code=400)
    try:
        data = read_chat(cid)
        if "folder" in body:
            data["folder"] = clean_folder(body["folder"])
        if "tags" in body:
            data["tags"] = clean_tags(body["tags"])
        if "pinned" in body:
            data["pinned"] = bool(body["pinned"])
        # "if_title" keeps an automatic title from replacing one the user chose meanwhile
        title = str(body.get("title") or "").strip()[:200]
        if title and ("if_title" not in body
                      or (body["if_title"] == data.get("title") and not title_history(data))):
            retitle(data, title)
        if body.get("revert_title"):
            names = title_history(data)
            if names:
                data["title"] = names.pop()
                data["title_history"] = names
        write_chat(cid, data)
    except FileNotFoundError:
        return JSONResponse({"error": "Not found"}, status_code=404)
    except (OSError, ValueError) as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    return JSONResponse({"ok": True, "title": data.get("title")})


@app.delete("/api/chats/{cid}")
async def delete_chat(cid: str):
    if not valid_id(cid):
        return JSONResponse({"error": "Invalid chat id"}, status_code=400)
    p = chat_path(cid)
    try:
        p.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    return JSONResponse({"ok": True})


# ----------------------------------------------------------------------------
# Notepad endpoints
# ----------------------------------------------------------------------------
@app.get("/api/notepad")
async def get_notepad():
    try:
        return JSONResponse(read_notepad())
    except (OSError, ValueError) as e:
        return JSONResponse({"error": f"Could not read {NOTEPAD_PATH}: {e}"}, status_code=500)


@app.put("/api/notepad")
async def put_notepad(request: Request):
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    if not isinstance(body, dict) or not isinstance(body.get("pages"), list) or len(body["pages"]) != NOTE_PAGES:
        return JSONResponse({"error": f"Expected {NOTE_PAGES} pages"}, status_code=400)
    try:
        pages = clean_pages(body["pages"])
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    async with request.app.state.lock:
        try:
            await asyncio.to_thread(write_notepad, pages)
        except (OSError, UnicodeError) as e:
            return JSONResponse({"error": f"Could not write notepad: {e}"}, status_code=500)
    return JSONResponse({"ok": True})


@app.post("/api/pdf")
async def read_pdf(request: Request):
    body = await request.json()
    data = str(body.get("data") or "") if isinstance(body, dict) else ""
    try:
        return JSONResponse({"text": await asyncio.to_thread(pdf_text, data)})
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    cfg = request.app.state.cfg
    p = cfg["profiles"][cfg["active_profile"]]
    client: httpx.AsyncClient = request.app.state.client

    payload = build_payload(p, body.get("messages", []), sys_enabled(cfg))
    url = p["base_url"] + "/chat/completions"
    headers = make_headers(p["api_key"])
    phrases = parse_phrases(p["trigger_phrases"])
    max_retries = int(p["max_retries"])

    async def gen():
        attempt = 0
        while True:
            validate = bool(phrases) and attempt < max_retries
            matched = None
            try:
                async with client.stream("POST", url, headers=headers, json=payload) as r:
                    if r.status_code >= 400:
                        text = (await r.aread()).decode(errors="replace")
                        yield sse({"error": f"HTTP {r.status_code}: {text[:600]}"})
                        return
                    held, text, deciding = [], "", validate
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        if not deciding:
                            yield line + "\n\n"
                            continue
                        data = line[5:].strip()
                        if not text and has_reasoning(data):
                            yield line + "\n\n"
                            continue
                        held.append(line)
                        final = data == "[DONE]"
                        if not final:
                            text += delta_text(data)
                        state, phrase = check_start(text, phrases, final)
                        if state == "match":
                            matched = phrase
                            break
                        if state == "ok":
                            deciding = False
                            for h in held:
                                yield h + "\n\n"
                            held.clear()
                    if matched is None:
                        for h in held:
                            yield h + "\n\n"
                        return
            except httpx.HTTPError as e:
                yield sse({"error": f"Connection error: {e!r}"})
                return

            attempt += 1
            yield sse({"retry": {"attempt": attempt, "max": max_retries, "phrase": matched}})

    return StreamingResponse(
        logged(gen(), "reply", cfg),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ----------------------------------------------------------------------------
# Frontend
# ----------------------------------------------------------------------------
HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Chat</title>
<link rel="icon" href="/favicon.ico" type="image/x-icon">
<style>
  :root{
    --bg:#fff;--fg:#1c1c1e;--fg-soft:#374151;--muted:#6b7280;--muted-soft:#9ca3af;
    --card:#f3f4f6;--card-2:#eceef2;--user:#2563eb;--user-soft:#3b82f6;
    --border:#e5e7eb;--border-strong:#d1d5db;--code:#0f172a;--ok:#16a34a;--err:#dc2626;
    --warn:#d97706;--accent:#7c3aed;--accent-soft:#a78bfa;
    --shadow:0 10px 30px rgba(0,0,0,.08);
  }
  @media (prefers-color-scheme:dark){
    :root{
      --bg:#0f1115;--fg:#e6e7e9;--fg-soft:#c7cad1;--muted:#9aa0a6;--muted-soft:#6b7280;
      --card:#1a1d24;--card-2:#232733;--user:#3b82f6;--user-soft:#60a5fa;
      --border:#2a2e37;--border-strong:#3a3f4a;--code:#0b0d12;--accent:#8b5cf6;--accent-soft:#a78bfa;
      --shadow:0 10px 30px rgba(0,0,0,.4);
    }
  }
  *{box-sizing:border-box}
  html,body{height:100%;margin:0}
  body{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;display:flex;flex-direction:row;overflow:hidden}

  /* ============ stats rail (left, always visible) ============ */
  #statsRail{
    width:180px;flex:none;background:var(--card);border-right:1px solid var(--border);
    display:flex;flex-direction:column;overflow:hidden;
  }
  .rail-stats-group{flex:none;display:flex;flex-direction:column}
  .stat-block{
    padding:12px 14px 10px;border-bottom:1px solid var(--border);
    display:flex;flex-direction:column;gap:3px;min-height:0;
  }
  .stat-label{
    font-size:10px;font-weight:700;letter-spacing:.8px;color:var(--muted);
    text-transform:uppercase;line-height:1.2;
  }
  .stat-value{
    font-size:18px;font-weight:600;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
    color:var(--fg);line-height:1.15;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;
    transition:color .2s;
  }
  .stat-unit{font-size:10.5px;color:var(--muted);font-family:ui-monospace,monospace;line-height:1.3}
  #statsRail.streaming .stat-value{color:var(--accent)}
  #statsRail.streaming #railSpeed{animation:pulse-soft 1.4s ease-in-out infinite}
  #statsRail.done .stat-value{color:var(--ok)}
  #statsRail.error .stat-value{color:var(--err)}
  @keyframes pulse-soft{0%,100%{opacity:1}50%{opacity:.6}}
  .stat-progress{height:3px;background:var(--border);border-radius:2px;margin-top:6px;overflow:hidden}
  .stat-progress-fill{height:100%;background:var(--accent);width:0%;transition:width .18s ease;border-radius:2px}

  /* Table of Contents section inside left rail */
  .toc-section{
    flex:1;min-height:0;display:flex;flex-direction:column;
    border-top:1px solid var(--border);background:var(--card);
  }
  .toc-header{
    padding:10px 14px 6px;font-size:10px;font-weight:700;letter-spacing:.8px;
    color:var(--muted);text-transform:uppercase;display:flex;justify-content:space-between;align-items:center;
  }
  .toc-list{
    flex:1;overflow-y:auto;padding:0 8px 12px;display:flex;flex-direction:column;gap:3px;
  }
  .toc-item{
    font-size:12px;padding:5px 8px;border-radius:6px;cursor:pointer;
    color:var(--fg-soft);display:flex;align-items:center;gap:6px;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
    transition:background .1s,color .1s;border:1px solid transparent;
  }
  .toc-item:hover{background:var(--card-2);color:var(--fg)}
  .toc-item.user{font-weight:600;color:var(--user)}
  .toc-item.hidden{opacity:0.55;font-style:italic}
  .toc-item .toc-role{font-size:9.5px;font-weight:700;text-transform:uppercase;padding:1px 4px;border-radius:3px;background:var(--border);color:var(--muted);flex:none}
  .toc-item.user .toc-role{background:rgba(37,99,235,.15);color:var(--user)}
  .toc-item.hidden .toc-role{background:rgba(217,119,6,.15);color:var(--warn)}
  .toc-item .toc-text{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
  .toc-empty{font-size:11px;color:var(--muted);padding:10px 6px;text-align:center;font-style:italic}

  #app{flex:1;min-width:0;display:flex;flex-direction:column;overflow:hidden}

  /* ============ header ============ */
  header{display:flex;gap:8px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--border);flex-wrap:wrap;min-height:56px}
  header .brand{font-size:15px;font-weight:600;margin-right:auto;display:flex;align-items:center;gap:8px}
  header .brand .logo{width:22px;height:22px;border-radius:6px;background:linear-gradient(135deg,var(--accent),var(--user));display:grid;place-items:center;color:#fff;font-size:11px;font-weight:700}
  .badge{display:flex;align-items:center;gap:6px;font-size:12px;color:var(--muted);padding:4px 8px;border-radius:8px;background:var(--card)}
  .dot{width:8px;height:8px;border-radius:50%;background:#9ca3af;display:inline-block;flex:none}
  .dot.ok{background:var(--ok)} .dot.error{background:var(--err)} .dot.busy{background:var(--warn);animation:pulse 1s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}

  /* system prompt toggle */
  .sys-toggle{
    display:flex;align-items:center;gap:6px;font-size:12px;font-weight:600;
    padding:5px 10px;border-radius:8px;color:var(--muted);white-space:nowrap;
  }
  .sys-toggle .dot{background:var(--muted-soft)}
  .sys-toggle.on{border-color:var(--ok);color:var(--ok)}
  .sys-toggle.on .dot{background:var(--ok)}
  .sys-toggle.on:hover:not(:disabled){border-color:var(--ok)}

  /* temporary chat */
  #btnTemp.active{background:var(--accent);border-color:var(--accent);color:#fff}
  #tempBar{display:none;padding:6px 16px;font-size:12.5px;text-align:center;color:var(--accent);background:rgba(124,58,237,.12);border-bottom:1px dashed var(--accent)}
  body.temp-chat #tempBar{display:block}

  /* profile switcher */
  .prof-switch{display:flex;align-items:center;gap:2px;background:var(--card);border:1px solid var(--border);border-radius:8px;padding:2px}
  .prof-switch button{
    border:0;background:transparent;padding:4px 10px;border-radius:6px;font-size:12px;font-weight:700;color:var(--muted);
    min-width:28px;letter-spacing:.4px;
  }
  .prof-switch button:hover:not(:disabled){color:var(--fg)}
  .prof-switch button.active{background:var(--user);color:#fff}
  .prof-meta{font-size:11px;color:var(--muted);max-width:140px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;padding:0 6px}

  button{font:inherit;cursor:pointer;border:1px solid var(--border);background:var(--card);color:var(--fg);border-radius:8px;padding:6px 12px;transition:background .12s,border-color .12s,color .12s}
  button:hover:not(:disabled){background:var(--card-2);border-color:var(--border-strong)}
  button.primary{background:var(--user);border-color:var(--user);color:#fff}
  button.primary:hover:not(:disabled){background:var(--user-soft);border-color:var(--user-soft)}
  button.subtle{background:transparent;border-color:transparent;color:var(--muted)}
  button.subtle:hover:not(:disabled){background:var(--card);color:var(--fg)}
  button:disabled{opacity:.5;cursor:default}
  button .icon{font-family:ui-monospace,monospace;font-weight:600;margin-right:5px;opacity:.85}

  /* ============ left sidebar: chats ============ */
  #chatsPanel{position:fixed;top:0;left:0;bottom:0;width:min(340px,100%);background:var(--bg);border-right:1px solid var(--border);box-shadow:8px 0 24px rgba(0,0,0,.15);transform:translateX(-105%);transition:transform .18s ease;z-index:10;display:flex;flex-direction:column}
  #chatsPanel.open{transform:none}
  .side-head{display:flex;align-items:center;gap:8px;padding:12px 16px;border-bottom:1px solid var(--border)}
  .side-head h2{margin:0;font-size:15px;flex:1}
  .side-body{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:8px}
  #chatSearch{width:100%;padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit;font-size:13px}
  #chatList{display:flex;flex-direction:column;gap:4px}
  .chat-item{padding:10px 12px;border-radius:8px;cursor:pointer;border:1px solid transparent;transition:background .1s,border-color .1s}
  .chat-item:hover{background:var(--card)}
  .chat-item.active{background:var(--card);border-color:var(--border-strong)}
  .chat-title{font-size:14px;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .chat-meta{font-size:11px;color:var(--muted);margin-top:2px}
  .chat-actions{display:flex;gap:2px;margin-top:6px;opacity:0;transition:opacity .12s}
  .chat-item:hover .chat-actions,.chat-item.active .chat-actions{opacity:1}
  @media (hover:none){.chat-actions{opacity:1}}
  .chat-actions button{font-size:11px;padding:2px 8px;background:none;border:0;color:var(--muted);border-radius:4px}
  .chat-actions button:hover{color:var(--fg);background:var(--bg)}
  .chat-actions button.danger:hover{color:var(--err)}
  .chat-rename{font:inherit;font-size:13px;padding:4px 6px;border:1px solid var(--user);border-radius:6px;width:100%;background:var(--bg);color:var(--fg)}
  .empty{color:var(--muted);font-size:13px;padding:20px 8px;text-align:center}

  /* ============ right sidebar: settings ============ */
  #panel{position:fixed;top:0;right:0;bottom:0;width:min(460px,100%);background:var(--bg);border-left:1px solid var(--border);box-shadow:-8px 0 24px rgba(0,0,0,.15);transform:translateX(105%);transition:transform .18s ease;z-index:10;display:flex;flex-direction:column}
  #panel.open{transform:none}
  #panel .body{flex:1;overflow-y:auto;padding:6px 16px 16px}
  #panel .foot{padding:12px 16px;border-top:1px solid var(--border);display:flex;gap:10px;align-items:center}
  fieldset{border:0;padding:0;margin:14px 0 0}
  legend{font-weight:600;font-size:13px;padding:0;margin-bottom:6px;color:var(--fg-soft)}
  label{display:flex;flex-direction:column;font-size:12px;color:var(--muted);gap:3px;margin-top:10px}
  input,textarea,select{font:inherit;color:var(--fg);padding:7px 9px;border:1px solid var(--border);border-radius:6px;background:var(--bg);width:100%}
  input:focus,textarea:focus,select:focus{outline:none;border-color:var(--user);box-shadow:0 0 0 3px rgba(37,99,235,.15)}
  textarea{resize:vertical}
  .desc{font-size:12px;color:var(--muted);margin:0 0 4px}
  .row2{display:flex;gap:10px}.row2>label{flex:1}
  .statline{display:flex;gap:8px;align-items:center;font-size:13px;margin-top:8px}
  .statline b{font-weight:600;min-width:84px;color:var(--fg-soft)}
  .linkbtn{background:none;border:0;padding:0;color:var(--user);font-size:12px;cursor:pointer;text-align:left}

  /* profile tabs inside settings */
  .prof-tabs{display:flex;gap:0;border:1px solid var(--border);border-radius:8px;overflow:hidden;margin-top:6px}
  .prof-tabs button{flex:1;border:0;border-radius:0;padding:8px 12px;background:var(--card);font-weight:600;font-size:13px;color:var(--muted)}
  .prof-tabs button.active{background:var(--user);color:#fff}
  .prof-tabs button + button{border-left:1px solid var(--border)}
  .prof-badge{font-size:11px;color:var(--ok);margin-left:6px;font-weight:500}

  /* ============ modal ============ */
  .modal{position:fixed;inset:0;background:rgba(0,0,0,.45);display:none;align-items:center;justify-content:center;z-index:20;padding:16px}
  .modal.open{display:flex}
  .modal .card{background:var(--bg);border:1px solid var(--border);border-radius:12px;width:min(860px,100%);max-height:90vh;display:flex;flex-direction:column;box-shadow:var(--shadow)}
  .modal .mhead{display:flex;gap:8px;align-items:center;padding:12px 16px;border-bottom:1px solid var(--border)}
  .modal .mhead h2{margin:0;font-size:15px;flex:1}
  .modal .mbody{padding:12px 16px 16px;overflow-y:auto}
  #pvText{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--code);color:#e5e7eb;padding:12px;border-radius:8px;margin:8px 0 0}

  /* ============ main column ============ */
  main{flex:1;min-height:0;display:flex;flex-direction:column}
  #log{flex:1;overflow-y:auto;padding:20px 16px 8px}
  .wrap{max-width:820px;margin:0 auto;display:flex;flex-direction:column;gap:14px;width:100%}
  .row{display:flex;flex-direction:column;gap:4px;max-width:92%;transition:opacity .2s;scroll-margin-top:16px}
  .row.user{align-self:flex-end;align-items:flex-end}
  .row.assistant,.row.error{align-self:flex-start;align-items:flex-start}
  .row.editing{align-self:stretch;max-width:100%;align-items:stretch}
  .row.msg-hidden{opacity:0.55}
  .row .msg{max-width:100%;transition:box-shadow .3s ease, transform .2s ease}
  .row.target-highlight .msg{box-shadow:0 0 0 3px var(--accent);transform:scale(1.01)}
  .msg-label{font-size:10.5px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.6px;padding:0 4px;display:flex;align-items:center;gap:6px}
  .hidden-badge{font-size:9.5px;font-weight:600;color:var(--warn);background:rgba(217,119,6,.15);padding:1px 5px;border-radius:4px;text-transform:none;letter-spacing:0}
  
  /* Version Selector Control Strip */
  .version-ctrl{display:flex;align-items:center;gap:4px;font-size:11px;font-weight:600;font-family:ui-monospace,monospace;color:var(--muted);padding:1px 4px 2px}
  .version-ctrl button{border:0;background:none;padding:1px 5px;font-size:12px;line-height:1;border-radius:4px;color:var(--muted);cursor:pointer}
  .version-ctrl button:hover:not(:disabled){color:var(--fg);background:var(--card)}
  .version-ctrl button:disabled{opacity:0.3;cursor:default}
  .version-ctrl .version-text{padding:0 2px;letter-spacing:-0.2px}

  .msg{padding:10px 14px;border-radius:14px;overflow-wrap:anywhere}
  .msg.user{background:var(--user);color:#fff;white-space:pre-wrap;border-bottom-right-radius:4px}
  .msg.assistant{background:var(--card);border-bottom-left-radius:4px}
  .msg.error{background:#7f1d1d;color:#fff}

  /* Code block wrapper with copy buttons (top-right & bottom-right) */
  .code-block-wrapper{position:relative;margin:8px 0}
  .code-block-wrapper pre{background:var(--code);color:#e5e7eb;padding:28px 12px 28px 12px;border-radius:8px;overflow-x:auto;margin:0}
  .code-copy-btn{
    position:absolute;right:8px;
    padding:3px 8px;font-size:11px;font-family:system-ui,-apple-system,sans-serif;
    background:rgba(255,255,255,.12);color:#e5e7eb;border:1px solid rgba(255,255,255,.2);
    border-radius:5px;cursor:pointer;opacity:0.6;transition:opacity .15s,background .15s;
    z-index:2;user-select:none;
  }
  .code-copy-btn.top{top:8px}
  .code-copy-btn.bottom{bottom:8px}
  .code-block-wrapper:hover .code-copy-btn{opacity:1}
  .code-copy-btn:hover{background:rgba(255,255,255,.25);color:#fff}
  .code-copy-btn.copied{background:var(--ok);color:#fff;border-color:var(--ok);opacity:1}

  .msg code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
  .msg :not(pre)>code{background:rgba(127,127,127,.2);padding:1px 5px;border-radius:4px}
  .cursor::after{content:"\258B";opacity:.6;animation:blink 1s steps(2) infinite;margin-left:1px}
  @keyframes blink{50%{opacity:0}}
  .msg-meta{font-size:11px;color:var(--muted-soft);font-family:ui-monospace,monospace;padding:2px 4px 0;user-select:none}

  .actions{display:flex;gap:2px;opacity:0;transition:opacity .12s;min-height:24px}
  .row:hover .actions,.row:focus-within .actions{opacity:1}
  @media (hover:none){.actions{opacity:1}}
  .actions button{font-size:12px;padding:2px 8px;background:none;border:0;color:var(--muted);border-radius:6px}
  .actions button:hover{color:var(--fg);background:var(--card)}
  .actions button.active-toggle{color:var(--warn);font-weight:600}
  .actions button.danger:hover{color:var(--err)}
  body.busy .actions{display:none}
  .row.error .actions{display:none}
  .editbox{display:flex;flex-direction:column;gap:6px;width:100%}
  .editbox textarea{min-height:90px}
  .editbar{display:flex;gap:6px;justify-content:flex-end}
  .refinebox{width:100%;display:flex;flex-direction:column;gap:6px;padding:8px;border:1px solid var(--accent);border-radius:10px;background:var(--card)}
  .refinebox textarea{min-height:60px}
  .refinebox .editbar{display:flex;gap:6px;justify-content:flex-end}

  /* empty state */
  .empty-state{display:none;flex:1;flex-direction:column;align-items:center;text-align:center;padding:24px 20px;color:var(--muted)}
  main.is-empty .empty-state{display:flex}
  .empty-inner{margin:auto 0;width:100%;max-width:820px;display:flex;flex-direction:column;align-items:center}
  .empty-state .icon{font-size:44px;margin-bottom:12px;opacity:.7}
  .empty-state h2{margin:0 0 8px;color:var(--fg);font-size:18px;font-weight:600}
  .empty-state p{margin:0 0 20px;font-size:14px;max-width:400px}
  .empty-tips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
  .empty-tips .tip{font-size:12px;background:var(--card);border:1px solid var(--border);border-radius:20px;padding:5px 12px;font-family:ui-monospace,monospace;color:var(--fg-soft)}

  /* greeting starter */
  .greet-panel{width:100%;text-align:left;margin:0 0 22px;padding:16px;border:1px solid var(--border);border-radius:14px;background:var(--card);display:flex;flex-direction:column;gap:12px}
  .greet-panel h3{margin:0;font-size:14px;color:var(--fg);font-weight:650}
  .greet-panel .desc{margin:0}
  .greet-field{display:flex;flex-direction:column;gap:4px;margin:0;font-size:12px;color:var(--muted)}
  .greet-field textarea{background:var(--bg);font-size:13px;line-height:1.45}
  #gProfile,#tProfile{min-height:90px;max-height:260px}
  .greet-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
  .greet-card{display:flex;flex-direction:column;gap:6px;padding:10px;border:1px solid var(--border);border-radius:10px;background:var(--bg)}
  .greet-card-head{display:flex;align-items:center;gap:8px}
  .greet-num{width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font-size:11px;font-weight:700;color:#fff;background:linear-gradient(135deg,var(--accent),var(--user));flex:none}
  .greet-card-head .spacer{flex:1}
  .greet-card textarea{min-height:54px;font-size:13px;background:var(--card);resize:vertical}
  .greet-actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  .greet-actions .spacer{flex:1}
  .greet-adv{border:1px solid var(--border);border-radius:10px;background:var(--bg);padding:8px 10px}
  .greet-adv summary{cursor:pointer;font-size:12.5px;font-weight:600;color:var(--fg-soft)}
  .greet-adv .greet-field{margin-top:8px}
  .greet-adv textarea{min-height:60px}
  #gExample{min-height:130px}
  .greet-note{font-size:11.5px;color:var(--muted)}
  @media (max-width:640px){
    .greet-grid{grid-template-columns:1fr}
  }

  /* ============ console drawer ============ */
  #console{display:none;border-top:1px solid var(--border);background:var(--card-2);height:220px;flex-direction:column;flex:none}
  #console.open{display:flex}
  .console-head{display:flex;align-items:center;gap:10px;padding:8px 14px;border-bottom:1px solid var(--border);font-size:12px}
  .console-title{font-weight:600;color:var(--fg-soft);text-transform:uppercase;letter-spacing:.5px;font-size:11px}
  .console-stats{font-family:ui-monospace,monospace;color:var(--muted);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .console-head button{font-size:11px;padding:3px 9px}
  #consoleBody{flex:1;overflow-y:auto;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
  .log-entry{display:flex;gap:10px;padding:3px 14px;border-bottom:1px solid rgba(0,0,0,.04)}
  @media (prefers-color-scheme:dark){.log-entry{border-bottom-color:rgba(255,255,255,.04)}}
  .log-entry:last-child{border-bottom:0}
  .log-time{color:var(--muted-soft);flex:none;width:60px}
  .log-type{font-weight:700;flex:none;width:58px;text-transform:uppercase;font-size:10px;letter-spacing:.5px;padding-top:2px}
  .log-info .log-type{color:var(--muted)} .log-request .log-type{color:var(--accent)}
  .log-stream .log-type{color:#10b981} .log-retry .log-type{color:var(--warn)}
  .log-done .log-type{color:var(--ok)} .log-error .log-type{color:var(--err)}
  .log-save .log-type{color:var(--muted)}
  .log-msg{color:var(--fg);overflow-wrap:anywhere;flex:1}

  /* ============ toasts ============ */
  .toast{position:fixed;bottom:100px;left:calc(50% + 75px);transform:translateX(-50%) translateY(20px);background:var(--code);color:#fff;padding:10px 18px;border-radius:10px;font-size:13.5px;opacity:0;transition:all .25s ease;z-index:100;pointer-events:none;max-width:80vw;box-shadow:var(--shadow)}
  .toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
  .toast-success{background:var(--ok)} .toast-error{background:var(--err)} .toast-warn{background:var(--warn)}

  /* ============ footer: composer ============ */
  footer{padding:12px 16px 14px;border-top:1px solid var(--border);background:var(--bg);flex:none}
  #form{max-width:820px;margin:0 auto;display:flex;gap:8px;align-items:flex-end}
  #input{flex:1;resize:none;max-height:200px;border-radius:12px;padding:11px 14px;font-size:14.5px}
  #btnSend{min-width:70px}
  .hint{max-width:820px;margin:6px auto 0;color:var(--muted);font-size:12px;min-height:16px;font-family:ui-monospace,monospace;display:flex;justify-content:space-between;gap:8px}
  .hint .left{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .hint .right{flex:none}

  /* ============ best-of-N picker ============ */
  #btnMulti{border-color:var(--accent);color:var(--accent);background:transparent;font-weight:600;white-space:nowrap}
  #btnMulti:hover:not(:disabled){background:var(--accent);border-color:var(--accent);color:#fff}
  .pick-modal{position:fixed;inset:0;z-index:30;display:none;align-items:center;justify-content:center;padding:20px;background:rgba(8,10,16,.62);backdrop-filter:blur(6px);-webkit-backdrop-filter:blur(6px)}
  .pick-modal.open{display:flex;animation:pick-fade .18s ease}
  @keyframes pick-fade{from{opacity:0}to{opacity:1}}
  .pick-card{background:var(--bg);border:1px solid var(--border);border-radius:18px;width:min(1240px,100%);max-height:94vh;display:flex;flex-direction:column;box-shadow:0 30px 80px rgba(0,0,0,.45);overflow:hidden}
  .pick-head{display:flex;align-items:center;gap:16px;padding:16px 20px;border-bottom:1px solid var(--border);background:linear-gradient(135deg,rgba(124,58,237,.12),rgba(37,99,235,.08))}
  .pick-title{display:flex;align-items:center;gap:12px;flex:1;min-width:0}
  .pick-title h2{margin:0;font-size:17px;font-weight:650}
  .pick-title p{margin:2px 0 0;font-size:12.5px;color:var(--muted)}
  .pick-ico{width:38px;height:38px;border-radius:12px;flex:none;display:grid;place-items:center;font-size:18px;color:#fff;background:linear-gradient(135deg,var(--accent),var(--user));box-shadow:0 6px 16px rgba(124,58,237,.35)}
  .pick-pills{display:flex;gap:6px;flex:none}
  .pick-pill{width:30px;height:6px;border-radius:3px;background:var(--border-strong);transition:background .2s}
  .pick-pill[data-status=generating]{background:var(--accent);animation:pulse 1s infinite}
  .pick-pill[data-status=done]{background:var(--ok)}
  .pick-pill[data-status=stopped]{background:var(--warn)}
  .pick-pill[data-status=failed]{background:var(--err)}
  .pick-grid{flex:1;overflow-y:auto;padding:18px 20px;display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px;align-content:start}
  .pick-item{display:flex;flex-direction:column;min-width:0;background:var(--card);border:1px solid var(--border);border-radius:14px;overflow:hidden;transition:transform .15s,box-shadow .15s,border-color .15s,opacity .2s}
  .pick-item[data-status=queued],.pick-item[data-status=skipped]{opacity:.55}
  .pick-item[data-status=generating]{border-color:var(--accent);box-shadow:0 0 0 3px rgba(124,58,237,.16)}
  .pick-item[data-status=failed]{border-color:var(--err)}
  .pick-item[data-status=done]:hover,.pick-item[data-status=stopped]:hover{border-color:var(--accent);box-shadow:0 10px 28px rgba(124,58,237,.2);transform:translateY(-2px)}
  .pick-item.expanded{grid-column:1/-1}
  .pick-item-head{display:flex;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid var(--border)}
  .pick-num{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;font-size:12px;font-weight:700;color:#fff;background:linear-gradient(135deg,var(--accent),var(--user));flex:none}
  .pick-chip{font-size:11px;font-weight:600;padding:2px 9px;border-radius:999px;background:var(--border);color:var(--muted);margin-right:auto}
  .pick-item[data-status=generating] .pick-chip{background:rgba(124,58,237,.15);color:var(--accent)}
  .pick-item[data-status=done] .pick-chip{background:rgba(22,163,74,.15);color:var(--ok)}
  .pick-item[data-status=stopped] .pick-chip{background:rgba(217,119,6,.15);color:var(--warn)}
  .pick-item[data-status=failed] .pick-chip{background:rgba(220,38,38,.15);color:var(--err)}
  .pick-exp{font-size:11px;padding:2px 8px;background:none;border:0;color:var(--muted);border-radius:6px}
  .pick-exp:hover{background:var(--card-2);color:var(--fg)}
  .pick-body{flex:1;min-height:150px;max-height:320px;overflow-y:auto;padding:12px 14px;font-size:14px;overflow-wrap:anywhere}
  .pick-item.expanded .pick-body{max-height:60vh}
  .pick-body code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
  .pick-body :not(pre)>code{background:rgba(127,127,127,.2);padding:1px 5px;border-radius:4px}
  .pick-note{color:var(--muted);font-style:italic;font-size:13px}
  .pick-note.err{color:var(--err);font-style:normal}
  .shimmer{height:10px;border-radius:6px;margin:10px 0;background:linear-gradient(90deg,var(--card-2) 25%,var(--border) 50%,var(--card-2) 75%);background-size:200% 100%;animation:shimmer 1.2s linear infinite}
  .shimmer.w80{width:80%}.shimmer.w60{width:60%}
  @keyframes shimmer{from{background-position:200% 0}to{background-position:-200% 0}}
  .pick-item-foot{display:flex;align-items:center;gap:8px;padding:10px 12px;border-top:1px solid var(--border);background:var(--card-2)}
  .pick-stats{flex:1;min-width:0;font-size:11px;font-family:ui-monospace,monospace;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .pick-choose{font-weight:600}

  /* instruction row */
  .pick-instr{display:flex;align-items:center;gap:10px;padding:12px 20px;border-top:1px solid var(--border);background:linear-gradient(135deg,rgba(124,58,237,.06),rgba(37,99,235,.04))}
  .pick-instr-ico{flex:none;width:26px;height:26px;border-radius:8px;display:grid;place-items:center;font-size:13px;color:var(--accent);background:rgba(124,58,237,.14)}
  #pickInstr{flex:1;min-width:0;border-radius:10px;padding:9px 12px;font-size:13.5px}
  .pick-instr-go{flex:none;font-weight:600;border-color:var(--accent);color:var(--accent);background:transparent;white-space:nowrap}
  .pick-instr-go:hover:not(:disabled){background:var(--accent);border-color:var(--accent);color:#fff}
  .pick-instr-clear{flex:none;font-size:12px;padding:4px 8px}

  .pick-foot{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:12px 20px;border-top:1px solid var(--border)}
  .pick-foot .spacer{flex:1}
  .pick-keep{flex-direction:row;align-items:center;margin:0;gap:8px;font-size:13px;color:var(--fg-soft);cursor:pointer}
  .pick-keep input{width:auto;margin:0}
  .danger-btn:hover:not(:disabled){background:var(--err);border-color:var(--err);color:#fff}
  @media (max-width:600px){
    .pick-modal{padding:8px}
    .pick-head{flex-direction:column;align-items:flex-start;gap:10px;padding:12px 14px}
    .pick-grid{padding:12px 12px;grid-template-columns:1fr}
    .pick-foot{padding:10px 12px}
    .pick-instr{padding:10px 12px;flex-wrap:wrap}
    #pickInstr{flex-basis:100%;order:2}
  }

  /* ============ notepad (sits in the empty space right of the chat) ============ */
  #workarea{flex:1;min-height:0;min-width:0;display:flex;position:relative}
  #workarea>main{min-width:0}
  #notepad{
    position:absolute;top:16px;bottom:16px;right:28px;
    width:calc((100% - 820px) / 2 - 48px);
    display:none;flex-direction:column;overflow:hidden;
    background:var(--card);border:1px solid var(--border);border-radius:12px;
  }
  #notepad.open{display:flex}
  .note-head{flex-wrap:wrap}
  .note-head h2{flex:none}
  .note-tabs{flex:1;display:flex;gap:4px;justify-content:center}
  .note-tabs button{min-width:30px;padding:3px 8px;font-size:13px;font-weight:600;color:var(--muted)}
  .note-tabs button.filled{color:var(--fg);border-color:var(--muted)}
  .note-tabs button.active{background:var(--user);border-color:var(--user);color:#fff}
  .note-tools{display:flex;flex-wrap:wrap;gap:4px;padding:6px 10px;border-bottom:1px solid var(--border)}
  .note-tools button{padding:2px 9px;font-size:13px;min-width:30px}
  .note-tools button.active{background:var(--user);border-color:var(--user);color:#fff}
  #noteText{flex:1;min-height:0;overflow-y:auto;padding:12px 16px;font-size:14px;outline:none;white-space:pre-wrap;overflow-wrap:anywhere}
  #noteText.empty-note::before{content:attr(data-placeholder);color:var(--muted);float:left;width:0;white-space:nowrap}
  #noteText h3{margin:8px 0 4px;font-size:18px}
  #noteText ul,#noteText ol{margin:4px 0;padding-left:24px}
  #noteText span[style*="background"]{color:#111;border-radius:2px}
  .note-foot{padding:6px 16px;border-top:1px solid var(--border);font-size:11px;color:var(--muted);font-family:ui-monospace,monospace}
  .note-foot.error{color:var(--err)}
  #btnNotes.active{border-color:var(--user);color:var(--user)}
  /* not enough spare room: give the notepad its own column so it never covers messages */
  @media (max-width:1819px){
    #notepad{position:static;flex:none;width:280px;margin:12px 12px 12px 0}
  }
  @media (max-width:820px){
    #notepad{position:fixed;top:0;right:0;bottom:0;margin:0;width:min(360px,100%);z-index:9;box-shadow:-8px 0 24px rgba(0,0,0,.15)}
  }

  /* ============ left dock: saved chats + stats, mirrors the notepad ============ */
  #leftDock{display:contents}
  #chatsResize,#btnChatsOpen{display:none}
  @media (min-width:821px){
    #leftDock{
      display:flex;position:absolute;top:16px;bottom:16px;left:28px;
      --margin:calc((100vw - 820px) / 2);
      --rail:clamp(140px, var(--rail-w, 180px), max(180px, var(--margin) - 260px));
    }
    #leftDock #chatsPanel{position:static;transform:none;transition:none;box-shadow:none;--max:calc(var(--margin) - 60px - var(--rail));width:min(var(--chats-w, var(--max)), var(--max));min-width:200px;flex:none;min-height:0;overflow:hidden;background:var(--card);border:1px solid var(--border);border-radius:12px}
    #leftDock #statsRail{width:var(--rail);min-height:0;border:1px solid var(--border);border-radius:12px}
    #chatsResize{display:block;flex:none;width:12px;cursor:col-resize;position:relative;touch-action:none}
    #chatsResize::after{content:"";position:absolute;top:50%;left:4px;width:4px;height:48px;margin-top:-24px;border-radius:2px;background:var(--border-strong)}
    #chatsResize:hover::after,#chatsResize.dragging::after{background:var(--user)}
    body.chats-hidden #leftDock #chatsPanel{display:none}
    /* button in the Speed box that brings the hidden chat list back */
    #speedBlock{position:relative}
    body.chats-hidden #btnChatsOpen{display:block;position:absolute;right:8px;top:50%;transform:translateY(-50%);padding:3px 6px;font-size:11px;font-weight:600;white-space:nowrap}
    body.chats-hidden #chatsResize{order:1}   /* moves to the right edge of the index */
    body.chats-hidden #leftDock{--rail:clamp(140px, var(--rail-w, 180px), max(180px, var(--margin) - 60px))}
    #btnChats.active{border-color:var(--user);color:var(--user)}
    .toast{left:50%}
  }
  /* smaller windows: give everything its own column so nothing covers messages */
  @media (min-width:821px) and (max-width:1819px){
    #leftDock{position:static;flex:none;margin:12px 0 12px 12px;--rail:clamp(140px, var(--rail-w, 140px), max(140px, 100vw - 1016px))}
    body.chats-hidden #leftDock{--rail:clamp(140px, var(--rail-w, 140px), max(140px, 100vw - 804px))}
    #leftDock #chatsPanel{--max:max(200px, calc(100vw - 800px - var(--rail)));width:min(var(--chats-w, 220px), var(--max))}
  }
  @media (max-width:820px){
    #workarea{flex-direction:column}
  }

  /* chat list: alternating colours, message preview, actions on hover */
  #chatList{gap:6px}
  #chatList .chat-item{position:relative;background:rgba(127,127,127,.09);border:1px solid var(--border);border-left:3px solid var(--border-strong)}
  #chatList .chat-item:nth-child(even){background:rgba(59,130,246,.13);border-left-color:var(--user)}
  #chatList .chat-item:hover{border-color:var(--muted)}
  #chatList .chat-item.active{border-color:var(--accent);box-shadow:inset 0 0 0 1px var(--accent)}
  #chatList .chat-title{font-weight:600}
  .chat-preview{margin-top:4px;font-size:12px;line-height:1.4;color:var(--fg-soft);overflow:hidden;overflow-wrap:anywhere;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
  @media (hover:hover){
    #chatList .chat-actions{position:absolute;right:6px;bottom:6px;margin:0;padding:2px;border-radius:6px;background:var(--bg);box-shadow:var(--shadow);opacity:0;pointer-events:none}
    #chatList .chat-item:hover .chat-actions,#chatList .chat-item:focus-within .chat-actions{opacity:1;pointer-events:auto}
  }

  /* ============ attachments ============ */
  #attachBar{max-width:820px;margin:0 auto;display:flex;flex-wrap:wrap;gap:6px}
  #attachBar:not(:empty){margin-bottom:8px}
  .att-list{display:flex;flex-wrap:wrap;gap:6px}
  .msg .att-list{white-space:normal}
  .msg .att-list:not(:last-child){margin-bottom:8px}
  .att{display:flex;align-items:center;gap:6px;max-width:260px;padding:4px 8px;border-radius:8px;border:1px solid var(--border);background:var(--card);color:var(--fg);font-size:12px}
  .att img{max-width:120px;max-height:90px;border-radius:5px;display:block}
  .att span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .att button{padding:0 5px;border:0;background:none;color:var(--muted);font-size:14px}
  #btnAttach,#selThink{flex:none;padding:10px 11px}
  #selThink{width:auto;font:inherit;font-size:13px;border:1px solid var(--border);background:var(--card);color:var(--fg);border-radius:8px;cursor:pointer}
  .reasoning{max-width:100%;border:1px solid var(--border);border-radius:10px;padding:5px 10px;margin-bottom:6px;font-size:12.5px;color:var(--muted)}
  .reasoning summary{cursor:pointer;font-weight:600;user-select:none}
  .reasoning div{margin-top:6px;max-height:260px;overflow-y:auto;white-space:pre-wrap;overflow-wrap:anywhere}
  body.dropping footer{outline:2px dashed var(--accent);outline-offset:-6px}

  /* ============ folders + tags ============ */
  #folderFilter{width:100%;padding:6px 8px;border:1px solid var(--border);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit;font-size:13px}
  #tagFilter{display:flex;flex-wrap:wrap;gap:4px}
  #tagFilter:empty{display:none}
  .tag{font-size:11px;padding:1px 7px;border-radius:999px;border:1px solid var(--border);background:var(--bg);color:var(--fg-soft)}
  button.tag{cursor:pointer}
  button.tag.on{background:var(--user);border-color:var(--user);color:#fff}
  button.tag.on:hover:not(:disabled){background:var(--user);color:#fff}
  #chatList .chat-item.pinned .chat-title::before{content:"📌 "}
  #chatList .chat-actions{gap:0}
  #chatList .chat-actions button{padding:2px 5px}
  .chat-autoname{position:absolute;top:6px;right:6px;padding:1px 6px;font-size:12px;background:var(--bg);opacity:0;pointer-events:none}
  #chatList .chat-item:hover .chat-autoname,#chatList .chat-item:focus-within .chat-autoname,.chat-autoname.busy{opacity:1;pointer-events:auto}
  #chatList .chat-item:hover .chat-title{padding-right:28px}
  @media (hover:none){.chat-autoname{opacity:1;pointer-events:auto}#chatList .chat-title{padding-right:28px}}
  .name-options{display:grid;grid-template-columns:1fr 1fr;gap:8px}
  .name-options button{display:flex;flex-direction:column;align-items:flex-start;text-align:left;gap:2px;font-size:13px;font-weight:600}
  .name-options button small{font-weight:400;font-size:11.5px;color:var(--muted)}
  #nameRevert{max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  @media (max-width:520px){.name-options{grid-template-columns:1fr}}
  .check{flex-direction:row;align-items:center;gap:8px;cursor:pointer}
  .check input{width:auto;margin:0;flex:none}
  .chat-labels{display:flex;flex-wrap:wrap;gap:4px;margin-top:5px}

  /* ============ organize dialog ============ */
  .modal .card.small{width:min(520px,100%)}
  .dlg-input{width:100%;padding:8px 10px;border:1px solid var(--border);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit;font-size:13px}
  .dlg-actions{display:flex;flex-wrap:wrap;gap:6px;justify-content:flex-end;margin-top:12px}
  /* ============ responsive ============ */
  @media (max-width:960px){
    .prof-meta{display:none}
  }
  @media (max-width:820px){
    body{flex-direction:column}
    #statsRail{
      width:100%;height:auto;flex-direction:column;border-right:none;border-bottom:1px solid var(--border);
      flex:none;max-height:180px;
    }
    .rail-stats-group{flex-direction:row;overflow-x:auto;border-bottom:1px solid var(--border)}
    .stat-block{
      flex:1;min-width:90px;padding:8px 10px 10px;border-bottom:0;border-right:1px solid var(--border);
      align-items:center;text-align:center;
    }
    .stat-block:last-child{border-right:0}
    .stat-value{font-size:15px}
    .stat-label{font-size:9px}
    .stat-unit{font-size:9.5px}
    .stat-progress{width:100%;max-width:80px}
    .toc-section{border-top:0}
    #app{flex:1;width:100%}
    .toast{left:50%}
  }
  @media (max-width:600px){
    header{padding:8px 12px;min-height:auto}
    header .brand{font-size:14px}
    .badge{font-size:11px;padding:3px 6px}
    button{padding:6px 10px;font-size:14px}
    #log{padding:14px 10px 8px}
    .row{max-width:100%}
    footer{padding:10px 12px}
    #console{height:180px}
    .empty-tips{flex-direction:column}
    .stat-block{min-width:0;padding:6px 6px 8px}
    .stat-value{font-size:13px}
  }
</style>
</head>
<body>


<div id="app">
<header>
  <div class="brand">
    <span class="logo">LLM</span>
    <span>Chat</span>
  </div>
  <button type="button" id="btnSys" class="sys-toggle on" title="Enable / disable the system prompt">
    <i class="dot"></i><span id="btnSysText">System: On</span>
  </button>
  <div class="prof-switch" title="Active connection profile">
    <button id="profA" data-prof="A">A</button>
    <button id="profB" data-prof="B">B</button>
    <button id="profC" data-prof="C">C</button>
    <span class="prof-meta" id="profMeta"></span>
  </div>
  <span class="badge"><i class="dot" id="hdrDot"></i><span id="hdrText">Not tested</span><span id="hdrSpeed"></span></span>
  <button id="btnChats" title="Saved chats (Ctrl/Cmd+B)"><span class="icon">☰</span>Chats</button>
  <button id="btnNotes" title="Open / close the notepad (Alt+N)"><span class="icon">✎</span>Notes</button>
  <button id="btnConsole" title="Toggle console (Ctrl/Cmd+`)"><span class="icon">&gt;_</span>Console</button>
  <button class="subtle" id="btnPreview" title="Show exactly what gets sent to the API"><span class="icon">{ }</span>Request</button>
  <button class="subtle" id="btnSettings" title="Settings (Ctrl/Cmd+,)"><span class="icon">⚙</span>Settings</button>
  <button id="btnTemp" title="Temporary chat: nothing is saved" aria-pressed="false"><span class="icon">◌</span>Temp</button>
  <button class="primary" id="btnNew" title="Start a new chat"><span class="icon">+</span>New</button>
</header>
<div id="tempBar">Temporary chat: it is not saved, and is discarded when you leave it or reload the page.</div>

<div id="workarea">
<div id="leftDock">
<aside id="chatsPanel">
  <div class="side-head"><h2>Chats</h2><button id="btnChatsClose" class="subtle">Close</button></div>
  <div class="side-body">
    <input id="chatSearch" placeholder="Search chats…" autocomplete="off">
    <button id="btnNewChat" class="primary">+ New chat</button>
    <select id="folderFilter" title="Show chats from one folder"></select>
    <div id="tagFilter"></div>
    <div id="chatList"></div>
  </div>
</aside>

<div id="chatsResize" title="Drag to resize the index · double-click to reset"></div>

<aside id="statsRail" aria-label="Live generation stats & Navigation">
  <div class="rail-stats-group">
    <div class="stat-block" id="speedBlock" title="Current token generation speed">
      <button type="button" id="btnChatsOpen" title="Show saved chats (Ctrl/Cmd+B)"><span aria-hidden="true">☰</span> Open</button>
      <div class="stat-label">Speed</div>
      <div class="stat-value" id="railSpeed">—</div>
      <div class="stat-unit">tok/s</div>
    </div>
    <div class="stat-block" title="Estimated tokens in this request (context + system prompt)">
      <div class="stat-label">Sent</div>
      <div class="stat-value" id="railSent">0</div>
      <div class="stat-unit">tokens</div>
    </div>
    <div class="stat-block" title="Tokens streamed back so far">
      <div class="stat-label">Received</div>
      <div class="stat-value" id="railRecv">0</div>
      <div class="stat-unit">tokens</div>
      <div class="stat-progress"><div class="stat-progress-fill" id="railProgress"></div></div>
    </div>
    <div class="stat-block" title="Estimated time until completion">
      <div class="stat-label">ETA</div>
      <div class="stat-value" id="railEta">—</div>
      <div class="stat-unit" id="railEtaSub">idle</div>
    </div>
  </div>

  <div class="toc-section">
    <div class="toc-header">
      <span>Index</span>
      <span id="tocCount">0</span>
    </div>
    <div class="toc-list" id="tocList">
      <div class="toc-empty">No messages yet</div>
    </div>
  </div>
</aside>
</div>
<main id="log">
  <div class="empty-state">
   <div class="empty-inner">
    <div class="icon">💬</div>
    <h2>Start a conversation</h2>
    <p>Type a message below, or open a saved chat from the sidebar. Everything is streamed in real time.</p>

    <div class="greet-panel" id="greetPanel">
      <h3>Greeting starter</h3>
      <p class="desc">Paste a character profile, then press one of the greeting buttons. The style line and the example are attached automatically. Everything here is editable and remembered.</p>
      <label class="greet-field">Character profile
        <textarea id="gProfile" rows="4" placeholder="Paste the character profile here…" spellcheck="false"></textarea>
      </label>
      <div class="greet-grid" id="greetGrid"></div>
      <div class="greet-actions">
        <button type="button" id="gAll" class="primary">Generate all 4 at once</button>
        <span class="spacer"></span>
        <button type="button" id="gResetTexts" class="subtle" title="Restore the four default greeting instructions">Reset the 4 greetings</button>
      </div>
      <details class="greet-adv">
        <summary>Style line &amp; greeting example (attached automatically)</summary>
        <label class="greet-field">Style line
          <textarea id="gStyle" rows="2" spellcheck="false"></textarea>
        </label>
        <label class="greet-field">Greeting example
          <textarea id="gExample" rows="6" spellcheck="false"></textarea>
        </label>
        <div class="greet-actions" style="margin-top:8px">
          <button type="button" id="gResetStyle" class="subtle">Restore default style &amp; example</button>
        </div>
      </details>
      <div class="greet-note" id="gNote"></div>
    </div>

    <div class="greet-panel" id="tagPanel">
      <h3>ComfyUI character tags</h3>
      <p class="desc">Paste character text to get image tags for that character, standing in normal clothes.</p>
      <label class="greet-field">Character text
        <textarea id="tProfile" rows="4" placeholder="Paste the character text here…" spellcheck="false"></textarea>
      </label>
      <div class="greet-actions">
        <button type="button" id="tGo" class="primary">Create ComfyUI tags</button>
        <span class="spacer"></span>
        <button type="button" id="tClear" class="subtle">Clear</button>
      </div>
      <details class="greet-adv">
        <summary>Instruction &amp; tag example (attached automatically)</summary>
        <label class="greet-field">Instruction
          <textarea id="tInstr" rows="5" spellcheck="false"></textarea>
        </label>
        <label class="greet-field">Tag example
          <textarea id="tExample" rows="6" spellcheck="false"></textarea>
        </label>
        <div class="greet-actions" style="margin-top:8px">
          <button type="button" id="tReset" class="subtle">Restore default instruction &amp; example</button>
        </div>
      </details>
    </div>

    <div class="empty-tips">
      <span class="tip">Enter to send</span>
      <span class="tip">Shift+Enter newline</span>
      <span class="tip">Resend / regenerate creates a new branch (1/2 ‹ ›)</span>
      <span class="tip">Refine an assistant message to edit in place</span>
      <span class="tip">Best of 6 lets you pick the best of several replies</span>
      <span class="tip">A / B / C switch profiles</span>
      <span class="tip">System button toggles the system prompt</span>
    </div>
   </div>
  </div>
  <div class="wrap" id="wrap"></div>
</main>

<aside id="notepad" aria-label="Notepad">
  <div class="side-head note-head"><h2>Notepad</h2><div class="note-tabs" id="noteTabs"><button type="button" data-page="0" title="Note page 1">1</button><button type="button" data-page="1" title="Note page 2">2</button><button type="button" data-page="2" title="Note page 3">3</button><button type="button" data-page="3" title="Note page 4">4</button><button type="button" data-page="4" title="Note page 5">5</button></div><button type="button" id="btnNotesClose" class="subtle">Close</button></div>
  <div class="note-tools" id="noteTools">
    <button type="button" data-cmd="bold" title="Bold (Ctrl+B)"><b>B</b></button>
    <button type="button" data-cmd="italic" title="Italic (Ctrl+I)"><i>I</i></button>
    <button type="button" data-cmd="underline" title="Underline (Ctrl+U)"><u>U</u></button>
    <button type="button" data-cmd="strikeThrough" title="Strikethrough"><s>S</s></button>
    <button type="button" data-cmd="heading" title="Heading">H</button>
    <button type="button" data-cmd="highlight" title="Highlight">🖍</button>
    <button type="button" data-cmd="insertUnorderedList" title="Bulleted list">• List</button>
    <button type="button" data-cmd="insertOrderedList" title="Numbered list">1. List</button>
    <button type="button" data-cmd="clear" title="Remove formatting from the selection">Clear format</button>
  </div>
  <div id="noteText" class="empty-note" contenteditable="false" role="textbox" aria-multiline="true" data-placeholder="Type or paste your notes here…"></div>
  <div class="note-foot" id="noteStatus">Loading…</div>
</aside>
</div>

<div id="console">
  <div class="console-head">
    <span class="console-title">Console</span>
    <span class="console-stats" id="consoleStats">idle</span>
    <button id="consoleClear" class="subtle">Clear</button>
    <button id="consoleHide" class="subtle">Hide</button>
  </div>
  <div id="consoleBody"></div>
</div>

<footer>
  <div id="attachBar"></div>
  <form id="form">
    <input type="file" id="fileInput" multiple hidden>
    <button type="button" id="btnAttach" title="Attach images, PDFs or text files">📎</button>
    <select id="selThink">
      <option value="auto">🧠 Auto</option>
      <option value="off">🧠 Off</option>
      <option value="low">🧠 Low</option>
      <option value="high">🧠 High</option>
      <option value="max">🧠 Max</option>
    </select>
    <textarea id="input" rows="1" placeholder="Message… (Enter to send, Shift+Enter for newline)" autofocus></textarea>
    <button type="button" id="btnStop" style="display:none">Stop</button>
    <button type="button" id="btnMulti" title="Generate 6 replies one by one and pick the best (or reject them all)"><span class="icon">✦</span>Best of 6</button>
    <button type="submit" id="btnSend" class="primary">Send</button>
  </form>
  <div class="hint"><span class="left" id="hintLeft"></span><span class="right" id="hintRight"></span></div>
</footer>
</div>


<aside id="panel">
  <div class="side-head"><h2>Settings</h2><button id="btnClose" class="subtle">Close</button></div>
  <div class="body">
    <fieldset>
      <legend>Connection profile</legend>
      <p class="desc">Each profile keeps its own URL, key, model, and defaults. The active profile is used for chat, test, preview and refine.</p>
      <div class="prof-tabs">
        <button id="settingsProfA" data-prof="A">Profile A</button>
        <button id="settingsProfB" data-prof="B">Profile B</button>
        <button id="settingsProfC" data-prof="C">Profile C</button>
      </div>
    </fieldset>

    <fieldset>
      <legend>Connection</legend>
      <label>Base URL<input id="base_url" placeholder="https://api.openai.com/v1" autocomplete="off"></label>
      <label>API key<input id="api_key" type="password" autocomplete="new-password" placeholder=""></label>
      <button class="linkbtn" id="btnClearKey" type="button">Clear saved key for this profile</button>
      <label>Model<input id="model" placeholder="model name" autocomplete="off"></label>
    </fieldset>

    <fieldset>
      <legend>Generation</legend>
      <div class="row2">
        <label>Temperature<input id="temperature" type="number" step="0.1" min="0" max="2" placeholder="default"></label>
      </div>
      <label>System prompt<textarea id="system_prompt" rows="3" placeholder="Optional"></textarea></label>
      <p class="desc" style="margin-top:6px">Use the <b>System</b> button in the header to turn the system prompt on or off without deleting it.</p>
    </fieldset>

    <fieldset>
      <legend>Chats</legend>
      <label class="check"><input type="checkbox" id="autoTitle">Name new chats automatically</label>
      <p class="desc" style="margin-top:6px">After the first reply the model writes a short title. This is one extra request. Applies to all profiles.</p>
      <label class="check"><input type="checkbox" id="confirmDelete">Ask before deleting chats and messages</label>
    </fieldset>

    <fieldset>
      <legend>Response Validation &amp; Retry</legend>
      <p class="desc">Retry if the response starts with specific phrases. If the output starts with any of these phrases, it is aborted immediately and regenerated. Separate multiple phrases with commas or new lines (case-insensitive).</p>
      <label>Trigger Phrases (comma or newline separated)
        <textarea id="trigger_phrases" rows="4" placeholder="I cannot, I can't, As an AI"></textarea>
      </label>
      <label>Max Retries<input id="max_retries" type="number" min="0" max="20" step="1" placeholder="enter amount"></label>
    </fieldset>

    <fieldset>
      <legend>Status</legend>
      <div class="statline"><b>API status:</b><i class="dot" id="stDot"></i><span id="stText">Not tested</span></div>
      <div class="statline"><b>Speed:</b><span id="stSpeed">&mdash;</span></div>
      <div class="statline"><button id="btnTest" type="button">Test connection</button></div>
    </fieldset>
  </div>
  <div class="foot">
    <button class="primary" id="btnSave">Save settings</button>
    <span id="saveMsg" class="desc" style="margin:0"></span>
  </div>
</aside>

<div class="pick-modal" id="pickModal" role="dialog" aria-modal="true" aria-labelledby="pickTitle">
  <div class="pick-card">
    <div class="pick-head">
      <div class="pick-title">
        <span class="pick-ico">✦</span>
        <div>
          <h2 id="pickTitle">Choose the best reply</h2>
          <p id="pickSub"></p>
        </div>
      </div>
      <div class="pick-pills" id="pickPills"></div>
    </div>
    <div class="pick-grid" id="pickGrid"></div>
    <div class="pick-instr">
      <span class="pick-instr-ico" title="Optional extra instruction for the next round">✎</span>
      <input id="pickInstr" type="text" autocomplete="off" placeholder="Optional instruction for the next round — e.g. “make it shorter”, “more formal”, “add an example” (Enter = generate again)">
      <button type="button" id="pickInstrClear" class="subtle pick-instr-clear" title="Clear the instruction">Clear</button>
      <button type="button" id="pickInstrGo" class="pick-instr-go" title="Generate a new round of replies that follow this instruction">↻ Generate with instruction</button>
    </div>
    <div class="pick-foot">
      <label class="pick-keep"><input type="checkbox" id="pickKeep"><span>Keep the others as alternate versions (‹ ›)</span></label>
      <span class="spacer"></span>
      <button type="button" id="pickStop">■ Stop</button>
      <button type="button" id="pickAgain">↻ Generate again</button>
      <button type="button" id="pickReject" class="danger-btn">✕ Reject all</button>
    </div>
  </div>
</div>

<div class="modal" id="modal">
  <div class="card">
    <div class="mhead">
      <h2>Request sent to the API</h2>
      <button id="btnPvCopy" class="subtle">Copy</button>
      <button id="btnPvClose" class="subtle">Close</button>
    </div>
    <div class="mbody">
      <p class="desc" id="pvNote"></p>
      <pre id="pvText"></pre>
    </div>
  </div>
</div>

<div class="modal" id="nameModal">
  <div class="card small">
    <div class="mhead"><h2>Name this chat</h2><button id="nameClose" class="subtle">Close</button></div>
    <div class="mbody">
      <p class="desc" id="nameCurrent"></p>
      <div class="name-options" id="nameOptions"></div>
      <div class="dlg-actions"><button id="nameRevert" type="button">↩ Revert</button></div>
    </div>
  </div>
</div>

<div class="modal" id="orgModal">
  <div class="card small">
    <div class="mhead"><h2>Organize chat</h2><button id="orgClose" class="subtle">Close</button></div>
    <div class="mbody">
      <label>Folder<input id="orgFolder" class="dlg-input" list="folderList" maxlength="60" placeholder="No folder" autocomplete="off"></label>
      <datalist id="folderList"></datalist>
      <label>Tags (separate with commas)<input id="orgTags" class="dlg-input" placeholder="work, ideas" autocomplete="off"></label>
      <div class="dlg-actions"><button id="orgSave" class="primary">Save</button></div>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const log = $('log'), wrap = $('wrap'), input = $('input');
let history = [];          // ACTIVE BRANCH only: {id, role, versions: [{content, meta, tail?}], active_version, hidden?, pending?}
                           // A version's `tail` (array of messages) holds the conversation that followed it
                           // while that version is NOT the active one.
let nextId = 1;
let controller = null;

// config (profiles)
let config = null;            // { active_profile: "A"|"B"|"C", system_prompt_enabled: bool, profiles: {A:{...},B:{...},C:{...}} }
let editingProfile = "A";     // which profile is showing in the settings panel

// persistence state
let currentChatId = null;
let currentChatTitle = '';
let tempChat = false;         // true: the open chat only lives in this page
let tempSnapshot = null;      // greeting / tag boxes as they were before the temporary chat
let saveTimer = null;
let saveInFlight = false;
let saveQueued = false;
let allChats = [];
let draftFiles = [];          // files waiting to be sent with the next message
let filesLoading = 0;
let folderFilter = null;      // null = all folders, '' = chats without a folder
const tagFilter = new Set();
let newChatFolder = '';       // folder for a chat that has not been saved yet
const PICK_N = 6;
let pickSession = null;   // active best-of-N picker session

// ============================================================
// Version / branch helper functions
// ============================================================
function intOrZero(val){
  const parsed = parseInt(val, 10);
  return isNaN(parsed) ? 0 : parsed;
}

function ensureVersions(m){
  if (!m.versions || !m.versions.length){
    m.versions = [{ content: m.content || '', meta: null }];
    m.active_version = 0;
    delete m.content;
  }
}

function activeIdx(m){
  ensureVersions(m);
  const n = m.versions.length;
  const a = m.active_version ?? (n - 1);
  return Math.max(0, Math.min(n - 1, a));
}

function getMsgContent(m){
  if (m.versions && m.versions.length > 0){
    const v = m.versions[activeIdx(m)];
    return typeof v === 'object' ? (v.content || '') : v;
  }
  return m.content || '';
}

function getAttachments(m){
  if (m.versions && m.versions.length){
    const v = m.versions[activeIdx(m)];
    return (v && v.attachments) || [];
  }
  return m.attachments || [];
}

function withAttachments(obj, atts){
  if (atts && atts.length) obj.attachments = atts;
  return obj;
}

// One message as it is sent to the server.
function wireMsg(m){
  return withAttachments({ role: m.role, content: getMsgContent(m) }, getAttachments(m));
}

// Text of a message, or the names of its files when it has no text.
function msgLabel(m){
  return getMsgContent(m) || getAttachments(m).map(a => '📎 ' + a.name).join(' ');
}

function newUserMsg(text, atts){
  return { id: nextId++, role: 'user', versions: [withAttachments({ content: text, meta: null }, atts)], active_version: 0 };
}

function setMsgContent(m, text, meta = null){
  if (!m.versions){
    m.versions = [{ content: text, meta }];
    m.active_version = 0;
  } else {
    const idx = activeIdx(m);
    const reasoning = m.versions[idx].reasoning;
    m.versions[idx] = withAttachments({ content: text, meta }, getAttachments(m));
    if (reasoning) m.versions[idx].reasoning = reasoning;
  }
  delete m.content;
}

function addMsgVersion(m, text, meta = null, atts){
  ensureVersions(m);
  m.versions.push(withAttachments({ content: text, meta }, atts));
  m.active_version = m.versions.length - 1;
  delete m.content;
}

// ---- (de)serialisation of messages incl. inactive branches ----
function serializeVersion(v, isActive){
  const o = (v && typeof v === 'object')
    ? { content: String(v.content || ''), meta: v.meta || null }
    : { content: String(v || ''), meta: null };
  if (v && typeof v === 'object') withAttachments(o, v.attachments);
  if (v && v.reasoning) o.reasoning = v.reasoning;
  // The active version's tail is simply "the messages after it" in the flat list.
  if (!isActive && v && typeof v === 'object' && Array.isArray(v.tail)){
    o.tail = v.tail.map(serializeMsg);
  }
  return o;
}

function serializeMsg(m){
  const obj = { role: m.role, hidden: !!m.hidden };
  if (m.versions && m.versions.length > 0){
    const ai = activeIdx(m);
    obj.versions = m.versions.map((v, k) => serializeVersion(v, k === ai));
    obj.active_version = ai;
  } else {
    obj.content = m.content || '';
  }
  return obj;
}

function deserializeMsg(s){
  const item = { id: nextId++, role: s.role, hidden: !!s.hidden };
  if (Array.isArray(s.versions) && s.versions.length > 0){
    item.versions = s.versions.map(v => {
      if (v && typeof v === 'object'){
        const o = withAttachments({ content: String(v.content || ''), meta: v.meta || null },
                                  Array.isArray(v.attachments) ? v.attachments : null);
        if (typeof v.reasoning === 'string') o.reasoning = v.reasoning;
        if (Array.isArray(v.tail)){
          o.tail = v.tail
            .filter(x => x && (x.role === 'user' || x.role === 'assistant'))
            .map(deserializeMsg);
        }
        return o;
      }
      return { content: String(v || ''), meta: null };
    });
    item.active_version = Math.max(0, Math.min(item.versions.length - 1, intOrZero(s.active_version)));
  } else {
    item.versions = [{ content: String(s.content || ''), meta: null }];
    item.active_version = 0;
  }
  return item;
}

function deserializeList(list){
  return (Array.isArray(list) ? list : [])
    .filter(x => x && (x.role === 'user' || x.role === 'assistant'))
    .map(deserializeMsg);
}

function cloneMsgs(arr){
  return arr.map(serializeMsg).map(deserializeMsg);
}

// Detach everything after index i from the live history and park it on the
// currently active version of history[i] (so it can be restored later).
function parkTail(i){
  const m = history[i];
  const idx = activeIdx(m);
  const tail = history.splice(i + 1);
  m.versions[idx].tail = tail;
  return tail;
}

// Remove all rendered rows after `row`.
function dropRowsAfter(row){ while (row.nextSibling) row.nextSibling.remove(); }

function appendRows(list){
  for (const x of list) wrap.appendChild(makeRow(x));
}

// ============================================================
// Learned stats (persisted, drives ETA estimates)
// ============================================================
const STATS_KEY = 'llm-chat-stats-v1';
let learned = {
  samples: 0,
  avgTtft: 0.6,
  avgTps: 30,
  avgOut: 250,
  avgIn: 150,
};
function loadLearned(){
  try {
    const s = JSON.parse(localStorage.getItem(STATS_KEY));
    if (s && typeof s === 'object'){
      for (const k of Object.keys(learned)){
        if (typeof s[k] === 'number' && isFinite(s[k]) && s[k] > 0) learned[k] = s[k];
      }
    }
  } catch {}
}
function saveLearned(){
  try { localStorage.setItem(STATS_KEY, JSON.stringify(learned)); } catch {}
}
function updateLearned({ ttft, tps, out, inp }){
  const a = 0.25;
  if (ttft > 0) learned.avgTtft = learned.avgTtft * (1-a) + ttft * a;
  if (tps > 0)  learned.avgTps  = learned.avgTps  * (1-a) + tps  * a;
  if (out > 0)  learned.avgOut  = learned.avgOut  * (1-a) + out  * a;
  if (inp > 0)  learned.avgIn   = learned.avgIn   * (1-a) + inp  * a;
  learned.samples++;
  saveLearned();
}
loadLearned();

// ============================================================
// Table of Contents (TOC)
// ============================================================
function updateTOC(){
  const list = $('tocList');
  const countEl = $('tocCount');
  if (!list) return;
  list.innerHTML = '';
  countEl.textContent = String(history.length);

  if (!history.length){
    list.innerHTML = '<div class="toc-empty">No messages yet</div>';
    return;
  }

  for (const m of history){
    const item = document.createElement('div');
    item.className = 'toc-item ' + m.role + (m.hidden ? ' hidden' : '');
    const content = msgLabel(m);
    item.title = (m.hidden ? '(Hidden) ' : '') + (content || 'Empty message');

    const roleSpan = document.createElement('span');
    roleSpan.className = 'toc-role';
    roleSpan.textContent = m.hidden ? 'H' : (m.role === 'user' ? 'YOU' : 'AI');

    const textSpan = document.createElement('span');
    textSpan.className = 'toc-text';
    const cleanText = (content || '...').replace(/\s+/g, ' ').trim();
    textSpan.textContent = cleanText || 'Empty message';

    item.append(roleSpan, textSpan);
    item.onclick = () => scrollToMessage(m.id);
    list.appendChild(item);
  }
}

function scrollToMessage(id){
  const row = rowOf(id);
  if (!row) return;
  row.scrollIntoView({ behavior: 'smooth', block: 'start' });
  row.classList.add('target-highlight');
  setTimeout(() => row.classList.remove('target-highlight'), 1600);
}

// ============================================================
// Stats rail
// ============================================================
function setRail({ speed, sent, recv, eta, etaSub, progress, state }){
  if (speed !== undefined) $('railSpeed').textContent = speed;
  if (sent !== undefined) $('railSent').textContent = sent;
  if (recv !== undefined) $('railRecv').textContent = recv;
  if (eta !== undefined) $('railEta').textContent = eta;
  if (etaSub !== undefined) $('railEtaSub').textContent = etaSub;
  if (progress !== undefined) $('railProgress').style.width = Math.max(0, Math.min(100, progress)) + '%';
  if (state !== undefined){
    const rail = $('statsRail');
    rail.classList.remove('streaming', 'done', 'error');
    if (state) rail.classList.add(state);
  }
}
function resetRail(){
  setRail({
    speed: '—', sent: '0', recv: '0',
    eta: '—', etaSub: 'idle', progress: 0, state: null
  });
}

function activeProfile(){
  return (config && config.profiles && config.profiles[config.active_profile]) || {
    base_url: '', model: '', system_prompt: '', temperature: null,
    trigger_phrases: '', max_retries: 3, api_key_set: false, api_key_hint: ''
  };
}

function sysEnabled(){
  return !config || config.system_prompt_enabled !== false;
}

function estimateSentTokens(messages){
  const sys = sysEnabled() ? ((activeProfile().system_prompt) || '') : '';
  let chars = sys.length;
  for (const m of messages) {
    if (m.hidden) continue;
    chars += extract_text(m).length;
    // rough guess for files: text counts as characters, an image as ~800 tokens
    for (const a of getAttachments(m)) chars += a.kind === 'image' || a.data.startsWith('data:') ? 3200 : a.data.length;
  }
  const activeCount = messages.filter(m => !m.hidden).length;
  return Math.ceil(chars / 4) + activeCount * 4 + 3;
}

function extract_text(m){
  if (typeof m === 'string') return m;
  if (!m) return '';
  if (m.content) return m.content;
  return getMsgContent(m);
}

function estimateTtft(sentTokens){
  if (learned.samples >= 2){
    const prefillRate = Math.max(50, learned.avgIn / Math.max(0.05, learned.avgTtft));
    return Math.min(30, Math.max(0.15, sentTokens / prefillRate));
  }
  return Math.min(30, Math.max(0.3, 0.3 + sentTokens / 500));
}

function refreshIdleRail(){
  if (controller) return;
  const est = estimateSentTokens(wireMessages());
  setRail({ sent: String(est) });
  updateTOC();
}

function makeLiveRail({ getCount, getTFirst, getTStart, getEstOut }){
  return function updateRailLive(){
    const count = getCount(), tFirst = getTFirst(), tStart = getTStart(), estOut = getEstOut();
    if (!tFirst){
      const elapsed = (performance.now() - tStart) / 1000;
      setRail({
        speed: '—', recv: String(count),
        eta: elapsed.toFixed(1) + 's',
        etaSub: 'waiting for first token',
        progress: 0,
      });
      return;
    }
    const elapsed = (performance.now() - tFirst) / 1000;
    const rate = elapsed > 0.05 ? count / elapsed : 0;
    const remaining = Math.max(estOut - count, Math.ceil(count * 0.1));
    const eta = rate > 0 ? remaining / rate : null;
    setRail({
      speed: rate > 0 ? rate.toFixed(1) : '…',
      recv: String(count),
      eta: eta !== null ? '~' + eta.toFixed(1) + 's' : '…',
      etaSub: count >= estOut ? 'remaining (est +)' : 'remaining (est)',
      progress: estOut > 0 ? (count / estOut) * 100 : 0,
    });
  };
}

// ============================================================
// Console / logging
// ============================================================
const logs = [];
const MAX_LOGS = 1000;
const LOG_COLORS = {
  info:    { js: '#9ca3af' },
  request: { js: '#a78bfa' },
  stream:  { js: '#34d399' },
  retry:   { js: '#fbbf24' },
  done:    { js: '#10b981' },
  error:   { js: '#f87171' },
  save:    { js: '#9ca3af' },
};

function fmtClock(t){
  const d = new Date(t);
  const p = n => String(n).padStart(2, '0');
  return p(d.getHours()) + ':' + p(d.getMinutes()) + ':' + p(d.getSeconds());
}

function logEvent(type, msg, extra){
  const entry = { t: Date.now(), type, msg, extra };
  logs.push(entry);
  if (logs.length > MAX_LOGS) logs.shift();
  appendLogEntry(entry);
  const c = LOG_COLORS[type] || LOG_COLORS.info;
  const tag = '%c[' + type + ']';
  const style = 'color:' + c.js + ';font-weight:600';
  if (extra !== undefined) console.log(tag, style, msg, extra);
  else console.log(tag, style, msg);
}

function appendLogEntry(entry){
  const body = $('consoleBody');
  if (!body) return;
  const el = document.createElement('div');
  el.className = 'log-entry log-' + entry.type;
  const time = document.createElement('span');
  time.className = 'log-time'; time.textContent = fmtClock(entry.t);
  const type = document.createElement('span');
  type.className = 'log-type'; type.textContent = entry.type;
  const msg = document.createElement('span');
  msg.className = 'log-msg'; msg.textContent = entry.msg;
  el.append(time, type, msg);
  body.appendChild(el);
  while (body.children.length > MAX_LOGS) body.removeChild(body.firstChild);
  body.scrollTop = body.scrollHeight;
}

function clearConsole(){
  logs.length = 0;
  const body = $('consoleBody');
  if (body) body.innerHTML = '';
  logEvent('info', 'Console cleared');
}

function setConsoleStats(html){
  const el = $('consoleStats');
  if (!el) return;
  el.textContent = html;
}

// ============================================================
// Toasts
// ============================================================
function toast(message, kind = 'info', ms = 2400){
  const el = document.createElement('div');
  el.className = 'toast toast-' + kind;
  el.textContent = message;
  document.body.appendChild(el);
  requestAnimationFrame(() => el.classList.add('show'));
  setTimeout(() => {
    el.classList.remove('show');
    setTimeout(() => el.remove(), 320);
  }, ms);
}

// ============================================================
// Status / speed (header badge)
// ============================================================
function setStatus(state, text){
  for (const [d, t] of [['hdrDot','hdrText'], ['stDot','stText']]){
    const dd = $(d); if (!dd) continue;
    dd.className = 'dot ' + state;
    $(t).textContent = text;
  }
}
function setSpeed(text){
  const st = $('stSpeed'), hs = $('hdrSpeed');
  if (st) st.textContent = text || '—';
  if (hs) hs.textContent = text ? ' · ' + text : '';
}

// ============================================================
// Profile switching + settings form
// ============================================================
const FIELDS = ['base_url','model','temperature','system_prompt','trigger_phrases','max_retries'];
const PROFILE_LETTERS = ['A','B','C'];

function paintSysToggle(){
  const btn = $('btnSys');
  if (!btn) return;
  const on = sysEnabled();
  btn.classList.toggle('on', on);
  $('btnSysText').textContent = on ? 'System: On' : 'System: Off';
  const hasText = !!(activeProfile().system_prompt || '').trim();
  btn.title = on
    ? 'System prompt is ENABLED' + (hasText ? '' : ' (but the active profile has none set)') + ' — click to disable'
    : 'System prompt is DISABLED — click to enable';
}

function paintProfileSwitcher(){
  if (!config) return;
  const ap = config.active_profile;
  for (const l of PROFILE_LETTERS){
    $('prof' + l).classList.toggle('active', ap === l);
    $('settingsProf' + l).classList.toggle('active', editingProfile === l);
  }
  const p = activeProfile();
  const bits = [];
  if (p.model) bits.push(p.model);
  if (p.base_url){
    try {
      const u = new URL(p.base_url);
      bits.push(u.host);
    } catch { bits.push(p.base_url); }
  }
  $('profMeta').textContent = bits.join(' · ');
  paintSysToggle();
  paintThink();
  $('autoTitle').checked = config.auto_title !== false;
  $('confirmDelete').checked = config.confirm_delete !== false;
}

// A checkbox that is saved as soon as it is clicked (shared by all profiles).
function bindSwitch(id, key, label){
  $(id).onchange = async e => {
    const on = e.target.checked;
    try {
      const res = await fetch('/api/config', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ [key]: on }),
      });
      const c = await res.json();
      if (!res.ok) throw new Error(c.error || res.status);
      config = c;
      toast(label + (on ? ' on' : ' off'), 'info', 1600);
    } catch (err){
      e.target.checked = !on;
      logEvent('error', 'Could not change "' + label + '": ' + err.message);
      toast('Could not save that setting', 'error');
    }
  };
}
bindSwitch('autoTitle', 'auto_title', 'Automatic titles');
bindSwitch('confirmDelete', 'confirm_delete', 'Delete confirmation');

// True if the deletion may go ahead.
function confirmDelete(question){
  return (config && config.confirm_delete === false) || confirm(question);
}

function thinkMode(){
  const p = activeProfile();
  if (p.thinking === false) return 'off';
  if (p.thinking === true) return p.reasoning_effort || 'high';
  return 'auto';
}

function paintThink(){
  const sel = $('selThink');
  sel.value = thinkMode();
  sel.title = sel.value === 'auto'
    ? 'Thinking: nothing is sent, the server decides (DeepSeek: on, high effort)'
    : sel.value === 'off' ? 'Thinking is off' : 'Thinking is on, effort: ' + sel.value;
}

async function setThinking(mode){
  if (!config) return;
  if (controller){ toast('Stop the current stream first', 'warn'); paintThink(); return; }
  const fields = {
    thinking: mode === 'auto' ? null : mode !== 'off',
    reasoning_effort: mode === 'auto' || mode === 'off' ? null : mode,
  };
  try {
    const res = await fetch('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile: config.active_profile, fields }),
    });
    const c = await res.json();
    if (!res.ok) throw new Error(c.error || res.status);
    config = c;
    logEvent('info', 'Thinking: ' + mode + ' (profile ' + config.active_profile + ')');
  } catch (e){
    logEvent('error', 'Changing thinking failed: ' + e.message);
    toast('Could not change thinking', 'error');
  }
  paintThink();
}
$('selThink').onchange = e => setThinking(e.target.value);

function fillForm(){
  if (!config) return;
  const p = config.profiles[editingProfile] || {};
  FIELDS.forEach(k => { $(k).value = p[k] === null || p[k] === undefined ? '' : p[k]; });
  $('api_key').value = '';
  $('api_key').placeholder = p.api_key_set
    ? 'Saved (' + p.api_key_hint + ') – leave blank to keep'
    : 'Paste your API key';
}

function formBody(){
  const body = { profile: editingProfile };
  FIELDS.forEach(k => body[k] = $(k).value);
  if ($('api_key').value.trim()) body.api_key = $('api_key').value.trim();
  return body;
}

async function loadConfig(){
  const c = await (await fetch('/api/config')).json();
  config = c;
  editingProfile = c.active_profile || 'A';
  paintProfileSwitcher();
  fillForm();
  if (!c.config_exists) $('panel').classList.add('open');
  return c;
}

async function switchProfile(letter){
  if (!config || config.active_profile === letter) return;
  if (controller) { toast('Stop the current stream first', 'warn'); return; }
  try {
    const res = await fetch('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ active_profile: letter })
    });
    const c = await res.json();
    if (!res.ok) throw new Error(c.error || res.status);
    config = c;
    editingProfile = letter;
    paintProfileSwitcher();
    fillForm();
    refreshIdleRail();
    const p = activeProfile();
    const label = p.model ? (p.model + ' @ ' + (p.base_url || '')) : (p.base_url || '');
    logEvent('info', 'Switched to profile ' + letter + (label ? ' — ' + label : ''));
    toast('Profile ' + letter + (p.model ? ' · ' + p.model : ''), 'success');
    setStatus('', 'Not tested');
    setSpeed('');
  } catch (e){
    logEvent('error', 'Profile switch failed: ' + e.message);
    toast('Profile switch failed', 'error');
  }
}

async function toggleSystemPrompt(){
  if (!config) return;
  if (controller) { toast('Stop the current stream first', 'warn'); return; }
  const next = !sysEnabled();
  try {
    const res = await fetch('/api/config', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ system_prompt_enabled: next })
    });
    const c = await res.json();
    if (!res.ok) throw new Error(c.error || res.status);
    config = c;
    paintSysToggle();
    refreshIdleRail();
    const hasText = !!(activeProfile().system_prompt || '').trim();
    logEvent('info', 'System prompt ' + (next ? 'enabled' : 'disabled'));
    if (next){
      toast(hasText ? 'System prompt enabled' : 'System prompt enabled (none set for profile ' + config.active_profile + ')',
            hasText ? 'success' : 'warn');
    } else {
      toast('System prompt disabled', 'warn');
    }
  } catch (e){
    logEvent('error', 'System prompt toggle failed: ' + e.message);
    toast('Could not toggle system prompt', 'error');
  }
}

$('btnSys').onclick = toggleSystemPrompt;
for (const l of PROFILE_LETTERS){
  $('prof' + l).onclick = () => switchProfile(l);
  $('settingsProf' + l).onclick = () => { editingProfile = l; paintProfileSwitcher(); fillForm(); };
}

$('btnSettings').onclick = () => {
  $('panel').classList.toggle('open');
  if ($('panel').classList.contains('open')){
    editingProfile = (config && config.active_profile) || 'A';
    paintProfileSwitcher();
    fillForm();
  }
};
$('btnClose').onclick = () => $('panel').classList.remove('open');

$('btnSave').onclick = async () => {
  $('saveMsg').textContent = 'Saving…';
  try {
    const res = await fetch('/api/config', {
      method:'PUT',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify(formBody())
    });
    const c = await res.json();
    if (!res.ok) throw new Error(c.error || res.status);
    config = c;
    paintProfileSwitcher();
    fillForm();
    $('saveMsg').textContent = 'Saved ✓';
    logEvent('save', 'Settings saved (profile ' + editingProfile + ')', { model: c.profiles[editingProfile].model });
    toast('Profile ' + editingProfile + ' saved', 'success');
    refreshIdleRail();
  } catch (e){
    $('saveMsg').textContent = 'Save failed: ' + e.message;
    logEvent('error', 'Settings save failed: ' + e.message);
    toast('Save failed', 'error');
  }
  setTimeout(() => { $('saveMsg').textContent = ''; }, 3000);
};

$('btnClearKey').onclick = async () => {
  const res = await fetch('/api/config', {
    method:'PUT',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ profile: editingProfile, clear_api_key: true })
  });
  const c = await res.json();
  config = c;
  paintProfileSwitcher();
  fillForm();
  $('saveMsg').textContent = 'Key cleared';
  logEvent('save', 'API key cleared (profile ' + editingProfile + ')');
  toast('API key cleared', 'warn');
  setTimeout(() => { $('saveMsg').textContent = ''; }, 3000);
};

$('btnTest').onclick = async () => {
  $('btnTest').disabled = true;
  setStatus('busy', 'Testing…');
  logEvent('request', 'Testing connection (profile ' + editingProfile + ')', {});
  try {
    const b = formBody();
    const res = await fetch('/api/test', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({
        profile: b.profile,
        base_url: b.base_url,
        api_key: b.api_key || '',
        model: b.model
      })
    });
    const r = await res.json();
    setStatus(r.ok ? 'ok' : 'error', r.message);
    logEvent(r.ok ? 'done' : 'error', 'Test: ' + r.message, r);
    toast(r.ok ? 'Connected · ' + (r.latency_ms ?? '?') + ' ms' : 'Connection failed', r.ok ? 'success' : 'error');
  } catch (e){
    setStatus('error', 'Test failed: ' + e.message);
    logEvent('error', 'Test failed: ' + e.message);
    toast('Test failed', 'error');
  } finally {
    $('btnTest').disabled = false;
  }
};

// ============================================================
// Markdown & Code Copy
// ============================================================
function esc(s){ return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function inline(t){
  return esc(t)
    .replace(/`([^`\n]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\n/g, '<br>');
}
function md(src){
  const re = /```([\w+-]*)\n?([\s\S]*?)(```|$)/g;
  let out = '', last = 0, m;
  while ((m = re.exec(src)) !== null){
    out += inline(src.slice(last, m.index));
    out += '<div class="code-block-wrapper">' +
           '<button class="code-copy-btn top" onclick="copyCode(this)">Copy</button>' +
           '<pre><code>' + esc(m[2]) + '</code></pre>' +
           '<button class="code-copy-btn bottom" onclick="copyCode(this)">Copy</button>' +
           '</div>';
    last = re.lastIndex;
  }
  return out + inline(src.slice(last));
}

async function copyCode(btn){
  const wrapper = btn.closest('.code-block-wrapper');
  if (!wrapper) return;
  const code = wrapper.querySelector('code');
  if (!code) return;
  try {
    await navigator.clipboard.writeText(code.textContent);
    const btns = wrapper.querySelectorAll('.code-copy-btn');
    btns.forEach(b => {
      b.textContent = 'Copied!';
      b.classList.add('copied');
    });
    setTimeout(() => {
      btns.forEach(b => {
        b.textContent = 'Copy';
        b.classList.remove('copied');
      });
    }, 1500);
  } catch {
    toast('Failed to copy code', 'warn');
  }
}

// ============================================================
// Messages
// ============================================================
function nearBottom(){ return log.scrollHeight - log.scrollTop - log.clientHeight < 80; }
function scrollDown(){ log.scrollTop = log.scrollHeight; }
const byId = id => history.findIndex(m => m.id === id);
const rowOf = id => wrap.querySelector('.row[data-id="' + id + '"]');

function updateEmptyState(){ log.classList.toggle('is-empty', history.length === 0); }
function refreshUI(){ updateEmptyState(); refreshIdleRail(); }

function wireMessages(extra){
  const out = history
    .filter(m => !m.pending && !m.hidden)
    .map(wireMsg);
  if (extra) out.push(extra);
  return out;
}

function setBubble(bub, m){
  const content = getMsgContent(m);
  if (m.role === 'assistant'){ bub.innerHTML = md(content); return; }
  bub.textContent = content;
  const atts = getAttachments(m);
  if (atts.length) bub.prepend(attachmentList(atts));
}

function actBtn(parent, label, fn, cls){
  const b = document.createElement('button');
  b.type = 'button'; b.textContent = label; b.onclick = fn;
  if (cls) b.className = cls;
  parent.appendChild(b);
  return b;
}

// Fold-out box with the model's reasoning, between the label and the reply.
function paintReasoning(row, text){
  let box = row.querySelector('.reasoning');
  if (!text){ if (box) box.remove(); return null; }
  if (!box){
    box = document.createElement('details');
    box.className = 'reasoning';
    box.append(document.createElement('summary'), document.createElement('div'));
    box.firstChild.textContent = 'Thinking';
    row.querySelector('.msg-label').after(box);
  }
  box.lastChild.textContent = text;
  return box;
}

function updateRowHeader(row, m){
  const label = row.querySelector('.msg-label');
  if (!label) return;
  label.innerHTML = '';
  const version = m.versions && m.versions.length ? m.versions[activeIdx(m)] : null;
  paintReasoning(row, (version && version.reasoning) || '');
  
  const textSpan = document.createElement('span');
  textSpan.textContent = m.role === 'user' ? 'You' : 'Assistant';
  label.appendChild(textSpan);

  const versions = m.versions || [];
  if (versions.length > 1){
    const activeIdxVal = activeIdx(m);
    const versionCtrl = document.createElement('div');
    versionCtrl.className = 'version-ctrl';

    const prevBtn = document.createElement('button');
    prevBtn.textContent = '‹';
    prevBtn.title = 'Previous version';
    prevBtn.disabled = activeIdxVal <= 0;
    prevBtn.onclick = (e) => { e.stopPropagation(); switchVersion(m.id, activeIdxVal - 1); };

    const versionText = document.createElement('span');
    versionText.className = 'version-text';
    versionText.textContent = `${activeIdxVal + 1}/${versions.length}`;

    const nextBtn = document.createElement('button');
    nextBtn.textContent = '›';
    nextBtn.title = 'Next version';
    nextBtn.disabled = activeIdxVal >= versions.length - 1;
    nextBtn.onclick = (e) => { e.stopPropagation(); switchVersion(m.id, activeIdxVal + 1); };

    versionCtrl.append(prevBtn, versionText, nextBtn);
    label.appendChild(versionCtrl);
  }

  if (m.hidden){
    const badge = document.createElement('span');
    badge.className = 'hidden-badge';
    badge.textContent = '[Hidden from API]';
    label.appendChild(badge);
  }
}

// Switch the active version of a message. The conversation that followed the
// old version is parked on it, and the conversation that followed the new
// version is restored below the message.
function switchVersion(id, newIdx){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const m = history[i];
  if (!m.versions || newIdx < 0 || newIdx >= m.versions.length) return;
  const oldIdx = activeIdx(m);
  if (newIdx === oldIdx) return;

  const oldTail = parkTail(i);                   // detaches rows data after i, stores on old version
  const nv = m.versions[newIdx];
  let newTail;
  if (Array.isArray(nv.tail)){
    newTail = nv.tail;
  } else {
    // legacy version with no stored branch: inherit a copy of the current follow-ups
    newTail = cloneMsgs(oldTail);
  }
  delete nv.tail;
  m.active_version = newIdx;
  history.push(...newTail);

  const row = rowOf(id);
  if (row){
    dropRowsAfter(row);
    appendRows(newTail);
    const bub = row.querySelector('.msg');
    setBubble(bub, m);
    updateRowHeader(row, m);
    const meta = nv.meta;
    if (meta) showRowMeta(m, meta.tokens, meta.duration, meta.ttft);
    else {
      const metaEl = row.querySelector('.msg-meta');
      if (metaEl) metaEl.style.display = 'none';
    }
  }

  logEvent('info', 'Switched message (ID ' + id + ') to version ' + (newIdx + 1) + '/' + m.versions.length +
                   ' — ' + newTail.length + ' follow-up message(s) restored');
  setHint('', '');
  scheduleSave();
  refreshUI();
}

function metaLine(meta){
  const s = (meta.duration || 0) / 1000;
  const tps = s > 0 ? ((meta.tokens || 0) / s).toFixed(1) : '—';
  const ttft = meta.ttft ? (meta.ttft / 1000).toFixed(2) + 's' : '—';
  return (meta.tokens || 0) + ' tok · ' + s.toFixed(2) + 's · ' + tps + ' tok/s · TTFT ' + ttft;
}

function makeRow(m){
  const row = document.createElement('div');
  row.className = 'row ' + m.role + (m.hidden ? ' msg-hidden' : '');
  row.dataset.id = m.id;

  const label = document.createElement('div');
  label.className = 'msg-label';
  row.appendChild(label);
  updateRowHeader(row, m);

  const bub = document.createElement('div');
  bub.className = 'msg ' + m.role;
  setBubble(bub, m);
  row.appendChild(bub);

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  meta.style.display = 'none';
  if (m.versions && m.versions.length && !m.pending){
    const av = m.versions[activeIdx(m)];
    if (av && av.meta && av.meta.tokens){
      meta.textContent = metaLine(av.meta);
      meta.style.display = '';
    }
  }
  row.appendChild(meta);

  const act = document.createElement('div');
  act.className = 'actions';
  if (m.role === 'user'){
    actBtn(act, 'Edit', () => startEdit(m.id));
    actBtn(act, 'Resend', () => resendFrom(m.id));
  } else {
    actBtn(act, 'Regenerate', () => regenerateAt(m.id));
    actBtn(act, 'Best of ' + PICK_N, () => pickOfN({ targetMsg: m }));
    actBtn(act, 'Continue', () => continueMessage(m.id));
    actBtn(act, 'Refine', () => refineMessage(m.id));
    actBtn(act, 'Edit', () => startEdit(m.id));
  }
  actBtn(act, m.hidden ? 'Unhide' : 'Hide', () => toggleHide(m.id), m.hidden ? 'active-toggle' : '');
  actBtn(act, 'Copy', async ev => {
    const b = ev.currentTarget;
    try {
      await navigator.clipboard.writeText(getMsgContent(m));
      b.textContent = 'Copied'; setTimeout(() => { b.textContent = 'Copy'; }, 1200);
    } catch { toast('Copy failed', 'warn'); }
  });
  actBtn(act, 'Delete', () => deleteMsg(m.id), 'danger');
  row.appendChild(act);
  return row;
}

function toggleHide(id){
  const i = byId(id);
  if (i < 0) return;
  const m = history[i];
  m.hidden = !m.hidden;
  const row = rowOf(id);
  if (row){
    row.classList.toggle('msg-hidden', !!m.hidden);
    updateRowHeader(row, m);
    const act = row.querySelector('.actions');
    if (act){
      const hideBtn = Array.from(act.querySelectorAll('button')).find(b => b.textContent === 'Hide' || b.textContent === 'Unhide');
      if (hideBtn){
        hideBtn.textContent = m.hidden ? 'Unhide' : 'Hide';
        hideBtn.classList.toggle('active-toggle', !!m.hidden);
      }
    }
  }
  logEvent('info', (m.hidden ? 'Hidden message from API' : 'Unhidden message for API') + ' (ID ' + id + ')');
  toast(m.hidden ? 'Message hidden from API' : 'Message included in API', 'info', 1600);
  scheduleSave();
  refreshIdleRail();
}

function showRowMeta(m, tokens, durationMs, ttftMs){
  const row = rowOf(m.id);
  if (!row) return;
  const meta = row.querySelector('.msg-meta');
  if (!meta) return;
  meta.textContent = metaLine({ tokens, duration: durationMs, ttft: ttftMs });
  meta.style.display = '';
}

function addError(text){
  tabFailed = true;
  if (tabState !== 'busy') setTabState('error');
  const row = document.createElement('div');
  row.className = 'row error';
  const d = document.createElement('div');
  d.className = 'msg error';
  d.textContent = text;
  row.appendChild(d);
  wrap.appendChild(row);
  refreshUI();
  scrollDown();
}

function deleteMsg(id){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const many = history[i].versions && history[i].versions.length > 1;
  if (!confirmDelete('Delete this message' + (many ? ' and all its versions' : '') + '? This cannot be undone.')) return;
  history.splice(i, 1);
  const row = rowOf(id);
  if (row) row.remove();
  refreshUI();
  setHint('', '');
  scheduleSave();
}

// Resend a user message. This creates a NEW version of that message (so the
// counter shows e.g. 2/2) and keeps the previous version + everything that
// followed it, which you can get back with the ‹ › buttons.
function resendFrom(id, newText, newAtts){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const m = history[i];
  const row = rowOf(id);

  if (m.role === 'user'){
    const text = newText !== undefined ? newText : getMsgContent(m);
    const atts = (newAtts !== undefined ? newAtts : getAttachments(m)).slice();
    const parked = parkTail(i);
    if (row) dropRowsAfter(row);
    addMsgVersion(m, text, null, atts);
    if (row){
      setBubble(row.querySelector('.msg'), m);
      updateRowHeader(row, m);
    }
    logEvent('info', 'Resend: new version ' + m.versions.length + '/' + m.versions.length +
                     ' (kept ' + parked.length + ' follow-up message(s) on the previous version)');
  } else {
    if (row) dropRowsAfter(row);
    history.length = i + 1;
  }
  refreshUI();
  scheduleSave();
  generate();
}

function regenerateAt(id){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  if (i === 0){ setHint('Nothing before this message to regenerate from.', ''); return; }
  
  const m = history[i];
  if (m.role === 'assistant'){
    const row = rowOf(id);
    parkTail(i);                         // keep anything after it on the old version
    if (row) dropRowsAfter(row);
    generate({ targetMsg: m });
  } else {
    resendFrom(id);
  }
}

function startEdit(id){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const m = history[i], row = rowOf(id);
  if (row.classList.contains('editing')) return;
  const bub = row.querySelector('.msg'), act = row.querySelector('.actions');
  row.classList.add('editing');
  bub.style.display = 'none'; act.style.display = 'none';

  const box = document.createElement('div');
  box.className = 'editbox';
  const ta = document.createElement('textarea');
  ta.value = getMsgContent(m);
  const bar = document.createElement('div');
  bar.className = 'editbar';
  let atts = getAttachments(m).slice();
  const files = document.createElement('div');
  const paintFiles = () => files.replaceChildren(attachmentList(atts, k => { atts.splice(k, 1); paintFiles(); }));
  paintFiles();
  box.append(files, ta, bar);
  row.appendChild(box);

  const close = () => { box.remove(); row.classList.remove('editing'); bub.style.display = ''; act.style.display = ''; };
  const save = () => {
    if (!ta.value.trim() && !atts.length){ ta.focus(); return false; }
    setMsgContent(m, ta.value);
    const v = m.versions[activeIdx(m)];
    delete v.attachments;
    withAttachments(v, atts);
    setBubble(bub, m);
    updateRowHeader(row, m);
    scheduleSave();
    refreshIdleRail();
    return true;
  };
  // "Save & resend" on a user message creates a NEW version with the edited text.
  const saveAsNewVersionAndResend = () => {
    const text = ta.value;
    if (!text.trim() && !atts.length){ ta.focus(); return; }
    close();
    resendFrom(id, text, atts);
  };
  actBtn(bar, 'Cancel', close);
  actBtn(bar, 'Save', () => { if (save()) close(); }, 'primary');
  if (m.role === 'user'){
    actBtn(bar, 'Save & resend', saveAsNewVersionAndResend, 'primary');
  }
  ta.addEventListener('keydown', e => {
    if (e.key === 'Escape') close();
    else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)){
      if (m.role === 'user') saveAsNewVersionAndResend();
      else if (save()) close();
    }
  });
  ta.style.height = Math.min(Math.max(ta.scrollHeight, 90), 400) + 'px';
  ta.focus();
}

// ============================================================
// Refine
// ============================================================
function parseEdits(buffer){
  const re = /<edit>\s*<old>([\s\S]*?)<\/old>\s*<new>([\s\S]*?)<\/new>\s*<\/edit>/g;
  const edits = [];
  let m, lastEnd = 0;
  while ((m = re.exec(buffer)) !== null){
    edits.push({ old: m[1], new: m[2] });
    lastEnd = re.lastIndex;
  }
  return { edits, rest: buffer.slice(lastEnd) };
}

function applyOneEdit(content, e){
  if (!e.old) return { content, applied: false, reason: 'empty-old' };
  let idx = content.indexOf(e.old);
  if (idx < 0){
    const t = e.old.trim();
    if (t) idx = content.indexOf(t);
    if (idx < 0) return { content, applied: false, reason: 'no-match' };
    return { content: content.slice(0, idx) + e.new + content.slice(idx + t.length), applied: true };
  }
  return { content: content.slice(0, idx) + e.new + content.slice(idx + e.old.length), applied: true };
}

// Create a new version of an assistant message whose follow-up messages stay in
// place, while the previous version keeps its own copy of those follow-ups.
function addRefinedVersion(m, text){
  const i = byId(m.id);
  if (i >= 0){
    const idx = activeIdx(m);
    m.versions[idx].tail = cloneMsgs(history.slice(i + 1));
  }
  addMsgVersion(m, text);
}

function refineMessage(id){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const m = history[i];
  if (m.role !== 'assistant') return;
  const row = rowOf(id);
  if (row.querySelector('.refinebox')) return;

  const box = document.createElement('div');
  box.className = 'refinebox';
  const ta = document.createElement('textarea');
  ta.placeholder = 'What should change? e.g. "make it 30% shorter", "switch tone to casual", "rename topic A to B"';
  const bar = document.createElement('div');
  bar.className = 'editbar';
  box.append(ta, bar);
  row.appendChild(box);

  const close = () => box.remove();
  actBtn(bar, 'Cancel', close);
  actBtn(bar, 'Apply', () => {
    const v = ta.value.trim();
    if (!v) { ta.focus(); return; }
    close();
    doRefine(id, v);
  }, 'primary');
  ta.addEventListener('keydown', e => {
    if (e.key === 'Escape') close();
    else if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { bar.querySelector('button.primary').click(); }
  });
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight + 4, 200) + 'px';
  ta.focus();
}

async function doRefine(id, instruction){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const m = history[i];
  const row = rowOf(id);
  const bub = row.querySelector('.msg');
  const base = getMsgContent(m);

  const prior = history.slice(0, i)
    .filter(x => !x.pending && !x.hidden)
    .map(wireMsg);

  const estSent = estimateSentTokens([...prior, { role: 'user', content: instruction }, { role: 'assistant', content: base }]);
  setRail({
    speed: '—', sent: String(estSent), recv: '0',
    eta: '…', etaSub: 'refining', progress: 0, state: 'streaming',
  });
  logEvent('request', 'Refine request (profile ' + config.active_profile + ') — ' + estSent + ' est. tok in', { instruction });

  const tStart = performance.now();
  let count = 0, applied = 0, skipped = 0, buffer = '', working = base, noChange = false;
  let pendingPaint = false, hadError = false;

  const paint = () => {
    if (working !== base) bub.innerHTML = md(working);
    if (nearBottom()) scrollDown();
    updateTOC();
  };
  const schedule = () => {
    if (pendingPaint) return;
    pendingPaint = true;
    requestAnimationFrame(() => { pendingPaint = false; paint(); });
  };

  controller = new AbortController();
  setBusy(true);
  try {
    const res = await fetch('/api/refine', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ original: base, instruction, history: prior }),
      signal: controller.signal,
    });
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);

    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let sseBuf = '';
    outer: for (;;){
      const { done, value } = await reader.read();
      if (done) break;
      sseBuf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = sseBuf.indexOf('\n\n')) >= 0){
        const ev = sseBuf.slice(0, idx).trim();
        sseBuf = sseBuf.slice(idx + 2);
        if (!ev.startsWith('data:')) continue;
        const data = ev.slice(5).trim();
        if (data === '[DONE]') break outer;
        let j; try { j = JSON.parse(data) } catch { continue }
        if (j.error){
          hadError = true;
          const em = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          addError('Refine: ' + em);
          logEvent('error', 'Refine upstream error: ' + em);
          continue;
        }
        const delta = j.choices && j.choices[0] && j.choices[0].delta;
        if (!delta || !delta.content) continue;

        count++;
        buffer += delta.content;
        const { edits, rest } = parseEdits(buffer);
        if (edits.length){
          buffer = rest;
          for (const e of edits){
            if (!e.old && !e.new){ noChange = true; continue; }
            const r = applyOneEdit(working, e);
            if (r.applied){
              working = r.content;
              applied++;
              logEvent('stream', 'Edit #' + applied + ' applied (−' + e.old.length + ' / +' + e.new.length + ' chars)');
              schedule();
            } else {
              skipped++;
              logEvent('info', 'Edit #' + (applied + skipped) + ' skipped (' + r.reason + '): "' + e.old.slice(0, 40) + '…"');
            }
          }
        }

        const el = (performance.now() - tStart) / 1000;
        setRail({
          speed: el > 0.05 ? (count / el).toFixed(1) : '…',
          recv: String(count),
          eta: '…', etaSub: 'streaming diff',
          progress: Math.min(99, applied * 15),
        });
      }
    }
  } catch (err){
    if (err.name !== 'AbortError'){
      hadError = true;
      addError('Refine failed: ' + err.message);
      logEvent('error', 'Refine failed: ' + err.message);
      toast('Refine failed', 'error');
    } else {
      hadError = true;
      logEvent('info', 'Refine aborted by user');
    }
  } finally {
    const dur = (performance.now() - tStart) / 1000;
    bub.innerHTML = md(working);

    if (working !== base){
      addRefinedVersion(m, working);
      updateRowHeader(row, m);
      scheduleSave();
      setRail({ state: 'done', eta: dur.toFixed(2) + 's', etaSub: 'total', progress: 100 });
      logEvent('done', 'Refined in ' + dur.toFixed(2) + 's — ' + applied + ' edit(s)' +
                       (skipped ? ', ' + skipped + ' skipped' : '') + ', ' + count + ' output tokens');
      toast('Refined — ' + applied + ' edit' + (applied === 1 ? '' : 's'), 'success');
    } else if (noChange){
      setRail({ state: null });
      toast('No changes needed', 'info');
      logEvent('done', 'Model reported no change in ' + dur.toFixed(2) + 's');
    } else if (!hadError){
      const raw = buffer.trim();
      if (raw.length > 40 && !raw.includes('<edit')){
        const ok = confirm(
          'The model did not emit a diff. Replace the entire message with its response?\n\n' +
          'Preview (first 300 chars):\n' + raw.slice(0, 300) + (raw.length > 300 ? '…' : '')
        );
        if (ok){
          addRefinedVersion(m, raw);
          bub.innerHTML = md(getMsgContent(m));
          updateRowHeader(row, m);
          scheduleSave();
          setRail({ state: 'done', eta: dur.toFixed(2) + 's', etaSub: 'total (fallback)', progress: 100 });
          logEvent('done', 'Refined (fallback full-replace) in ' + dur.toFixed(2) + 's');
          toast('Replaced (fallback)', 'warn');
        } else {
          setRail({ state: null });
          logEvent('info', 'Fallback declined by user');
        }
      } else {
        setRail({ state: null });
        toast('No edits applied', 'warn');
        logEvent('info', 'Refine produced no usable edits');
      }
    } else {
      setRail({ state: null });
    }
    controller = null;
    setBusy(false);
    updateTOC();
    focusComposer();
  }
}

// ============================================================
// Composer
// ============================================================
function setHint(left, right){
  $('hintLeft').textContent = left || '';
  $('hintRight').textContent = right || '';
}
// Coloured square on the favicon: generating / finished / failed.
const TAB_COLORS = { busy: '#f97316', done: '#22c55e', error: '#ef4444' };
let tabState = '';
let tabFailed = false;        // an error was shown since generating started
const favicon = document.querySelector('link[rel="icon"]');
const faviconImg = new Image();
faviconImg.onload = () => paintFavicon();
faviconImg.src = '/favicon.ico';

function paintFavicon(){
  let href = '/favicon.ico', type = 'image/x-icon';
  const color = TAB_COLORS[tabState];
  if (color && faviconImg.complete && faviconImg.naturalWidth){
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const g = c.getContext('2d');
    g.drawImage(faviconImg, 0, 0, 64, 64);
    g.fillStyle = '#fff';                 // thin border so it stands out on the icon
    g.fillRect(32, 32, 32, 32);
    g.fillStyle = color;
    g.fillRect(36, 36, 28, 28);
    href = c.toDataURL('image/png'); type = 'image/png';
  }
  favicon.type = type;
  favicon.href = href;
}

function setTabState(state){
  tabState = state;
  paintFavicon();
}

// Coming back to the tab means the finished reply has been seen: clear the green square.
function clearDoneMark(){
  if (tabState === 'done' && !document.hidden) setTabState('');
}
window.addEventListener('focus', clearDoneMark);
document.addEventListener('visibilitychange', clearDoneMark);

function setBusy(b){
  if (b){ tabFailed = false; setTabState('busy'); }
  else if (tabState === 'busy') setTabState(tabFailed ? 'error' : 'done');
  $('btnSend').disabled = b;
  $('btnMulti').disabled = b;
  $('btnStop').style.display = b ? '' : 'none';
  document.body.classList.toggle('busy', b);
}
input.addEventListener('input', () => {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 200) + 'px';
});
input.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing){ e.preventDefault(); $('form').requestSubmit(); }
});
$('btnStop').onclick = () => {
  if (pickSession && pickSession.generating) pickSession.stopped = true;
  if (controller) controller.abort();
};

$('form').addEventListener('submit', e => {
  e.preventDefault();
  if (controller) return;
  if (filesLoading){ toast('Still reading your file, try again in a second', 'warn'); return; }
  const text = input.value.trim();
  if (!text && !draftFiles.length){
    if (history.length && history[history.length - 1].role === 'user') generate();
    return;
  }
  input.value = ''; input.style.height = 'auto';
  const m = newUserMsg(text, takeDraftFiles());
  history.push(m);
  wrap.appendChild(makeRow(m));
  refreshUI();
  scrollDown();
  ensureChatId();
  scheduleSave();
  generate();
});

// ============================================================
// Greeting starter (new-chat screen)
// ============================================================
const GREET_KEY = 'llm-chat-greetings-v1';
const GREET_VER = 2;
const GREET_DEFAULT_TEXTS = [
  'She introduces herself',
  'She teases {{user}}',
  "She pats {{user}}'s head",
  'You think of one',
];
const GREET_DEFAULT_STYLE = 'simpler language, 2 paragraphs';
const GREET_LEAD = 'Please in the same style and length as the example, not shorter:';
const GREET_DEFAULT_EXAMPLE =
  '*The late afternoon sun slanted through the living room windows, casting a warm glow over Rio\'s petite form as she lounged on the couch. She was humming softly to herself, one hand absently playing with the ends of her long chestnut hair. {{user}} watched her from his perch in the armchair, his gaze tracing the delicate curve of her neck, the slope of her bare shoulder peeking out from her oversized sweater.*\n\n"Hey {{user}}," *Rio said suddenly, her voice cutting through the lazy silence. She turned to face him, tucking her legs up beneath her.* "Do you ever think about how weird it is that we\'re still such good friends, even though I like girls and you\'re a guy?" *She tilted her head, studying him with those intense hazel eyes.* "I mean, most guys would probably be weirded out by their lesbian bestie, but not you. You\'re just... comfortable. With me. In a way that\'s kinda rare, you know?"';

let greet = {
  profile: '',
  texts: GREET_DEFAULT_TEXTS.slice(),
  style: GREET_DEFAULT_STYLE,
  example: GREET_DEFAULT_EXAMPLE,
};

function loadGreet(){
  try {
    const s = JSON.parse(localStorage.getItem(GREET_KEY));
    if (s && typeof s === 'object'){
      if (typeof s.profile === 'string') greet.profile = s.profile;
      if (Array.isArray(s.texts)){
        for (let i = 0; i < 4; i++){
          if (typeof s.texts[i] === 'string') greet.texts[i] = s.texts[i];
        }
      }
      // style/example saved by an older version are ignored so the built-in defaults apply
      if (s.ver === GREET_VER){
        if (typeof s.style === 'string') greet.style = s.style;
        if (typeof s.example === 'string') greet.example = s.example;
      }
    }
  } catch {}
}
function saveGreet(){
  if (tempChat) return;
  try { localStorage.setItem(GREET_KEY, JSON.stringify(Object.assign({ ver: GREET_VER }, greet))); } catch {}
}

function buildGreetPrompt(which){
  // which: 0..3 = a single greeting, 'all' = all four in one message
  const profile = greet.profile.trim();
  const style = greet.style.trim();
  const example = greet.example.trim();
  const texts = greet.texts.map(t => t.trim());
  let out = 'Character profile:\n' + profile + '\n\n';
  if (which === 'all'){
    out += 'Can you make 4 greetings for me?' + (style ? ' ' + style : '') + '\n';
    texts.forEach((t, i) => { out += (i + 1) + '. ' + t + '\n'; });
  } else {
    out += 'Can you make a greeting for me?' + (style ? ' ' + style : '') + '\n';
    out += texts[which] + '\n';
  }
  out += '\n' + GREET_LEAD;
  if (example) out += '\nGreeting example:\n\n' + example;
  return out.trim();
}

function sendGreeting(which){
  if (controller) return;
  if (history.length) return;
  if (!greet.profile.trim()){
    toast('Paste a character profile first', 'warn');
    $('gProfile').focus();
    return;
  }
  if (which !== 'all' && !greet.texts[which].trim()){
    toast('That greeting box is empty', 'warn');
    $('gText' + which).focus();
    return;
  }
  if (which === 'all' && greet.texts.some(t => !t.trim())){
    toast('One of the four greeting boxes is empty', 'warn');
    return;
  }
  const text = buildGreetPrompt(which);
  const m = { id: nextId++, role: 'user', versions: [{ content: text, meta: null }], active_version: 0 };
  history.push(m);
  wrap.appendChild(makeRow(m));
  refreshUI();
  scrollDown();
  ensureChatId();
  scheduleSave();
  logEvent('info', which === 'all' ? 'Greeting starter: all 4 greetings' : 'Greeting starter: greeting ' + (which + 1));
  generate();
}

function updateGreetNote(){
  const n = $('gNote');
  if (!n) return;
  const hasProfile = !!greet.profile.trim();
  n.textContent = hasProfile
    ? 'Sent as: character profile + "Can you make 4 greetings for me? ..." + the greeting boxes + example.'
    : 'Paste a character profile above to enable the buttons.';
}

function initGreetings(){
  loadGreet();
  const grid = $('greetGrid');
  grid.innerHTML = '';
  for (let i = 0; i < 4; i++){
    const card = document.createElement('div');
    card.className = 'greet-card';

    const head = document.createElement('div');
    head.className = 'greet-card-head';
    const num = document.createElement('span');
    num.className = 'greet-num';
    num.textContent = String(i + 1);
    const sp = document.createElement('span');
    sp.className = 'spacer';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'primary';
    btn.id = 'gBtn' + i;
    btn.textContent = 'Generate';
    btn.title = 'Generate greeting ' + (i + 1) + ' with the character profile, style line and example';
    btn.onclick = () => sendGreeting(i);
    head.append(num, sp, btn);

    const ta = document.createElement('textarea');
    ta.id = 'gText' + i;
    ta.rows = 2;
    ta.spellcheck = false;
    ta.value = greet.texts[i];
    ta.addEventListener('input', () => { greet.texts[i] = ta.value; saveGreet(); });

    card.append(head, ta);
    grid.appendChild(card);
  }

  const prof = $('gProfile'), style = $('gStyle'), example = $('gExample');
  prof.value = greet.profile;
  style.value = greet.style;
  example.value = greet.example;
  prof.addEventListener('input', () => { greet.profile = prof.value; saveGreet(); updateGreetNote(); });
  style.addEventListener('input', () => { greet.style = style.value; saveGreet(); });
  example.addEventListener('input', () => { greet.example = example.value; saveGreet(); });

  $('gAll').onclick = () => sendGreeting('all');
  $('gResetTexts').onclick = () => {
    greet.texts = GREET_DEFAULT_TEXTS.slice();
    for (let i = 0; i < 4; i++) $('gText' + i).value = greet.texts[i];
    saveGreet();
    toast('Greetings reset', 'info', 1500);
  };
  $('gResetStyle').onclick = () => {
    greet.style = GREET_DEFAULT_STYLE;
    greet.example = GREET_DEFAULT_EXAMPLE;
    style.value = greet.style;
    example.value = greet.example;
    saveGreet();
    toast('Style & example restored', 'info', 1500);
  };
  updateGreetNote();
}

// ============================================================
// ComfyUI character tags (new-chat screen)
// ============================================================
const TAG_KEY = 'llm-chat-comfy-tags-v1';
const TAG_DEFAULTS = {
  instr: 'Can you please give me the ComfyUI tags for creating the character I provided, like in the example below. Just create the character in normal clothes, standing.\n\n' +
    'Copy only the format of the example, the quality tags at the start and embedding:lazypos at the end. Take the appearance from my character text, not from the example. ' +
    'If the character is a child or teenager, leave out all body-shape tags.\n\n' +
    'Reply with only one comma-separated line inside a code block.',
  example: 'masterpiece, best quality, very aesthetic, absurdres, 1girl, elf, petite, small breasts, long silver hair, loose waves, emerald green eyes, pointed ears, fair skin with golden undertone, modern setting, living room, sitting on couch, leather armor, green and brown color scheme, hooded cloak, leather boots, bow across back, quiver of arrows, confident posture, blunt expression, sharp gaze, low angle shot, close view, detailed armor texture, forest aesthetic indoors, embedding:lazypos',
};
const tags = Object.assign({ profile: '' }, TAG_DEFAULTS);
const TAG_BOXES = { profile: 'tProfile', instr: 'tInstr', example: 'tExample' };

function saveTags(){
  if (tempChat) return;
  try { localStorage.setItem(TAG_KEY, JSON.stringify(tags)); } catch {}
}
function paintTags(){
  for (const [k, id] of Object.entries(TAG_BOXES)) $(id).value = tags[k];
}

function sendTags(){
  if (controller || history.length) return;
  if (!tags.profile.trim()){
    toast('Paste the character text first', 'warn');
    $('tProfile').focus();
    return;
  }
  const text = 'Character text:\n' + tags.profile.trim() + '\n\n' + tags.instr.trim() +
               '\n\nExample:\n' + tags.example.trim();
  const m = { id: nextId++, role: 'user', versions: [{ content: text, meta: null }], active_version: 0 };
  history.push(m);
  wrap.appendChild(makeRow(m));
  refreshUI();
  scrollDown();
  ensureChatId();
  scheduleSave();
  logEvent('info', 'ComfyUI tags requested');
  generate();
}

function initTags(){
  try {
    const saved = JSON.parse(localStorage.getItem(TAG_KEY));
    for (const k of Object.keys(TAG_BOXES)){
      if (saved && typeof saved[k] === 'string') tags[k] = saved[k];
    }
  } catch {}
  paintTags();
  for (const [k, id] of Object.entries(TAG_BOXES)){
    $(id).addEventListener('input', () => { tags[k] = $(id).value; saveTags(); });
  }
  $('tGo').onclick = sendTags;
  $('tClear').onclick = () => { tags.profile = ''; paintTags(); saveTags(); $('tProfile').focus(); };
  $('tReset').onclick = () => { Object.assign(tags, TAG_DEFAULTS); paintTags(); saveTags(); };
}

// ============================================================
// Chat persistence
// ============================================================
function genId(){
  if (crypto.randomUUID) return crypto.randomUUID();
  return Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 10);
}

function ensureChatId(){
  if (!currentChatId && !tempChat){
    currentChatId = genId();
    currentChatTitle = '';
    newChatFolder = folderFilter || '';      // a chat started while viewing a folder goes there
    try { localStorage.setItem('lastChatId', currentChatId); } catch {}
  }
}

function autoTitle(){
  const first = history.find(m => m.role === 'user' && !m.pending);
  if (!first) return 'Untitled';
  const t = msgLabel(first).replace(/\s+/g, ' ').trim();
  return (t.slice(0, 60) || 'Untitled') + (t.length > 60 ? '…' : '');
}

// Ask the model for a title. The style says which messages it reads and how.
async function requestTitle(list, style = 'first'){
  const messages = list.filter(m => !m.pending && !m.hidden)
    .map(m => ({ role: m.role, content: msgLabel(m) }));      // text only, no file data
  if (!messages.length) return '';
  const res = await fetch('/api/title', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, style }),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.status);
  return data.title || '';
}

// Save a title. With ifTitle it only replaces that exact old title.
async function storeTitle(id, title, ifTitle){
  if (currentChatId === id){
    if (saveTimer) await flushSave();
    currentChatTitle = title;
  }
  while (saveInFlight) await new Promise(r => setTimeout(r, 25));
  const res = await fetch('/api/chats/' + id, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title, if_title: ifTitle }),
  });
  if (!res.ok) throw new Error('HTTP ' + res.status);
  logEvent('save', 'Named the chat "' + title + '"');
  loadChatList();
}

// The ✨ button: name any saved chat on demand, whatever the setting says.
const namingChats = new Set();
async function autoNameChat(id, style){
  if (namingChats.has(id)) return;
  namingChats.add(id);
  renderChatList();
  try {
    let list = history;
    if (id !== currentChatId){
      const res = await fetch('/api/chats/' + id);
      if (!res.ok) throw new Error('HTTP ' + res.status);
      list = deserializeList((await res.json()).messages);
    }
    const title = await requestTitle(list, style);
    if (!title) throw new Error('the model returned no title');
    await storeTitle(id, title);
    toast('Renamed to "' + title + '"', 'success');
  } catch (e){
    logEvent('error', 'Naming the chat failed: ' + e.message);
    toast('Could not name the chat: ' + e.message, 'error', 4000);
  } finally {
    namingChats.delete(id);
    renderChatList();
  }
}

const NAME_STYLES = [
  ['first',  'First text',      'The first message and its reply'],
  ['last',   'Last text',       'The newest message and reply'],
  ['all',    'Summary of all',  'The whole conversation'],
  ['mine',   'My messages',     'Only what you wrote'],
  ['recent', 'Recent topic',    'The last few messages'],
  ['short',  'Very short',      '2 or 3 words'],
  ['emoji',  'With an emoji',   'A fitting emoji in front'],
  ['funny',  'Funny',           'A playful title'],
];
let nameChatId = null;

function openNameDialog(c){
  nameChatId = c.id;
  $('nameCurrent').textContent = 'Now: ' + (c.title || 'Untitled') + '. Base the new name on:';
  const revert = $('nameRevert');
  revert.disabled = !c.previous_title;
  revert.textContent = c.previous_title ? '↩ Revert to “' + c.previous_title + '”' : '↩ Nothing to revert yet';
  $('nameModal').classList.add('open');
}

$('nameOptions').append(...NAME_STYLES.map(([style, label, about]) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.dataset.style = style;
  const small = document.createElement('small');
  small.textContent = about;
  b.append(label, small);
  b.onclick = () => {
    $('nameModal').classList.remove('open');
    autoNameChat(nameChatId, style);
  };
  return b;
}));
$('nameClose').onclick = () => $('nameModal').classList.remove('open');

$('nameRevert').onclick = async () => {
  const id = nameChatId;
  $('nameModal').classList.remove('open');
  try {
    if (id === currentChatId && saveTimer) await flushSave();
    while (saveInFlight) await new Promise(r => setTimeout(r, 25));
    const res = await fetch('/api/chats/' + id, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revert_title: true }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.status);
    if (id === currentChatId) currentChatTitle = data.title;
    toast('Back to "' + data.title + '"', 'success');
    loadChatList();
  } catch (e){
    logEvent('error', 'Revert failed: ' + e.message);
    toast('Could not revert the name', 'error');
  }
};

// After the first reply, let the model name the chat. A name the user chose stays.
async function maybeAutoTitle(){
  if (!config || config.auto_title === false || !currentChatId) return;
  if (history.filter(m => m.role === 'assistant').length !== 1) return;
  const id = currentChatId;
  const fallback = autoTitle();
  if (currentChatTitle && currentChatTitle !== fallback) return;
  try {
    const title = await requestTitle(history);
    if (!title) return;
    if (currentChatId === id){
      if (currentChatTitle && currentChatTitle !== fallback) return;    // renamed meanwhile
    }
    await storeTitle(id, title, fallback);
  } catch (e){
    logEvent('error', 'Automatic title failed: ' + e.message);
  }
}

async function saveCurrentChat(){
  if (!currentChatId) return;
  if (saveInFlight){ saveQueued = true; return; }
  saveInFlight = true;
  try {
    if (!currentChatTitle) currentChatTitle = autoTitle();
    const messages = history
      .filter(m => !m.pending)
      .map(serializeMsg);
    const body = { title: currentChatTitle, messages };
    if (newChatFolder) body.folder = newChatFolder;
    const res = await fetch('/api/chats/' + currentChatId, {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body)
    });
    if (res.ok){
      if (body.folder) newChatFolder = '';
      logEvent('save', 'Saved "' + currentChatTitle + '"', { messages: messages.length });
      loadChatList();
    } else {
      logEvent('error', 'Save failed HTTP ' + res.status);
    }
  } catch (e) {
    logEvent('error', 'Save failed: ' + e.message);
  } finally {
    saveInFlight = false;
    if (saveQueued){ saveQueued = false; saveCurrentChat(); }
  }
}

function scheduleSave(){
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => { saveTimer = null; saveCurrentChat(); }, 300);
}

async function flushSave(){
  if (saveTimer){ clearTimeout(saveTimer); saveTimer = null; }
  await saveCurrentChat();
}

function clearHistoryView(){
  setTabState('');
  history = [];
  wrap.innerHTML = '';
  setHint('', '');
  refreshUI();
  setConsoleStats('idle');
  resetRail();
  updateTOC();
}

function paintTemp(){
  document.body.classList.toggle('temp-chat', tempChat);
  $('btnTemp').classList.toggle('active', tempChat);
  $('btnTemp').setAttribute('aria-pressed', String(tempChat));
}

// True if the open chat may be left (asks before throwing away a temporary one).
function mayLeaveChat(){
  return !tempChat || !history.length || confirmDelete('Discard this temporary chat? It cannot be recovered.');
}

function endTemp(){
  if (!tempChat) return;
  tempChat = false;
  Object.assign(greet, tempSnapshot.greet);
  Object.assign(tags, tempSnapshot.tags);
  $('gProfile').value = greet.profile;
  $('gStyle').value = greet.style;
  $('gExample').value = greet.example;
  greet.texts.forEach((t, i) => { $('gText' + i).value = t; });
  paintTags();
  updateGreetNote();
  tempSnapshot = null;
  paintTemp();
}

async function startTemp(){
  if (controller){ toast('Stop the current stream first', 'warn'); return; }
  // finish saving the chat we are leaving
  await flushSave();
  while (saveInFlight) await new Promise(r => setTimeout(r, 25));
  if (controller || tempChat) return;
  tempSnapshot = { greet: { ...greet, texts: greet.texts.slice() }, tags: { ...tags } };
  tempChat = true;
  currentChatId = null;
  currentChatTitle = '';
  newChatFolder = '';
  try { localStorage.removeItem('lastChatId'); } catch {}
  clearHistoryView();
  paintTemp();
  loadChatList();
  $('chatsPanel').classList.remove('open');
  logEvent('info', 'Temporary chat started (nothing will be saved)');
  focusComposer();
}

async function newChat(){
  if (controller || !mayLeaveChat()) return;
  await flushSave();
  endTemp();
  currentChatId = null;
  currentChatTitle = '';
  newChatFolder = '';
  try { localStorage.removeItem('lastChatId'); } catch {}
  clearHistoryView();
  loadChatList();
  $('chatsPanel').classList.remove('open');
  logEvent('info', 'New chat started');
  focusComposer();
}

async function openChat(id){
  if (controller) return;
  if (currentChatId === id){ $('chatsPanel').classList.remove('open'); return; }
  if (!mayLeaveChat()) return;
  await flushSave();
  try {
    const res = await fetch('/api/chats/' + id);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    endTemp();
    history = deserializeList(data.messages);
    currentChatId = id;
    currentChatTitle = data.title || '';
    newChatFolder = '';
    try { localStorage.setItem('lastChatId', id); } catch {}
    wrap.innerHTML = '';
    appendRows(history);
    refreshUI();
    scrollDown();
    setHint('', '');
    resetRail();
    logEvent('info', 'Opened chat "' + (currentChatTitle || 'Untitled') + '"', { messages: history.length });
    $('chatsPanel').classList.remove('open');
    loadChatList();
    focusComposer();
  } catch (e){
    setHint('Could not open chat: ' + e.message, '');
    logEvent('error', 'Open chat failed: ' + e.message);
    toast('Could not open chat', 'error');
  }
}

async function deleteChat(id){
  if (!confirmDelete('Delete this chat? This cannot be undone.')) return;
  if (saveTimer){ clearTimeout(saveTimer); saveTimer = null; }
  while (saveInFlight) await new Promise(r => setTimeout(r, 25));
  const wasCurrent = currentChatId === id;
  if (wasCurrent){
    currentChatId = null;
    currentChatTitle = '';
    try { localStorage.removeItem('lastChatId'); } catch {}
    clearHistoryView();
  }
  try {
    await fetch('/api/chats/' + id, { method: 'DELETE' });
    logEvent('save', 'Chat deleted', { id });
    toast('Chat deleted', 'success');
  } catch (e){
    logEvent('error', 'Delete failed: ' + e.message);
    toast('Delete failed', 'error');
  }
  loadChatList();
}

function renameChat(id, currentTitle){
  const item = document.querySelector('.chat-item[data-id="' + id + '"]');
  if (!item) return;
  if (item.querySelector('.chat-rename')) return;
  const titleEl = item.querySelector('.chat-title');
  const original = currentTitle || 'Untitled';
  titleEl.style.display = 'none';

  const inp = document.createElement('input');
  inp.className = 'chat-rename';
  inp.value = original;
  item.insertBefore(inp, item.firstChild);
  inp.focus();
  inp.select();

  let done = false;
  const finish = async (commit) => {
    if (done) return;
    done = true;
    const val = inp.value.trim() || 'Untitled';
    inp.remove();
    titleEl.style.display = '';
    if (!commit || val === original) return;
    titleEl.textContent = val;
    if (currentChatId === id) currentChatTitle = val;
    try {
      const res = await fetch('/api/chats/' + id);
      if (!res.ok) return;
      const data = await res.json();
      data.title = val;
      await fetch('/api/chats/' + id, {
        method: 'PUT',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data)
      });
      logEvent('save', 'Renamed chat to "' + val + '"');
      toast('Renamed', 'success', 1500);
    } catch (e){
      logEvent('error', 'Rename failed: ' + e.message);
    }
  };

  inp.addEventListener('keydown', e => {
    if (e.key === 'Enter'){ e.preventDefault(); finish(true); }
    else if (e.key === 'Escape'){ e.preventDefault(); finish(false); }
  });
  inp.addEventListener('blur', () => finish(true));
}

async function loadChatList(){
  const list = $('chatList');
  if (list.querySelector('.chat-rename')) return;
  if (!allChats.length) list.innerHTML = '<div class="empty">Loading…</div>';
  try {
    const res = await fetch('/api/chats');
    const items = await res.json();
    allChats = Array.isArray(items) ? items : [];
  } catch (e){
    list.innerHTML = '<div class="empty">Could not load chats.</div>';
    logEvent('error', 'Could not load chat list');
    return;
  }
  renderChatList();
}

let searchHits = null;     // Map id -> {snippet, hits} while a full-history search is active
let searchSeq = 0;
let searchTimer = null;

function onChatSearchInput(){
  if (searchTimer) clearTimeout(searchTimer);
  const q = ($('chatSearch').value || '').trim();
  if (!q){ searchSeq++; searchHits = null; renderChatList(); return; }
  searchTimer = setTimeout(async () => {
    const seq = ++searchSeq;
    try {
      const res = await fetch('/api/chats/search?q=' + encodeURIComponent(q));
      const items = await res.json();
      if (seq !== searchSeq) return;           // a newer search superseded this one
      searchHits = new Map((Array.isArray(items) ? items : []).map(r => [r.id, r]));
    } catch (e){
      if (seq !== searchSeq) return;
      searchHits = null;
      logEvent('error', 'Chat search failed: ' + e.message);
    }
    renderChatList();
  }, 200);
}

function renderChatList(){
  const list = $('chatList');
  const q = ($('chatSearch').value || '').toLowerCase().trim();
  let filtered;
  if (!q) filtered = allChats;
  else if (searchHits) filtered = allChats.filter(c => searchHits.has(c.id));
  else filtered = allChats.filter(c => (c.title || '').toLowerCase().includes(q));  // fallback while searching
  paintFilters();
  if (folderFilter !== null) filtered = filtered.filter(c => (c.folder || '') === folderFilter);
  for (const t of tagFilter) filtered = filtered.filter(c => (c.tags || []).includes(t));
  list.innerHTML = '';
  if (!filtered.length){
    list.innerHTML = '<div class="empty">' + (q || folderFilter !== null || tagFilter.size ? 'No matches.' : 'No saved chats yet.<br>Send a message to create one.') + '</div>';
    return;
  }
  for (const c of filtered){
    const item = document.createElement('div');
    item.className = 'chat-item' + (c.id === currentChatId ? ' active' : '') + (c.pinned ? ' pinned' : '');
    item.dataset.id = c.id;

    const title = document.createElement('div');
    title.className = 'chat-title';
    title.textContent = c.title || 'Untitled';
    item.appendChild(title);

    const meta = document.createElement('div');
    meta.className = 'chat-meta';
    const when = c.updated_at ? new Date(c.updated_at * 1000).toLocaleString() : '';
    meta.textContent = (c.message_count || 0) + ' msg' + (c.message_count === 1 ? '' : 's') + (when ? ' · ' + when : '');
    item.appendChild(meta);

    if (c.folder || (c.tags && c.tags.length)){
      const labels = document.createElement('div');
      labels.className = 'chat-labels';
      for (const text of [c.folder ? '📁 ' + c.folder : '', ...(c.tags || []).map(t => '#' + t)]){
        if (!text) continue;
        const chip = document.createElement('span');
        chip.className = 'tag'; chip.textContent = text;
        labels.appendChild(chip);
      }
      item.appendChild(labels);
    }

    const hit = q && searchHits ? searchHits.get(c.id) : null;
    if (c.preview && !(hit && hit.snippet)){
      const pv = document.createElement('div');
      pv.className = 'chat-preview';
      pv.textContent = c.preview;
      item.appendChild(pv);
    }
    if (hit && hit.snippet){
      const sn = document.createElement('div');
      sn.className = 'chat-meta';
      sn.style.cssText = 'margin-top:3px;font-style:italic;white-space:normal;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical';
      sn.textContent = hit.snippet + (hit.hits > 1 ? '  (' + hit.hits + ' matches)' : '');
      item.appendChild(sn);
    }

    const actions = document.createElement('div');
    actions.className = 'chat-actions';
    actBtn(actions, c.pinned ? 'Unpin' : 'Pin', (e) => { e.stopPropagation(); togglePin(c); });
    actBtn(actions, 'Rename', (e) => { e.stopPropagation(); renameChat(c.id, c.title); });
    actBtn(actions, 'Organize', (e) => { e.stopPropagation(); organizeChat(c); });
    actBtn(actions, 'Delete', (e) => { e.stopPropagation(); deleteChat(c.id); }, 'danger');
    item.appendChild(actions);

    const naming = namingChats.has(c.id);
    const star = actBtn(item, naming ? '⏳' : '✨', (e) => { e.stopPropagation(); openNameDialog(c); },
                        'chat-autoname' + (naming ? ' busy' : ''));
    star.title = 'Name this chat, or revert its name';

    item.onclick = () => openChat(c.id);
    list.appendChild(item);
  }
}

// Saved chats panel: hide / show and drag to resize (both kept in localStorage)
const CHATS_HIDDEN_KEY = 'llm-chat-chats-hidden';
const CHATS_WIDTH_KEY = 'llm-chat-chats-width';
const isNarrow = () => window.innerWidth <= 820;    // small screens use the slide-out drawer

function setChatsHidden(hidden){
  document.body.classList.toggle('chats-hidden', hidden);
  $('btnChats').classList.toggle('active', !hidden);
  try { localStorage.setItem(CHATS_HIDDEN_KEY, hidden ? '1' : '0'); } catch {}
  if (!hidden) loadChatList();
}

$('btnChats').onclick = () => {
  if (!isNarrow()){ setChatsHidden(!document.body.classList.contains('chats-hidden')); return; }
  const p = $('chatsPanel');
  p.classList.toggle('open');
  if (p.classList.contains('open')) loadChatList();
};
$('btnChatsOpen').onclick = () => setChatsHidden(false);
$('btnChatsClose').onclick = () => {
  if (isNarrow()) $('chatsPanel').classList.remove('open');
  else setChatsHidden(true);
};

function initChatsPanel(){
  const dock = $('leftDock'), panel = $('chatsPanel'), rail = $('statsRail'), handle = $('chatsResize');
  const RAIL_WIDTH_KEY = 'llm-chat-index-width';
  const setVar = (name, w) => dock.style.setProperty(name, Math.round(w) + 'px');
  let hidden = false;
  try {
    hidden = localStorage.getItem(CHATS_HIDDEN_KEY) === '1';
    for (const [key, name] of [[CHATS_WIDTH_KEY, '--chats-w'], [RAIL_WIDTH_KEY, '--rail-w']]){
      const w = parseInt(localStorage.getItem(key), 10);
      if (w) setVar(name, w);
    }
  } catch {}
  setChatsHidden(hidden);
  $('btnChatsClose').textContent = isNarrow() ? 'Close' : 'Hide';

  const isHidden = () => document.body.classList.contains('chats-hidden');
  let startX = 0, startRail = 0, startChats = 0;
  handle.addEventListener('pointerdown', e => {
    e.preventDefault();
    startX = e.clientX;
    startRail = rail.offsetWidth;
    startChats = panel.offsetWidth;
    handle.setPointerCapture(e.pointerId);
    handle.classList.add('dragging');
  });
  handle.addEventListener('pointermove', e => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    const dx = e.clientX - startX;
    if (isHidden()){ setVar('--rail-w', Math.max(140, startRail + dx)); return; }
    // between chats and index: one grows as the other shrinks
    const total = startChats + startRail;
    const w = Math.max(140, Math.min(total - 200, startRail - dx));
    setVar('--rail-w', w);
    setVar('--chats-w', total - w);
  });
  handle.addEventListener('lostpointercapture', () => {
    handle.classList.remove('dragging');
    const save = (key, name, w) => {      // w is the width after the CSS limits are applied
      setVar(name, w);
      try { localStorage.setItem(key, String(w)); } catch {}
    };
    save(RAIL_WIDTH_KEY, '--rail-w', rail.offsetWidth);
    if (!isHidden()) save(CHATS_WIDTH_KEY, '--chats-w', panel.offsetWidth);
  });
  handle.addEventListener('dblclick', () => {
    dock.style.removeProperty('--chats-w');
    dock.style.removeProperty('--rail-w');
    try { localStorage.removeItem(CHATS_WIDTH_KEY); localStorage.removeItem(RAIL_WIDTH_KEY); } catch {}
  });
}

$('btnNew').onclick = newChat;
$('btnTemp').onclick = () => { if (tempChat) newChat(); else startTemp(); };
window.addEventListener('beforeunload', e => {
  if (!tempChat || !history.length) return;
  e.preventDefault();
  e.returnValue = '';
});
$('btnNewChat').onclick = newChat;
$('chatSearch').addEventListener('input', onChatSearchInput);

// ============================================================
// Notepad (saved to notepad.json)
// ============================================================
const NOTE_OPEN_KEY = 'llm-chat-notepad-open-v2';
const noteText = $('noteText');
let noteLoaded = false;
const NOTE_PAGE_KEY = 'llm-chat-notepad-page';
let notePages = ['', '', '', '', ''];   // cleaned HTML of every page
let notePage = 0;                       // the one in the editor
try { notePage = Math.max(0, Math.min(4, parseInt(localStorage.getItem(NOTE_PAGE_KEY), 10) || 0)); } catch {}
let noteRev = 0;          // bumped on every edit
let noteSavedRev = 0;     // last edit that is safely on disk
let noteSaving = false;
let noteTimer = null;

function focusComposer(){
  if (document.activeElement !== noteText) input.focus();
}

function noteStatus(text, isError){
  const el = $('noteStatus');
  el.textContent = text;
  el.classList.toggle('error', !!isError);
}

const HIGHLIGHT = 'rgb(253, 224, 71)';
const NOTE_TAGS = ['B','STRONG','I','EM','U','S','STRIKE','H3','UL','OL','LI','DIV','P','BR','SPAN'];

// Rebuild note HTML from an allow-list, so only formatting survives (no scripts, images or links)
function cleanNoteHtml(html){
  const src = new DOMParser().parseFromString(html, 'text/html').body;
  const out = document.createElement('div');
  (function copy(from, to){
    for (const n of from.childNodes){
      if (n.nodeType === 3){ to.appendChild(document.createTextNode(n.nodeValue.replace(/\u200b/g, ''))); continue; }
      if (n.nodeType !== 1 || ['SCRIPT','STYLE'].includes(n.tagName)) continue;
      const lit = n.style && n.style.backgroundColor === HIGHLIGHT;
      let el = to;
      if (NOTE_TAGS.includes(n.tagName) && (n.tagName !== 'SPAN' || lit)){
        el = document.createElement(n.tagName);
        if (lit) el.style.backgroundColor = HIGHLIGHT;
        to.appendChild(el);
      }
      copy(n, el);
    }
  })(src, out);
  return out;
}

function plainNote(root){
  let text = '';
  (function walk(node){
    for (const n of node.childNodes){
      if (n.nodeType === 3){ text += n.nodeValue; continue; }
      const block = ['DIV','P','H3','LI','UL','OL'].includes(n.tagName);
      if (block && text && !text.endsWith('\n')) text += '\n';
      if (n.tagName === 'BR') text += '\n'; else walk(n);
      if (block && !text.endsWith('\n')) text += '\n';
    }
  })(root);
  return text.replace(/\n$/, '');
}

function paintNoteState(){
  noteText.classList.toggle('empty-note', !noteText.textContent && !noteText.querySelector('li,h3'));
}

function paintNoteTabs(){
  for (const b of $('noteTabs').children){
    const i = +b.dataset.page;
    const box = document.createElement('div');
    box.innerHTML = notePages[i];             // already cleaned
    b.classList.toggle('active', i === notePage);
    b.classList.toggle('filled', !!box.textContent.trim());
  }
}

function showNotePage(){
  if (cleanNoteHtml(noteText.innerHTML).innerHTML !== notePages[notePage]) noteText.innerHTML = notePages[notePage];
  paintNoteState();
  paintNoteTabs();
}

// copy what is in the editor back into the page list
function stashNotePage(){
  if (noteLoaded) notePages[notePage] = cleanNoteHtml(noteText.innerHTML).innerHTML;
}

function switchNotePage(i){
  if (!noteLoaded || i === notePage) return;
  stashNotePage();
  notePage = i;
  try { localStorage.setItem(NOTE_PAGE_KEY, String(i)); } catch {}
  noteText.innerHTML = notePages[i];
  noteText.scrollTop = 0;
  paintNoteState();
  paintNoteTabs();
  noteText.focus();
  saveNote();
}
for (const b of $('noteTabs').children) b.onclick = () => switchNotePage(+b.dataset.page);

async function loadNote(){
  if (noteRev !== noteSavedRev || noteSaving) return;   // never overwrite unsaved typing
  const rev = noteRev;
  try {
    const res = await fetch('/api/notepad');
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'HTTP ' + res.status);
    if (rev !== noteRev) return;
    notePages = data.pages.map(p => {
      if (typeof p.html === 'string') return cleanNoteHtml(p.html).innerHTML;
      const d = document.createElement('div');
      d.textContent = p.text;                 // older plain-text notes
      return d.innerHTML;
    });
    showNotePage();
    noteLoaded = true;
    noteText.contentEditable = 'true';
    noteStatus('Saved ✓');
  } catch (e){
    noteStatus('Could not load: ' + e.message, true);
    logEvent('error', 'Notepad load failed: ' + e.message);
  }
}

async function saveNote(){
  clearTimeout(noteTimer);
  if (!noteLoaded || noteSaving) return;   // a running save picks up newer edits itself
  noteSaving = true;
  try {
    while (noteSavedRev !== noteRev){
      const rev = noteRev;
      noteStatus('Saving…');
      const res = await fetch('/api/notepad', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pages: (stashNotePage(), notePages.map(html => {
          const box = document.createElement('div');
          box.innerHTML = html;
          return { text: plainNote(box), html };
        })) }),
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      noteSavedRev = rev;
    }
    noteStatus('Saved ✓');
    stashNotePage();
    paintNoteTabs();
  } catch (e){
    noteStatus('Not saved, retrying… (' + e.message + ')', true);
    noteTimer = setTimeout(saveNote, 3000);
  } finally {
    noteSaving = false;
  }
}

function toggleNotepad(force, focus = true){
  const el = $('notepad');
  const open = force !== undefined ? force : !el.classList.contains('open');
  el.classList.toggle('open', open);
  $('btnNotes').classList.toggle('active', open);
  try { localStorage.setItem(NOTE_OPEN_KEY, open ? '1' : '0'); } catch {}
  if (open){
    loadNote();
    if (focus) noteText.focus();
  } else {
    saveNote();
    if (focus) input.focus();
  }
}

// "input" fires for typing, paste, cut, drag & drop and undo
noteText.addEventListener('input', () => {
  paintNoteState();
  noteRev++;
  noteStatus('Unsaved…');
  clearTimeout(noteTimer);
  noteTimer = setTimeout(saveNote, 300);
});
noteText.addEventListener('blur', saveNote);
// ---- formatting toolbar ----
// The outermost highlighted element around the cursor, if any
function highlightAtCursor(){
  let found = null;
  for (let n = document.getSelection().anchorNode; n && n !== noteText; n = n.parentNode){
    if (n.nodeType === 1 && n.style.backgroundColor === HIGHLIGHT) found = n;
  }
  return found;
}

// Turning highlight off with nothing selected: continue typing outside the highlighted span
function leaveHighlight(span){
  const sel = document.getSelection();
  const rest = sel.getRangeAt(0).cloneRange();
  rest.setEndAfter(span);
  const tail = rest.extractContents();
  const gap = document.createTextNode('\u200b');     // invisible, removed again when saving
  span.after(gap, tail);
  sel.collapse(gap, 1);
  noteText.dispatchEvent(new Event('input'));
}

function formatNote(cmd){
  if (!noteLoaded) return;
  noteText.focus();
  const run = (c, v = null) => document.execCommand(c, false, v);
  const inHeading = () => String(document.queryCommandValue('formatBlock')).toLowerCase() === 'h3';
  run('styleWithCSS', false);
  if (cmd === 'heading') run('formatBlock', inHeading() ? 'div' : 'h3');
  else if (cmd === 'highlight' && document.getSelection().isCollapsed && highlightAtCursor()){
    leaveHighlight(highlightAtCursor());
  } else if (cmd === 'highlight'){
    const on = document.queryCommandValue('backColor') === HIGHLIGHT;
    run('styleWithCSS', true);
    run('hiliteColor', on ? 'transparent' : HIGHLIGHT);
    run('styleWithCSS', false);
  } else if (cmd === 'clear'){
    run('removeFormat');
    for (const list of ['insertUnorderedList','insertOrderedList']) if (document.queryCommandState(list)) run(list);
    if (inHeading()) run('formatBlock', 'div');
  } else run(cmd);
  paintNoteTools();
}

function paintNoteTools(){
  const sel = document.getSelection();
  const inside = !!sel.anchorNode && noteText.contains(sel.anchorNode);
  for (const b of $('noteTools').children){
    const cmd = b.dataset.cmd;
    let on = false;
    if (inside && cmd === 'heading') on = String(document.queryCommandValue('formatBlock')).toLowerCase() === 'h3';
    else if (inside && cmd === 'highlight') on = document.queryCommandValue('backColor') === HIGHLIGHT;
    else if (inside && cmd !== 'clear') on = document.queryCommandState(cmd);
    b.classList.toggle('active', on);
  }
}
for (const b of $('noteTools').children){
  b.addEventListener('mousedown', e => e.preventDefault());   // keep the text selection
  b.onclick = () => formatNote(b.dataset.cmd);
}
document.addEventListener('selectionchange', paintNoteTools);

// paste as plain text, so web pages don't bring their own styling along
noteText.addEventListener('paste', e => {
  e.preventDefault();
  const text = e.clipboardData.getData('text/plain').replace(/\r\n?/g, '\n');
  if (text) document.execCommand('insertText', false, text);
});

noteText.addEventListener('keydown', e => {
  const key = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && !e.altKey && ['b','i','u'].includes(key)){
    e.preventDefault(); e.stopPropagation();     // Ctrl+B means bold here, not "toggle chats"
    formatNote({ b: 'bold', i: 'italic', u: 'underline' }[key]);
  }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's'){ e.preventDefault(); saveNote(); }
  else if (e.key === 'Escape'){ e.preventDefault(); e.stopPropagation(); toggleNotepad(false); }
});
$('btnNotes').onclick = () => toggleNotepad();
$('btnNotesClose').onclick = () => toggleNotepad(false);

// pick up changes made in another tab when you come back to this one
window.addEventListener('focus', loadNote);
// don't lose the last keystrokes when the page is closed or reloaded
window.addEventListener('beforeunload', e => {
  if (noteSavedRev === noteRev) return;
  saveNote();
  e.preventDefault();
  e.returnValue = '';
});

// ============================================================
// Console toggle
// ============================================================
function toggleConsole(force){
  const el = $('console');
  const open = force !== undefined ? force : !el.classList.contains('open');
  el.classList.toggle('open', open);
}
$('btnConsole').onclick = () => toggleConsole();
$('consoleHide').onclick = () => toggleConsole(false);
$('consoleClear').onclick = clearConsole;

// ============================================================
// Generation
// ============================================================
async function generate(opts = {}){
  if (controller || !history.length) return;
  wrap.querySelectorAll('.row.error').forEach(n => n.remove());

  let m = opts.targetMsg;
  let isRegenerate = false;
  let prevIdx = 0;

  if (!m){
    m = { id: nextId++, role: 'assistant', pending: true, versions: [{ content: '', meta: null }], active_version: 0 };
    history.push(m);
    wrap.appendChild(makeRow(m));
  } else {
    isRegenerate = true;
    prevIdx = activeIdx(m);            // the version (and parked tail) we may need to go back to
    m.pending = true;
    addMsgVersion(m, '');
  }

  const row = rowOf(m.id);
  updateRowHeader(row, m);
  updateEmptyState();
  updateTOC();

  const el = row.querySelector('.msg');
  el.classList.add('cursor');
  scrollDown();
  setHint('', '');

  const reqMsgs = wireMessages();
  const sentEst = estimateSentTokens(reqMsgs);
  const estTtft = estimateTtft(sentEst);
  const estOut = Math.max(80, Math.min(learned.avgOut, sentEst * 3));

  setRail({
    speed: '—', sent: String(sentEst), recv: '0',
    eta: '0.0s', etaSub: 'waiting ~' + estTtft.toFixed(1) + 's',
    progress: 0, state: 'streaming',
  });

  logEvent('request', 'Streaming request (profile ' + config.active_profile + ', system prompt ' + (sysEnabled() ? 'on' : 'off') + ')', { messages: reqMsgs.length, estSent: sentEst });

  let full = '', note = '', pending = false, thought = '';
  let tStart = performance.now(), tFirst = 0, count = 0, retries = 0, lastPhrase = '';
  let loggedFirst = false;
  let realSent = null, realRecv = null;

  const updateRailLive = makeLiveRail({
    getCount: () => count,
    getTFirst: () => tFirst,
    getTStart: () => tStart,
    getEstOut: () => estOut,
  });
  const railTimer = setInterval(updateRailLive, 100);

  const elapsed = () => ((performance.now() - tStart) / 1000);
  const tps = () => {
    if (!tFirst) return null;
    const s = (performance.now() - tFirst) / 1000;
    return s > 0 ? count / s : null;
  };
  const liveStats = () => {
    const t = tps();
    const ttft = tFirst ? ((tFirst - tStart) / 1000).toFixed(2) + 's' : '—';
    return count + ' tok · ' + (t ? t.toFixed(1) + ' tok/s' : '…') + ' · TTFT ' + ttft + ' · ' + elapsed().toFixed(1) + 's';
  };

  const paint = () => {
    pending = false;
    const stick = nearBottom();
    el.innerHTML = full ? md(full) : (note ? '<em>' + esc(note) + '</em>' : '');
    const box = paintReasoning(row, thought);
    if (box && !box.dataset.done){
      box.open = !full;                      // open while thinking, folds up for the answer
      if (full) box.dataset.done = '1';
      else box.lastChild.scrollTop = box.lastChild.scrollHeight;
    }
    if (stick) scrollDown();
    const t = tps();
    const ttft = tFirst ? ((tFirst - tStart) / 1000).toFixed(2) + 's' : '—';
    setSpeed((t ? t.toFixed(1) + ' tok/s' : '') + (tFirst ? ' · TTFT ' + ttft : ''));
    setConsoleStats(liveStats());
    setHint('Streaming… ' + liveStats(), '');
    updateRailLive();
    updateTOC();
  };
  const schedule = () => { if (!pending){ pending = true; requestAnimationFrame(() => { if (pending) paint(); }); } };

  controller = new AbortController();
  setBusy(true);
  setSpeed('');
  setConsoleStats('connecting…');

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: reqMsgs }),
      signal: controller.signal
    });
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
    logEvent('stream', 'Connection open');
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    outer: for (;;){
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0){
        const ev = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!ev.startsWith('data:')) continue;
        const data = ev.slice(5).trim();
        if (data === '[DONE]') break outer;
        let j; try { j = JSON.parse(data) } catch { continue }
        if (j.usage && typeof j.usage === 'object'){
          if (typeof j.usage.prompt_tokens === 'number') realSent = j.usage.prompt_tokens;
          if (typeof j.usage.completion_tokens === 'number') realRecv = j.usage.completion_tokens;
        }
        if (j.retry){
          retries = j.retry.attempt; lastPhrase = j.retry.phrase;
          full = ''; thought = ''; count = 0; tFirst = 0; tStart = performance.now(); loggedFirst = false;
          note = 'Retrying (' + j.retry.attempt + '/' + j.retry.max + ') – response started with "' + j.retry.phrase + '"';
          setHint(note, '');
          logEvent('retry', 'Retry ' + j.retry.attempt + '/' + j.retry.max + ' – matched "' + j.retry.phrase + '"');
          schedule();
          continue;
        }
        if (j.error){
          const msg = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          addError(msg);
          setStatus('error', msg.slice(0, 120));
          logEvent('error', 'Upstream error: ' + msg);
          toast('Request error', 'error');
          continue;
        }
        const delta = j.choices && j.choices[0] && j.choices[0].delta;
        const reasoning = delta && (delta.reasoning_content || delta.reasoning);
        if (typeof reasoning === 'string' && reasoning && !full){
          thought += reasoning;
          note = 'Thinking…';
          schedule();
        }
        if (delta && delta.content){
          if (!tFirst){ tFirst = performance.now(); setStatus('ok', 'Connected'); }
          if (!loggedFirst){
            loggedFirst = true;
            const ttft = ((tFirst - tStart) / 1000).toFixed(2);
            logEvent('stream', 'First token in ' + ttft + 's');
          }
          full += delta.content; count++;
          schedule();
        }
      }
    }
  } catch (err){
    if (err.name !== 'AbortError'){
      addError('Request failed: ' + err.message);
      setStatus('error', 'Request failed');
      logEvent('error', 'Request failed: ' + err.message);
      toast('Request failed', 'error');
    } else {
      logEvent('info', 'Stream aborted by user');
    }
  } finally {
    clearInterval(railTimer);
    el.classList.remove('cursor');
    note = '';
    paint();
    if (retries) setHint('Retried ' + retries + '× (last match: "' + lastPhrase + '")', '');
    if (full){
      delete m.pending;
      const duration = performance.now() - tStart;
      const ttft = tFirst ? (tFirst - tStart) : 0;
      const genSecs = tFirst ? (duration - ttft) / 1000 : 0;
      const genTps = genSecs > 0 ? count / genSecs : 0;

      const finalSent = realSent !== null ? realSent : sentEst;
      const finalRecv = realRecv !== null ? realRecv : count;

      setMsgContent(m, full, { tokens: count, duration, ttft });
      if (thought) m.versions[activeIdx(m)].reasoning = thought;
      else delete m.versions[activeIdx(m)].reasoning;
      updateRowHeader(row, m);

      setRail({
        speed: genTps > 0 ? genTps.toFixed(1) : '—',
        sent: String(finalSent),
        recv: String(finalRecv),
        eta: (duration / 1000).toFixed(2) + 's',
        etaSub: realRecv !== null ? 'total (api usage)' : 'total',
        progress: 100,
        state: 'done',
      });

      showRowMeta(m, count, duration, ttft);
      const s = duration / 1000;
      const t = s > 0 ? (count / s).toFixed(1) : '—';
      logEvent('done', 'Completed — ' + count + ' tok in ' + s.toFixed(2) + 's (' + t + ' tok/s)', {
        tokens: count, sent: finalSent, received: finalRecv,
        duration_ms: Math.round(duration), ttft_ms: Math.round(ttft), retries,
      });
      if (realSent !== null || realRecv !== null){
        logEvent('done', 'API usage: prompt=' + realSent + ' completion=' + realRecv);
      }
      setConsoleStats(count + ' tok · ' + s.toFixed(2) + 's · ' + t + ' tok/s · TTFT ' + (ttft ? (ttft/1000).toFixed(2) + 's' : '—'));
      setSpeed(t + ' tok/s');
      setHint('Done — ' + count + ' tok in ' + s.toFixed(2) + 's (' + t + ' tok/s)', '');

      if (genTps > 0 && ttft > 0){
        updateLearned({ ttft: ttft / 1000, tps: genTps, out: count, inp: finalSent });
      }
      scheduleSave();
      maybeAutoTitle();
    } else {
      if (!isRegenerate){
        const k = history.indexOf(m);
        if (k >= 0) history.splice(k, 1);
        row.remove();
      } else {
        // Regeneration produced nothing: drop the empty version and go back to the
        // previous one, restoring the follow-up messages that were parked on it.
        delete m.pending;
        m.versions.pop();
        m.active_version = prevIdx;
        const pv = m.versions[prevIdx];
        const restored = pv && Array.isArray(pv.tail) ? pv.tail : [];
        if (pv) delete pv.tail;
        history.push(...restored);
        setBubble(el, m);
        updateRowHeader(row, m);
        appendRows(restored);
        scheduleSave();
      }
      updateEmptyState();
      if (!retries){ setConsoleStats('idle'); setRail({ state: null }); }
    }
    controller = null;
    setBusy(false);
    updateTOC();
    focusComposer();
  }
}

// ============================================================
// Best-of-N picker: generate N replies one after another, then choose one
// ============================================================
const PICK_STATUS_LABEL = { queued: 'Queued', generating: 'Writing…', done: 'Ready', stopped: 'Stopped', failed: 'Failed', skipped: 'Skipped' };

// Append an optional extra instruction to the last user message of the request
// (the stored conversation is never modified – this only affects the API call).
function withInstruction(msgs, instr){
  const out = msgs.map(m => Object.assign({}, m));
  if (!instr) return out;
  const note = 'Additional instruction for your reply: ' + instr;
  for (let k = out.length - 1; k >= 0; k--){
    if (out[k].role === 'user'){
      out[k].content = out[k].content + '\n\n' + note;
      return out;
    }
  }
  out.push({ role: 'user', content: note });
  return out;
}

function candChoosable(c){
  return (c.status === 'done' || c.status === 'stopped') && !!c.text.trim();
}

function newCandidate(i){
  return { i, status: 'queued', text: '', reasoning: '', count: 0, tStart: 0, tFirst: 0, duration: 0, ttft: 0,
           error: '', dirty: true, el: null, body: null, chip: null, stats: null, btn: null };
}

function buildPickCards(sess){
  const grid = $('pickGrid');
  grid.innerHTML = '';
  for (const c of sess.cands){
    const el = document.createElement('div');
    el.className = 'pick-item';

    const head = document.createElement('div');
    head.className = 'pick-item-head';
    const num = document.createElement('span');
    num.className = 'pick-num'; num.textContent = String(c.i + 1);
    const chip = document.createElement('span');
    chip.className = 'pick-chip';
    const exp = document.createElement('button');
    exp.type = 'button'; exp.className = 'pick-exp'; exp.textContent = 'Expand';
    exp.onclick = () => {
      const on = el.classList.toggle('expanded');
      exp.textContent = on ? 'Collapse' : 'Expand';
      if (on) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    };
    head.append(num, chip, exp);

    const body = document.createElement('div');
    body.className = 'pick-body';

    const foot = document.createElement('div');
    foot.className = 'pick-item-foot';
    const stats = document.createElement('span');
    stats.className = 'pick-stats';
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'primary pick-choose';
    btn.textContent = 'Choose';
    btn.title = 'Use this reply (key ' + (c.i + 1) + ')';
    btn.onclick = () => decidePick(sess, { type: 'choose', k: c.i });
    foot.append(stats, btn);

    el.append(head, body, foot);
    Object.assign(c, { el, body, chip, stats, btn });
    grid.appendChild(el);
  }
}

function paintPickStats(c){
  if (!c.stats) return;
  if (!c.count){ c.stats.textContent = ''; return; }
  const gen = c.status === 'generating';
  c.stats.textContent = metaLine({
    tokens: c.count,
    duration: gen ? performance.now() - c.tStart : c.duration,
    ttft: c.tFirst ? c.tFirst - c.tStart : c.ttft,
  });
}

function paintPickCard(c){
  if (!c.el) return;
  c.el.dataset.status = c.status;
  c.chip.textContent = PICK_STATUS_LABEL[c.status] || c.status;
  const gen = c.status === 'generating';
  if (c.text){
    const stick = c.body.scrollHeight - c.body.scrollTop - c.body.clientHeight < 40;
    c.body.innerHTML = md(c.text);
    if (gen && stick) c.body.scrollTop = c.body.scrollHeight;
  } else if (gen && c.reasoning){
    c.body.innerHTML = '<div class="pick-note">Thinking…</div>';
  } else if (gen){
    c.body.innerHTML = '<div class="shimmer"></div><div class="shimmer w80"></div><div class="shimmer w60"></div>';
  } else if (c.status === 'failed'){
    c.body.innerHTML = '<div class="pick-note err">' + esc(c.error || 'Request failed') + '</div>';
  } else if (c.status === 'skipped'){
    c.body.innerHTML = '<div class="pick-note">Not generated</div>';
  } else {
    c.body.innerHTML = '<div class="pick-note">Waiting for its turn…</div>';
  }
  c.body.classList.toggle('cursor', gen && !!c.text);
  c.btn.disabled = !candChoosable(c);
  paintPickStats(c);
  c.dirty = false;
}

function updatePickHead(sess){
  const pills = $('pickPills');
  if (pills.children.length !== sess.n){
    pills.innerHTML = '';
    for (let i = 0; i < sess.n; i++){
      const p = document.createElement('span');
      p.className = 'pick-pill';
      pills.appendChild(p);
    }
  }
  sess.cands.forEach((c, i) => { pills.children[i].dataset.status = c.status; });

  const ready = sess.cands.filter(candChoosable).length;
  const withInstr = sess.instruction ? ' · with your instruction' : '';
  let sub;
  if (sess.generating && sess.cur){
    sub = 'Writing reply ' + (sess.cur.i + 1) + ' of ' + sess.n + ' · ' + ready + ' ready — you can already choose one' + withInstr;
  } else if (ready){
    sub = ready + ' repl' + (ready === 1 ? 'y' : 'ies') + ' ready — pick your favorite (keys 1–' + sess.n + ') or reject them all' + withInstr;
  } else {
    sub = 'No usable replies were produced';
  }
  $('pickSub').textContent = sub;
  $('pickStop').style.display = sess.generating ? '' : 'none';
  $('pickAgain').style.display = sess.generating ? 'none' : '';
  $('pickAgain').disabled = !!sess.decision;
  $('pickInstrGo').disabled = sess.generating || !!sess.decision;
}

function schedulePickPaint(sess){
  if (sess.paintPending) return;
  sess.paintPending = true;
  requestAnimationFrame(() => {
    sess.paintPending = false;
    for (const c of sess.cands) if (c.dirty) paintPickCard(c);
    updatePickHead(sess);
    if (sess.generating && sess.live) sess.live();
  });
}

async function streamPickCandidate(sess, c){
  c.status = 'generating'; c.reasoning = ''; c.text = ''; c.count = 0; c.error = '';
  c.tStart = performance.now(); c.tFirst = 0; c.dirty = true;
  sess.cur = c;
  const ctl = new AbortController();
  controller = ctl;
  schedulePickPaint(sess);
  let aborted = false;
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: sess.reqMsgs }),
      signal: ctl.signal,
    });
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    outer: for (;;){
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n\n')) >= 0){
        const ev = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
        if (!ev.startsWith('data:')) continue;
        const data = ev.slice(5).trim();
        if (data === '[DONE]') break outer;
        let j; try { j = JSON.parse(data) } catch { continue }
        if (j.retry){
          c.text = ''; c.reasoning = ''; c.count = 0; c.tFirst = 0; c.tStart = performance.now(); c.dirty = true;
          logEvent('retry', 'Candidate ' + (c.i + 1) + ': retry ' + j.retry.attempt + '/' + j.retry.max + ' – matched "' + j.retry.phrase + '"');
          schedulePickPaint(sess);
          continue;
        }
        if (j.error){
          c.error = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          continue;
        }
        const delta = j.choices && j.choices[0] && j.choices[0].delta;
        const reasoning = delta && (delta.reasoning_content || delta.reasoning);
        if (typeof reasoning === 'string' && reasoning){
          c.reasoning += reasoning; c.dirty = true;
          schedulePickPaint(sess);
        }
        if (delta && delta.content){
          if (!c.tFirst) c.tFirst = performance.now();
          c.text += delta.content; c.count++; c.dirty = true;
          schedulePickPaint(sess);
        }
      }
    }
  } catch (err){
    if (err.name === 'AbortError') aborted = true;
    else c.error = err.message;
  }
  c.duration = performance.now() - c.tStart;
  c.ttft = c.tFirst ? c.tFirst - c.tStart : 0;
  if (c.error) c.status = 'failed';
  else if (aborted) c.status = c.text.trim() ? 'stopped' : 'skipped';
  else c.status = c.text.trim() ? 'done' : 'failed';
  if (c.status === 'failed' && !c.error) c.error = 'The model returned an empty reply.';
  c.dirty = true;
  schedulePickPaint(sess);
  if (c.status === 'done') logEvent('done', 'Candidate ' + (c.i + 1) + '/' + sess.n + ' — ' + metaLine({ tokens: c.count, duration: c.duration, ttft: c.ttft }));
  else if (c.status === 'failed') logEvent('error', 'Candidate ' + (c.i + 1) + ' failed: ' + c.error);
  else logEvent('info', 'Candidate ' + (c.i + 1) + ' ' + c.status);
}

async function runPickRound(sess){
  // Read the optional instruction from the picker and apply it to this round.
  sess.instruction = ($('pickInstr').value || '').trim();
  sess.reqMsgs = withInstruction(sess.baseMsgs, sess.instruction);
  sess.sentEst = estimateSentTokens(sess.reqMsgs);

  setTabState('busy');
  sess.generating = true; sess.stopped = false; sess.decision = null; sess.cur = null;
  sess.cands = Array.from({ length: sess.n }, (_, i) => newCandidate(i));
  buildPickCards(sess);
  sess.cands.forEach(paintPickCard);
  updatePickHead(sess);
  setRail({ speed: '—', sent: String(sess.sentEst), recv: '0', eta: '0.0s', etaSub: 'candidates', progress: 0, state: 'streaming' });
  logEvent('request', 'Best-of-' + sess.n + ' started (profile ' + config.active_profile + ')' +
                      (sess.instruction ? ' with instruction: "' + sess.instruction + '"' : ''),
           { messages: sess.reqMsgs.length, estSent: sess.sentEst });

  sess.timer = setInterval(() => {
    if (!sess.generating || !sess.cur) return;
    if (sess.live) sess.live();
    paintPickStats(sess.cur);
  }, 100);

  for (let k = 0; k < sess.n; k++){
    if (sess.stopped) break;
    const c = sess.cands[k];
    await streamPickCandidate(sess, c);
    if (c.status === 'failed' && !sess.cands.some(candChoosable)){
      sess.stopped = true;
      toast('Request failed – stopped generating', 'error');
    }
  }
  clearInterval(sess.timer);
  for (const c of sess.cands) if (c.status === 'queued'){ c.status = 'skipped'; c.dirty = true; }
  sess.generating = false; sess.cur = null;
  controller = sess.idle;                    // keep the app "busy" while the picker is open
  sess.cands.forEach(paintPickCard);
  updatePickHead(sess);
  const ready = sess.cands.filter(candChoosable).length;
  setTabState(!ready && sess.cands.some(c => c.status === 'failed') ? 'error' : 'done');
  setRail({ state: ready ? 'done' : null, eta: '—', etaSub: ready + ' ready', progress: ready ? 100 : 0 });
  logEvent('done', 'Best-of-' + sess.n + ' finished — ' + ready + ' usable');
  if (sess.decision) finishPick(sess);
}

function decidePick(sess, d){
  if (!sess || sess.decision) return;
  if (d.type === 'choose'){
    const c = sess.cands[d.k];
    if (!c || !candChoosable(c)) return;
  }
  sess.decision = d;
  if (sess.generating){
    sess.stopped = true;
    if (controller) controller.abort();      // runPickRound finishes the decision afterwards
    $('pickAgain').disabled = true;
    $('pickInstrGo').disabled = true;
  } else {
    finishPick(sess);
  }
}

function applyPick(sess, k){
  const c = sess.cands[k];
  const keep = $('pickKeep').checked;
  const included = sess.cands.filter(x => x === c || (keep && x.status === 'done' && x.text.trim()));
  const toVersion = x => {
    const v = { content: x.text, meta: { tokens: x.count, duration: x.duration, ttft: x.ttft } };
    if (x.reasoning) v.reasoning = x.reasoning;
    return v;
  };
  const chosenPos = included.indexOf(c);
  let m;
  if (sess.target){
    m = sess.target;
    ensureVersions(m);
    const base = m.versions.length;
    included.forEach(x => m.versions.push(toVersion(x)));
    m.active_version = base + chosenPos;
    const row = rowOf(m.id);
    if (row){
      setBubble(row.querySelector('.msg'), m);
      updateRowHeader(row, m);
      showRowMeta(m, c.count, c.duration, c.ttft);
    }
  } else {
    m = { id: nextId++, role: 'assistant', versions: included.map(toVersion), active_version: chosenPos };
    history.push(m);
    wrap.appendChild(makeRow(m));
  }
  logEvent('done', 'Picked candidate ' + (k + 1) + '/' + sess.n + (included.length > 1 ? ' (kept ' + (included.length - 1) + ' alternate version(s))' : ''));
  toast('Reply ' + (k + 1) + ' selected' + (included.length > 1 ? ' · others kept as versions' : ''), 'success');
  scrollToMessage(m.id);
}

function cancelPick(sess){
  if (sess.target){
    // put back the follow-up messages that were parked while picking
    const m = sess.target;
    const pv = m.versions[activeIdx(m)];
    const restored = pv && Array.isArray(pv.tail) ? pv.tail : [];
    if (pv) delete pv.tail;
    history.push(...restored);
    appendRows(restored);
  }
  logEvent('info', 'All ' + sess.n + ' candidates rejected');
  toast('All replies rejected', 'warn');
}

function finishPick(sess){
  const d = sess.decision;
  if (!d) return;
  if (d.type === 'choose') applyPick(sess, d.k);
  else cancelPick(sess);
  $('pickModal').classList.remove('open');
  pickSession = null;
  controller = null;
  setBusy(false);
  setRail({ state: d.type === 'choose' ? 'done' : null });
  setHint('', '');
  refreshUI();
  scheduleSave();
  if (d.type === 'choose') maybeAutoTitle();
  focusComposer();
}

function pickOfN(opts = {}){
  if (controller || pickSession || !history.length) return;
  wrap.querySelectorAll('.row.error').forEach(n => n.remove());
  const target = opts.targetMsg || null;
  let reqMsgs;
  if (target){
    const ti = byId(target.id);
    if (ti < 0) return;
    if (ti === 0){ setHint('Nothing before this message to generate from.', ''); return; }
    reqMsgs = history.slice(0, ti)
      .filter(x => !x.pending && !x.hidden)
      .map(wireMsg);
    const row = rowOf(target.id);
    parkTail(ti);                            // keep follow-ups safe on the current version
    if (row) dropRowsAfter(row);
  } else {
    if (history[history.length - 1].role !== 'user'){
      toast('Type a message first (or use “Best of ' + PICK_N + '” on a reply)', 'warn');
      return;
    }
    reqMsgs = wireMessages();
  }

  const n = opts.n || PICK_N;
  const sentEst = estimateSentTokens(reqMsgs);
  const sess = {
    n, target, baseMsgs: reqMsgs, reqMsgs, sentEst, instruction: '',
    estOut: Math.max(80, Math.min(learned.avgOut, sentEst * 3)),
    cands: [], generating: false, stopped: false, decision: null, cur: null,
    idle: new AbortController(), paintPending: false, timer: null, live: null,
  };
  sess.live = makeLiveRail({
    getCount: () => sess.cur ? sess.cur.count : 0,
    getTFirst: () => sess.cur ? sess.cur.tFirst : 0,
    getTStart: () => sess.cur ? sess.cur.tStart : performance.now(),
    getEstOut: () => sess.estOut,
  });
  pickSession = sess;
  controller = sess.idle;
  setBusy(true);
  $('pickInstr').value = '';
  $('pickTitle').textContent = target ? 'Choose the best replacement' : 'Choose the best reply';
  $('pickModal').classList.add('open');
  runPickRound(sess);
}

function pickGenerateAgain(){
  const s = pickSession;
  if (s && !s.generating && !s.decision) runPickRound(s);
}

$('pickStop').onclick = () => {
  const s = pickSession;
  if (s && s.generating){ s.stopped = true; if (controller) controller.abort(); }
};
$('pickAgain').onclick = pickGenerateAgain;
$('pickInstrGo').onclick = pickGenerateAgain;
$('pickInstrClear').onclick = () => { $('pickInstr').value = ''; $('pickInstr').focus(); };
$('pickReject').onclick = () => decidePick(pickSession, { type: 'reject' });

$('btnMulti').onclick = () => {
  if (controller) return;
  if (filesLoading){ toast('Still reading your file, try again in a second', 'warn'); return; }
  const text = input.value.trim();
  if (text || draftFiles.length){
    input.value = ''; input.style.height = 'auto';
    const m = newUserMsg(text, takeDraftFiles());
    history.push(m);
    wrap.appendChild(makeRow(m));
    refreshUI();
    scrollDown();
    ensureChatId();
    scheduleSave();
  } else if (!history.length || history[history.length - 1].role !== 'user'){
    toast('Type a message first (or use “Best of ' + PICK_N + '” on a reply)', 'warn');
    return;
  }
  pickOfN();
};

// ============================================================
// Request preview
// ============================================================
async function showPreview(){
  const draft = input.value.trim();
  const extra = (draft || draftFiles.length)
    ? withAttachments({ role: 'user', content: draft }, draftFiles.slice()) : null;
  $('pvText').textContent = 'Loading…';
  $('pvNote').textContent = '';
  $('modal').classList.add('open');
  try {
    const res = await fetch('/api/preview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: wireMessages(extra) })
    });
    const p = await res.json();
    const lines = [p.method + ' ' + p.url];
    for (const [k, v] of Object.entries(p.headers)) lines.push(k + ': ' + v);
    lines.push('', JSON.stringify(p.body, null, 2));
    $('pvText').textContent = lines.join('\n');

    const msgs = p.body.messages;
    const textOf = c => typeof c === 'string' ? c : c.map(part => part.text || '').join('');
    const chars = msgs.reduce((a, x) => a + textOf(x.content).length, 0);
    let note = 'Profile ' + (p.profile || '?') + ' · ' + msgs.length + ' message' + (msgs.length === 1 ? '' : 's') + ' · ' +
      chars.toLocaleString() + ' characters (' + estimateSentTokens(wireMessages(extra)) + ' est. tokens). API key masked. Hidden and deleted messages not included.';
    note += p.system_prompt_enabled ? ' System prompt: enabled.' : ' System prompt: DISABLED (not sent).';
    if (draft) note += ' Includes the unsent text from the input box as the next user message.';
    if (p.retry.max_retries > 0 && p.retry.trigger_phrases.length){
      note += ' If a reply starts with one of [' + p.retry.trigger_phrases.join(', ') + '], the same request is sent again (up to ' + p.retry.max_retries + ' times).';
    }
    $('pvNote').textContent = note;
  } catch (e){
    $('pvText').textContent = 'Could not load preview: ' + e.message;
    logEvent('error', 'Preview failed: ' + e.message);
  }
}
$('btnPreview').onclick = showPreview;
$('btnPvClose').onclick = () => $('modal').classList.remove('open');
$('modal').addEventListener('click', e => { if (e.target === $('modal')) $('modal').classList.remove('open'); });
$('btnPvCopy').onclick = async () => {
  try {
    await navigator.clipboard.writeText($('pvText').textContent);
    $('btnPvCopy').textContent = 'Copied';
    setTimeout(() => { $('btnPvCopy').textContent = 'Copy'; }, 1200);
  } catch {}
};

// ============================================================
// Attachments
// ============================================================
const MAX_FILES = 10;
const MAX_FILE_BYTES = 10 * 1024 * 1024;     // images and PDFs
const MAX_TEXT_BYTES = 500 * 1024;
const MAX_IMAGE_SIDE = 2048;

function attachmentList(atts, onRemove){
  const box = document.createElement('div');
  box.className = 'att-list';
  atts.forEach((a, k) => {
    const el = document.createElement('div');
    el.className = 'att';
    el.title = a.name;
    if (a.kind === 'image'){
      const img = document.createElement('img');
      img.src = a.data; img.alt = a.name;
      el.appendChild(img);
    } else {
      const name = document.createElement('span');
      name.textContent = (a.kind === 'pdf' ? '📕 ' : '📄 ') + a.name;
      el.appendChild(name);
    }
    if (onRemove){
      const x = actBtn(el, '×', () => onRemove(k));
      x.title = 'Remove ' + a.name;
    }
    box.appendChild(el);
  });
  return box;
}

function paintDraftFiles(){
  const bar = $('attachBar');
  bar.replaceChildren();
  if (draftFiles.length){
    bar.appendChild(attachmentList(draftFiles, k => { draftFiles.splice(k, 1); paintDraftFiles(); }));
  }
}

function takeDraftFiles(){
  const out = draftFiles;
  draftFiles = [];
  paintDraftFiles();
  return out;
}

function readDataUrl(blob){
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(new Error('could not be read'));
    r.readAsDataURL(blob);
  });
}

// Large photos are scaled down so chats stay small and models accept them.
async function imageData(file){
  const url = await readDataUrl(file);
  if (file.type === 'image/gif') return url;
  const img = new Image();
  img.src = url;
  try { await img.decode(); } catch { throw new Error('is not a readable image'); }
  const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(img.width, img.height));
  if (scale === 1 && file.size <= 1.5 * 1024 * 1024) return url;
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(img.width * scale));
  canvas.height = Math.max(1, Math.round(img.height * scale));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff';                      // JPEG has no transparency
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.9);
}

async function fileToAttachment(file){
  const name = file.name || 'pasted-file';
  const isImage = /^image\/(png|jpeg|webp|gif)$/.test(file.type);
  const isPdf = file.type === 'application/pdf' || /\.pdf$/i.test(name);
  if (isImage || isPdf){
    if (file.size > MAX_FILE_BYTES) throw new Error('is larger than 10 MB');
    if (isImage) return { kind: 'image', name, data: await imageData(file) };
    const url = (await readDataUrl(file)).replace(/^data:[^;,]*/, 'data:application/pdf');
    const res = await fetch('/api/pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data: url }),
    });
    const out = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(out.error || 'could not be read');
    return { kind: 'pdf', name, data: out.text };
  }
  if (file.size > MAX_TEXT_BYTES) throw new Error('is larger than 500 KB of text');
  let text;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer());
  } catch { text = null; }
  if (text === null || text.includes('\u0000')) throw new Error('is not an image, PDF or text file');
  if (!text) throw new Error('is empty');
  return { kind: 'text', name, data: text };
}

async function addFiles(files){
  filesLoading++;
  try {
    for (const file of Array.from(files)){
      if (draftFiles.length >= MAX_FILES){ toast('At most ' + MAX_FILES + ' files per message', 'warn'); break; }
      try {
        draftFiles.push(await fileToAttachment(file));
        paintDraftFiles();
      } catch (e){
        toast((file.name || 'File') + ' ' + e.message, 'error', 4000);
      }
    }
  } finally {
    filesLoading--;
    focusComposer();
  }
}

$('btnAttach').onclick = () => $('fileInput').click();
$('fileInput').onchange = e => {
  const files = Array.from(e.target.files);
  e.target.value = '';
  addFiles(files);
};
input.addEventListener('paste', e => {
  const data = e.clipboardData;
  if (data && data.files.length && !data.getData('text/plain')){
    e.preventDefault();
    addFiles(data.files);
  }
});
for (const area of [log, document.querySelector('footer')]){
  area.addEventListener('dragover', e => {
    if (!e.dataTransfer.types.includes('Files')) return;
    e.preventDefault();
    document.body.classList.add('dropping');
  });
  area.addEventListener('dragleave', e => {
    if (!area.contains(e.relatedTarget)) document.body.classList.remove('dropping');
  });
  area.addEventListener('drop', e => {
    document.body.classList.remove('dropping');
    if (!e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
  });
}

// ============================================================
// Continue a reply
// ============================================================
const CONTINUE_PROMPT = 'Continue your previous reply exactly where it stopped. Output only the continuation: ' +
  'do not repeat any of it, do not add an introduction, and keep the same language, style and formatting.';

function joinContinuation(base, more){
  if (!more) return base;
  // the model opens the code block again although it is still open
  if ((base.match(/```/g) || []).length % 2) more = more.replace(/^\s*```[\w+-]+\n/, '');
  // the model repeats the end of the old text
  for (let n = Math.min(base.length, more.length, 200); n >= 12; n--){
    if (base.endsWith(more.slice(0, n))) return base + more.slice(n);
  }
  if (/[.!?,;:]["'”’*)]*$/.test(base) && /^[A-Za-z]/.test(more)) return base + ' ' + more;
  return base + more;
}

async function continueMessage(id){
  if (controller) return;
  const i = byId(id);
  if (i < 0) return;
  const m = history[i];
  const base = getMsgContent(m);
  if (m.role !== 'assistant' || !base) return;
  wrap.querySelectorAll('.row.error').forEach(n => n.remove());
  const row = rowOf(id);
  const bub = row.querySelector('.msg');

  const reqMsgs = history.slice(0, i).filter(x => !x.pending && !x.hidden).map(wireMsg);
  reqMsgs.push({ role: 'assistant', content: base }, { role: 'user', content: CONTINUE_PROMPT });
  const sentEst = estimateSentTokens(reqMsgs);

  let more = '', count = 0, tFirst = 0, tStart = performance.now(), pending = false;
  const paint = () => {
    pending = false;
    const stick = nearBottom();
    bub.innerHTML = md(joinContinuation(base, more));
    if (stick) scrollDown();
    setRail({ recv: String(count) });
  };

  controller = new AbortController();
  setBusy(true);
  bub.classList.add('cursor');
  setRail({ speed: '—', sent: String(sentEst), recv: '0', eta: '…', etaSub: 'continuing', progress: 0, state: 'streaming' });
  logEvent('request', 'Continue request (profile ' + config.active_profile + ')', { messages: reqMsgs.length, estSent: sentEst });

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ messages: reqMsgs }),
      signal: controller.signal,
    });
    if (!res.ok || !res.body) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    outer: for (;;){
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let k;
      while ((k = buf.indexOf('\n\n')) >= 0){
        const ev = buf.slice(0, k).trim(); buf = buf.slice(k + 2);
        if (!ev.startsWith('data:')) continue;
        const data = ev.slice(5).trim();
        if (data === '[DONE]') break outer;
        let j; try { j = JSON.parse(data) } catch { continue }
        if (j.retry){
          more = ''; count = 0; tFirst = 0; tStart = performance.now();
          logEvent('retry', 'Continue: retry ' + j.retry.attempt + '/' + j.retry.max);
          continue;
        }
        if (j.error){
          const em = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          addError('Continue: ' + em);
          logEvent('error', 'Continue upstream error: ' + em);
          continue;
        }
        const delta = j.choices && j.choices[0] && j.choices[0].delta;
        if (delta && delta.content){
          if (!tFirst) tFirst = performance.now();
          more += delta.content; count++;
          if (!pending){ pending = true; requestAnimationFrame(paint); }
        }
      }
    }
  } catch (err){
    if (err.name !== 'AbortError'){
      addError('Continue failed: ' + err.message);
      logEvent('error', 'Continue failed: ' + err.message);
    } else {
      logEvent('info', 'Continue stopped by user');
    }
  } finally {
    bub.classList.remove('cursor');
    const duration = performance.now() - tStart;
    const full = joinContinuation(base, more);
    if (full !== base){
      const old = m.versions[activeIdx(m)].meta || {};
      const reasoning = m.versions[activeIdx(m)].reasoning;
      addRefinedVersion(m, full);              // the shorter reply stays available with ‹ ›
      const meta = { tokens: (old.tokens || 0) + count, duration: (old.duration || 0) + duration,
                     ttft: old.ttft || (tFirst ? tFirst - tStart : 0) };
      m.versions[activeIdx(m)].meta = meta;
      if (reasoning) m.versions[activeIdx(m)].reasoning = reasoning;
      updateRowHeader(row, m);
      showRowMeta(m, meta.tokens, meta.duration, meta.ttft);
      scheduleSave();
      logEvent('done', 'Continued — ' + count + ' tok added');
    } else {
      toast('Nothing was added', 'warn');
    }
    bub.innerHTML = md(getMsgContent(m));
    setRail({ state: full !== base ? 'done' : null, eta: (duration / 1000).toFixed(2) + 's', etaSub: 'total', progress: 100 });
    controller = null;
    setBusy(false);
    updateTOC();
    focusComposer();
  }
}

// ============================================================
// Folders and tags
// ============================================================
function paintFilters(){
  const folders = [...new Set(allChats.map(c => c.folder).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  const tags = [...new Set(allChats.flatMap(c => c.tags || []))].sort((a, b) => a.localeCompare(b));
  if (folderFilter && !folders.includes(folderFilter)) folderFilter = null;
  for (const t of [...tagFilter]) if (!tags.includes(t)) tagFilter.delete(t);

  const sel = $('folderFilter');
  sel.replaceChildren(new Option('All folders', 'all'), new Option('No folder', 'none'),
                      ...folders.map(f => new Option('📁 ' + f, 'f:' + f)));
  sel.value = folderFilter === null ? 'all' : folderFilter === '' ? 'none' : 'f:' + folderFilter;
  $('folderList').replaceChildren(...folders.map(f => new Option(f)));

  $('tagFilter').replaceChildren(...tags.map(t => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'tag' + (tagFilter.has(t) ? ' on' : '');
    b.textContent = '#' + t;
    b.onclick = () => { if (!tagFilter.delete(t)) tagFilter.add(t); renderChatList(); };
    return b;
  }));
}

$('folderFilter').onchange = e => {
  const v = e.target.value;
  folderFilter = v === 'all' ? null : v === 'none' ? '' : v.slice(2);
  renderChatList();
};

async function togglePin(c){
  try {
    const res = await fetch('/api/chats/' + c.id, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pinned: !c.pinned }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    loadChatList();
  } catch (e){
    logEvent('error', 'Pin failed: ' + e.message);
    toast('Could not pin the chat', 'error');
  }
}

let orgChatId = null;
function organizeChat(c){
  orgChatId = c.id;
  $('orgFolder').value = c.folder || '';
  $('orgTags').value = (c.tags || []).join(', ');
  $('orgModal').classList.add('open');
  $('orgFolder').focus();
}

async function saveOrganize(){
  const id = orgChatId;
  try {
    const res = await fetch('/api/chats/' + id, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folder: $('orgFolder').value, tags: $('orgTags').value.split(',') }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    if (id === currentChatId) newChatFolder = '';
    $('orgModal').classList.remove('open');
    toast('Saved', 'success', 1500);
    loadChatList();
  } catch (e){
    logEvent('error', 'Organize failed: ' + e.message);
    toast('Could not save folder / tags', 'error');
  }
}
$('orgSave').onclick = saveOrganize;
$('orgClose').onclick = () => $('orgModal').classList.remove('open');
for (const id of ['orgFolder', 'orgTags']){
  $(id).addEventListener('keydown', e => { if (e.key === 'Enter'){ e.preventDefault(); saveOrganize(); } });
}

// ============================================================
// Keyboard shortcuts
// ============================================================
// Typing in the picker's instruction box: Enter = generate again, Esc = leave the box.
$('pickInstr').addEventListener('keydown', e => {
  e.stopPropagation();                       // never trigger 1-6 / Esc picker shortcuts while typing
  if (e.key === 'Enter' && !e.isComposing){
    e.preventDefault();
    pickGenerateAgain();
  } else if (e.key === 'Escape'){
    e.preventDefault();
    e.target.blur();
  }
});

document.addEventListener('keydown', e => {
  if (pickSession && $('pickModal').classList.contains('open')){
    if (e.key === 'Escape'){ e.preventDefault(); decidePick(pickSession, { type: 'reject' }); }
    else if (/^[1-9]$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey){
      const c = pickSession.cands[+e.key - 1];
      if (c && candChoosable(c)){ e.preventDefault(); decidePick(pickSession, { type: 'choose', k: c.i }); }
    }
    return;
  }
  const mod = e.ctrlKey || e.metaKey;
  if (e.altKey && !mod && e.code === 'KeyN'){
    e.preventDefault();
    toggleNotepad();
    return;
  }
  if (e.key === 'Escape'){
    for (const id of ['modal', 'orgModal', 'nameModal']){
      if ($(id).classList.contains('open')){ $(id).classList.remove('open'); return; }
    }
  }
  if (mod && e.key.toLowerCase() === 'b' && !e.shiftKey){
    e.preventDefault();
    $('btnChats').click();
  } else if (mod && e.key === ','){
    e.preventDefault();
    $('btnSettings').click();
  } else if (mod && e.key === '`'){
    e.preventDefault();
    toggleConsole();
  }
});

// ============================================================
// Boot
// ============================================================
(async () => {
  logEvent('info', 'Console ready');
  resetRail();
  initGreetings();
  initTags();
  initChatsPanel();
  let notesOpen = window.innerWidth > 820;
  try { if (localStorage.getItem(NOTE_OPEN_KEY) === '0') notesOpen = false; } catch {}
  if (notesOpen) toggleNotepad(true, false); else loadNote();

  const c = await loadConfig();
  if (!c.profiles[c.active_profile].api_key_set && c.config_exists){
    setStatus('error', 'No API key set');
    logEvent('info', 'No API key for profile ' + c.active_profile + ' — open Settings');
  }

  await loadChatList();
  refreshUI();

  let lastId = null;
  try { lastId = localStorage.getItem('lastChatId'); } catch {}
  if (lastId){
    try {
      const res = await fetch('/api/chats/' + lastId);
      if (res.ok){
        const data = await res.json();
        history = deserializeList(data.messages);
        currentChatId = lastId;
        currentChatTitle = data.title || '';
        wrap.innerHTML = '';
        appendRows(history);
        refreshUI();
        scrollDown();
        loadChatList();
        logEvent('info', 'Restored last chat "' + (currentChatTitle || 'Untitled') + '"', { messages: history.length });
      } else {
        try { localStorage.removeItem('lastChatId'); } catch {}
      }
    } catch {
      try { localStorage.removeItem('lastChatId'); } catch {}
    }
  }

  updateTOC();
  logEvent('info', 'Ready — active profile ' + c.active_profile);
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import threading
    import uvicorn
    import webbrowser

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    url = f"http://{host}:{port}"
    # 0.0.0.0 means "listen everywhere"; this computer reaches itself on 127.0.0.1
    local = f"http://127.0.0.1:{port}" if host in ("0.0.0.0", "::") else url

    server = uvicorn.Server(uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        timeout_graceful_shutdown=3,
    ))

    def stop():
        server.should_exit = True

    terminal.start(local, APP_DIR, CHATS_DIR, CONFIG_PATH, NOTEPAD_PATH, stop)

    # Schedule the default web browser to open the URL after 1.5 seconds
    threading.Timer(1.5, lambda: webbrowser.open(local)).start()

    server.run()
