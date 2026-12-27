"""The console window: a live log of replies and a few typed commands.

The commands use the app's own local API, so they behave like the web page and
need no locking of their own.
"""
import json
import os
import sys
import threading
import time
import webbrowser
import zipfile
from collections import deque
from pathlib import Path

import httpx

HELP = """
  status          uptime, active profile and what was done this session
  open            open the app in your browser
  folder          open the folder with your chats and settings
  profile a|b|c   switch profile (no letter: list the profiles)
  test [a|b|c]    check the connection to the API
  chats [words]   newest chats, or the ones that mention the words
  backup          zip chats, notes and settings (API keys are left out)
  errors          the last errors
  log on|off      show or hide the line printed for every reply
  quit            stop the app
  help            this list
"""

_started = time.time()
_totals = {"replies": 0, "chars": 0, "failed": 0, "stopped": 0}
_errors = deque(maxlen=20)
_interactive = False
_show_log = True
_print_lock = threading.Lock()


def say(text: str = "", prompt: bool = False) -> None:
    """Print without ever failing on characters the console cannot show."""
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    text = str(text).encode(enc, "replace").decode(enc, "replace")
    with _print_lock:
        # a log line that arrives while the prompt is showing starts on top of it
        sys.stdout.write("\r" + text + "\n" + ("> " if prompt else ""))
        sys.stdout.flush()


def record(kind: str, profile: str, model: str, seconds: float, chars: int,
           error: str = "", stopped: bool = False) -> None:
    """Called by the app after every reply."""
    clock = time.strftime("%H:%M:%S")
    if error:
        _totals["failed"] += 1
        _errors.append(f"{clock}  {profile} {model}: {error}")
        result = "FAILED  " + error[:90]
    else:
        _totals["replies"] += 1
        _totals["stopped"] += stopped
        result = f"{chars:,} characters" + ("  (stopped)" if stopped else "")
    _totals["chars"] += chars
    if _interactive and _show_log:
        say(f"{clock}  {kind:<6} {profile}  {model}  {seconds:.1f}s  {result}", prompt=True)


class Commands:
    def __init__(self, url, app_dir, chats_dir, config_path, notepad_path, stop):
        self.url = url
        self.app_dir = Path(app_dir)
        self.chats_dir = Path(chats_dir)
        self.config_path = Path(config_path)
        self.notepad_path = Path(notepad_path)
        self.stop = stop
        # trust_env=False: a system proxy must not get requests meant for this PC
        self.http = httpx.Client(base_url=url, timeout=40.0, trust_env=False)

    def get(self, path, **kw):
        r = self.http.get(path, **kw)
        r.raise_for_status()
        return r.json()

    def run(self, line: str) -> bool:
        """Carry out one typed line. False means: stop reading commands."""
        name, _, arg = line.strip().partition(" ")
        name, arg = name.lower(), arg.strip()
        if not name:
            return True
        if name in ("quit", "exit", "stop"):
            say("Stopping...")
            self.stop()
            return False
        handler = getattr(self, "cmd_" + name, None)
        if handler is None:
            say(f'Unknown command "{name}". Type help.')
            return True
        try:
            handler(arg)
        except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
            say(f"That did not work: {e}")
        return True

    def cmd_help(self, arg):
        say(HELP)

    def cmd_status(self, arg):
        cfg = self.get("/api/config")
        letter = cfg["active_profile"]
        p = cfg["profiles"][letter]
        up = int(time.time() - _started)
        say(f"  Running at {self.url} for {up // 3600}h {up % 3600 // 60}m {up % 60}s")
        say(f"  Profile {letter}: {p['model']} at {p['base_url']}")
        say(f"  Replies: {_totals['replies']} ({_totals['stopped']} stopped, "
            f"{_totals['failed']} failed), {_totals['chars']:,} characters")

    def cmd_open(self, arg):
        webbrowser.open(self.url)
        say(f"Opened {self.url}")

    def cmd_folder(self, arg):
        say(str(self.app_dir))
        if hasattr(os, "startfile"):
            os.startfile(self.app_dir)          # Windows Explorer
        else:
            webbrowser.open(self.app_dir.as_uri())

    def cmd_profile(self, arg):
        cfg = self.get("/api/config")
        letter = arg.upper()
        if not letter:
            for k, p in cfg["profiles"].items():
                mark = "*" if k == cfg["active_profile"] else " "
                say(f"  {mark} {k}  {p['model']}  {p['base_url']}")
            return
        if letter not in cfg["profiles"]:
            say("There are profiles A, B and C.")
            return
        r = self.http.put("/api/config", json={"active_profile": letter})
        r.raise_for_status()
        say(f"Profile {letter} is now active. Reload the page to see it there.")

    def cmd_test(self, arg):
        letter = arg.upper()
        if letter and letter not in ("A", "B", "C"):
            say("There are profiles A, B and C.")
            return
        say("Testing...")
        r = self.http.post("/api/test", json={"profile": letter} if letter else {})
        r.raise_for_status()
        out = r.json()
        # "·" is not in every Windows code page
        say(f"  Profile {out['profile']}: {out['message']}".replace("·", "-"))

    def cmd_chats(self, arg):
        if arg:
            found = self.get("/api/chats/search", params={"q": arg})
            hits = found.get("results", found) if isinstance(found, dict) else found
            ids = [h["id"] for h in hits]
            chats = [c for c in self.get("/api/chats") if c["id"] in ids]
        else:
            chats = self.get("/api/chats")
        say(f"  {len(chats)} chat(s)" + (f' matching "{arg}"' if arg else ""))
        for c in chats[:10]:
            when = time.strftime("%d-%m %H:%M", time.localtime(c["updated_at"]))
            pin = "[pinned] " if c.get("pinned") else ""
            say(f"  {when}  {c['message_count']:>3} msgs  {pin}{c['title'][:60]}")

    def cmd_backup(self, arg):
        folder = self.app_dir / "backups"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"llmchat-{time.strftime('%Y%m%d-%H%M%S')}.zip"
        count = 0
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(self.chats_dir.glob("*.json")):
                z.write(f, "chats/" + f.name)
                count += 1
            if self.notepad_path.is_file():
                z.write(self.notepad_path, "notepad.json")
            if self.config_path.is_file():
                cfg = json.loads(self.config_path.read_text("utf-8"))
                for holder in [cfg, *(cfg.get("profiles") or {}).values()]:
                    holder.pop("api_key", None)
                z.writestr("config.json", json.dumps(cfg, indent=2))
        say(f"Saved {count} chat(s) to {target}")

    def cmd_errors(self, arg):
        if not _errors:
            say("No errors since the app started.")
        for e in _errors:
            say("  " + e)

    def cmd_log(self, arg):
        global _show_log
        if arg.lower() in ("on", "off"):
            _show_log = arg.lower() == "on"
        say("Reply log is " + ("on." if _show_log else "off."))


def start(url, app_dir, chats_dir, config_path, notepad_path, stop) -> None:
    """Show the welcome text and read commands in the background."""
    global _interactive
    say(f"\n LLM Chat is running at {url}")
    say(f" Your files are in {app_dir}")
    if sys.stdin is None or not sys.stdin.isatty():
        return                                  # started without a keyboard
    _interactive = True
    say(" Type help for commands. Closing this window stops the app.\n")
    commands = Commands(url, app_dir, chats_dir, config_path, notepad_path, stop)

    def read():
        while True:
            try:
                line = input("> ")
            except (EOFError, KeyboardInterrupt):
                return
            if not commands.run(line):
                return

    threading.Thread(target=read, daemon=True).start()
