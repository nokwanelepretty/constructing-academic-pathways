"""Question history, stored ONLY in a file on this computer.

Nothing is sent anywhere. The file is listed in .gitignore so it is never
pushed to GitHub. "Delete all history" in the sidebar removes it.
"""
import json
from pathlib import Path

HISTORY_FILE = Path("data/history.json")
MAX_ENTRIES = 50


def load_history():
    try:
        entries = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return entries if isinstance(entries, list) else []
    except (OSError, ValueError):
        return []


def add_entry(entry):
    entries = (load_history() + [entry])[-MAX_ENTRIES:]
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_FILE.write_text(
        json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    return entries


def clear_history():
    try:
        HISTORY_FILE.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        HISTORY_FILE.write_text("[]", encoding="utf-8")
