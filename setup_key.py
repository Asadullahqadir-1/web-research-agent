"""Asks once for the Sentry key (DSN) and keeps it in .env, which never goes to GitHub."""
import re
import sys
from pathlib import Path

FILE = Path(__file__).with_name(".env")
DSN = re.compile(r"https://\w+@[\w.-]+/\d+")


def key_in(text: str) -> str | None:
    """Finds the key even when the whole line of code around it was pasted."""
    found = DSN.search(text)
    return found[0] if found else None


def save(dsn: str, file: Path = FILE) -> None:
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    lines = [line for line in lines if not line.startswith("SENTRY_DSN=")]
    file.write_text("\n".join([*lines, f"SENTRY_DSN={dsn}"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    known = FILE.exists() and any(
        line.startswith("SENTRY_DSN=") and key_in(line) for line in FILE.read_text(encoding="utf-8").splitlines())
    if not known:
        print("\nIn Sentry: create a project, choose Python, and copy the DSN. It starts with https://")
        for _ in range(3):
            if dsn := key_in(input("Paste it here (right-click) and press Enter: ")):
                save(dsn)
                print("Saved.\n")
                break
            print("That is not a DSN. It looks like https://abc123@o123.ingest.us.sentry.io/456")
        else:
            sys.exit(1)
