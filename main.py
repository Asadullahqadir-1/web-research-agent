"""Usage: python main.py "your question" """
import os
import sys

from dotenv import load_dotenv

from agent import run_agent
from tools import Toolbox

load_dotenv()

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit(__doc__)
    if not os.getenv("LLM_MODEL"):
        sys.exit("Copy .env.example to .env and set LLM_MODEL first.")
    toolbox = Toolbox(question)

    def show(name, arguments):
        detail = next(iter(arguments.values()), "") if isinstance(arguments, dict) else "(unreadable arguments)"
        print(f"  > {name}: {detail}", file=sys.stderr)

    print("\n" + run_agent(question, toolbox, on_step=show))
    if toolbox.opened:
        print("\nPages read:\n" + "\n".join(f"- {u}" for u in dict.fromkeys(toolbox.opened)))
