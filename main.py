"""Usage: python main.py "your question" [--save answer.md]"""
import sys
from pathlib import Path

import openai
from dotenv import load_dotenv

from agent import run_agent
from tools import Toolbox
import tracing

load_dotenv()


def to_markdown(question: str, answer: str, pages: list[str]) -> str:
    sources = "\n".join(f"- <{url}>" for url in dict.fromkeys(pages))
    return f"# {question}\n\n{answer.strip()}\n" + (f"\n## Pages read\n\n{sources}\n" if sources else "")


if __name__ == "__main__":
    args, output = sys.argv[1:], None
    if len(args) > 2 and args[-2] == "--save":
        args, output = args[:-2], Path(args[-1])
        if output.exists():  # said now, not after minutes of research
            sys.exit(f"Error: {output} already exists. Choose another name.")
    question = " ".join(args).strip()
    if not question:
        sys.exit(__doc__)
    toolbox = Toolbox(question)
    tracing.start()

    def show(name, arguments):
        detail = next(iter(arguments.values()), "") if isinstance(arguments, dict) else "(unreadable arguments)"
        print(f"  > {name}: {detail}", file=sys.stderr)

    try:
        answer = run_agent(question, toolbox, on_step=show)
        print("\n" + answer)
        if output:
            output.write_text(to_markdown(question, answer, toolbox.opened), encoding="utf-8")
            print(f"\nSaved to {output}")
    except openai.APITimeoutError:
        sys.exit("The AI model took too long. Try a smaller one: see Modelfile.")
    except openai.APIConnectionError:
        sys.exit("Ollama is not running. Start it and try again.")
    except openai.NotFoundError:
        sys.exit("The AI model is missing. Run: ollama create local-ai -f Modelfile")
    except (RuntimeError, ValueError) as e:  # such as an address that is not on this computer
        sys.exit(f"Error: {e}")
    finally:
        tracing.finish()
    if toolbox.opened:
        print("\nPages read:\n" + "\n".join(f"- {u}" for u in dict.fromkeys(toolbox.opened)))
