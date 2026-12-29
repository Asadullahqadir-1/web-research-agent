"""Usage: python main.py "your question" """
import sys

import openai
from dotenv import load_dotenv

from agent import run_agent
from tools import Toolbox
import tracing

load_dotenv()

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        sys.exit(__doc__)
    toolbox = Toolbox(question)
    tracing.start()

    def show(name, arguments):
        detail = next(iter(arguments.values()), "") if isinstance(arguments, dict) else "(unreadable arguments)"
        print(f"  > {name}: {detail}", file=sys.stderr)

    try:
        print("\n" + run_agent(question, toolbox, on_step=show))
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
