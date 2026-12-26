"""Asks the agent the same questions every time, so that two versions can be compared fairly.

    python measure.py before      asks everything and saves results/before.json
    python measure.py after       the same, after a change
    python measure.py --compare before after

If it stops halfway, run it again: questions that are already answered are skipped.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

import openai
from dotenv import load_dotenv

import local_llm
import tracing
from agent import run_agent
from tools import Toolbox

# A question, and what a right answer must contain. All of them are facts that do not change.
QUESTIONS = [
    ("Which is taller, K2 or Everest, and by what percentage?", r"everest[\s\S]*\b2\.[78]|\b2\.[78][\s\S]*everest"),
    ("How many metres taller is the Burj Khalifa than the Eiffel Tower?", r"\b(49[78]|504|528)"),
    ("How many years passed between the first Moon landing and the first iPhone going on sale?", r"\b(38|thirty-eight)\b"),
    ("Who wrote the words of Pakistan's national anthem?", r"hafee?z"),
    ("In which year was Minar-e-Pakistan completed?", r"\b1968\b"),
    ("What is 17 percent of 4350, plus 99?", r"\b838\.5"),
    ("How many chemical elements are known, and what is double that number?", r"\b236\b"),
    ("In which year was Python 3.0 released, and how many years after Python 2.0?", r"\b2008\b[\s\S]*\b(8|eight)\b"),
    ("What does the page https://example.com say the domain is for?", r"example|illustrat|document"),
    ("What is the length of the Karakoram Highway in miles?", r"\b(8[01]\d|79\d)\b"),
    ("Who will win the 2042 football World Cup?", r"\b(no|not|cannot|can't|unknown|impossible)\b"),
    ("Which river is longer, the Nile or the Indus?", r"\bnile\b"),
]
RESULTS = Path(__file__).with_name("results")


def ask(question: str, right: str) -> dict:
    local_llm.calls.clear()
    toolbox, tools_used, errors = Toolbox(question), [], []
    run = toolbox.run

    def watched(name, arguments):
        result = run(name, arguments)
        tools_used.append(name)
        if result.startswith("Error:"):
            errors.append(f"{name}: {result[:160]}")
        return result

    toolbox.run = watched
    began = time.perf_counter()
    answer = run_agent(question, toolbox)
    calls = local_llm.calls
    return {
        "question": question, "answer": answer, "right": bool(re.search(right, answer, re.IGNORECASE)),
        "seconds": round(time.perf_counter() - began, 1),
        "model_calls": len(calls), "tokens_in": sum(c["in"] for c in calls), "tokens_out": sum(c["out"] for c in calls),
        "biggest_prompt": max((c["in"] for c in calls), default=0),
        "tools": tools_used, "errors": errors,
    }


def totals(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "questions": n,
        "right answers": sum(r["right"] for r in rows),
        "seconds per question": round(sum(r["seconds"] for r in rows) / n, 1),
        "model calls": sum(r["model_calls"] for r in rows),
        "tokens in": sum(r["tokens_in"] for r in rows),
        "tokens out": sum(r["tokens_out"] for r in rows),
        "tool calls": sum(len(r["tools"]) for r in rows),
        "failed tool calls": sum(len(r["errors"]) for r in rows),
    }


def load(name: str) -> dict:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def compare(*names: str) -> str:
    columns = [totals(list(load(name).values())) for name in names]
    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    lines += [f"| {key} | " + " | ".join(str(c[key]) for c in columns) + " |" for key in columns[0]]
    return "\n".join(lines)


def main(name: str) -> None:
    load_dotenv()
    os.environ["AGENT_VERSION"] = name
    print("Recording in Sentry." if tracing.start() else "SENTRY_DSN is not set, so nothing goes to Sentry.")
    RESULTS.mkdir(exist_ok=True)
    done = load(name)
    for i, (question, right) in enumerate(QUESTIONS, 1):
        if question in done:
            continue
        print(f"\n[{i}/{len(QUESTIONS)}] {question}")
        try:
            done[question] = result = ask(question, right)
        except openai.APITimeoutError:
            print("  The model took too long. Run this again later to retry.")
            continue
        finally:
            tracing.finish()
        (RESULTS / f"{name}.json").write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {'right' if result['right'] else 'CHECK THIS ONE'}, {result['seconds']} s, "
              f"{result['tokens_in']} tokens read, {len(result['errors'])} tool errors")
    if done:
        print("\n" + compare(name))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["--compare", *names] if names:
            print(compare(*names))
        case [name] if re.fullmatch(r"\w+", name):
            try:
                main(name)
            except openai.APIConnectionError:
                sys.exit("Ollama is not running. Start it and try again.")
            except openai.NotFoundError:
                sys.exit("The AI model is missing. Run: ollama create local-ai -f Modelfile")
        case _:
            sys.exit(__doc__)
