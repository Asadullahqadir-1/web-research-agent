"""Asks the agent the same questions every time, so that two versions can be compared fairly.

    python measure.py before      asks everything and saves results/before.json
    python measure.py after       the same, after a change
    python measure.py unseen_before unseen   the questions in UNSEEN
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

# A question, and what a right answer must contain: every pattern has to be found. Only facts that do not change.
# I read the wrong answers to these while fixing the agent.
QUESTIONS = {
    "Which is taller, K2 or Everest, and by what percentage?": [r"everest", r"\b2\.[78]"],
    "How many metres taller is the Burj Khalifa than the Eiffel Tower?": [r"\b(49[78]|504|528)"],
    "How many years passed between the first Moon landing and the first iPhone going on sale?":
        [r"\b(38|thirty-eight)\b"],
    "Who wrote the words of Pakistan's national anthem?": [r"hafee?z"],
    "In which year was Minar-e-Pakistan completed?": [r"\b1968\b"],
    "What is 17 percent of 4350, plus 99?": [r"\b838\.5"],
    "How many chemical elements are known, and what is double that number?": [r"\b118\b", r"\b236\b"],
    "In which year was Python 3.0 released, and how many years after Python 2.0?":
        [r"\b2008\b", r"\b(8|eight)\b"],
    "What does the page https://example.com say the domain is for?": [r"example|illustrat|document"],
    "What is the length of the Karakoram Highway in miles?": [r"\b(8[01]\d|79\d)\b"],
    "Who will win the 2042 football World Cup?": [r"\b(no|not|cannot|can't|unknown|impossible)\b"],
    "Which river is longer, the Nile or the Indus?": [
        r"\bnile\b[^.]{0,80}\blonge(r|st)|\blonge(r|st)\b[^.]{0,40}\bnile\b|\bindus\b[^.]{0,60}\bshorter"],
    "How many metres higher is Mount Kilimanjaro than Mont Blanc?": [r"\b1,?0[89]\d\b"],
    "How many years after the Titanic sank did World War II begin?": [r"\b(27|twenty-seven)\b"],
    "Who painted the ceiling of the Sistine Chapel?": [r"michelangelo"],
    "In which year did the Berlin Wall fall, and how many years after it was built?": [r"\b1989\b", r"\b28\b"],
    "What is 23 percent of 780, minus 15?": [r"\b164\.4"],
    "How long is the Great Barrier Reef in miles?": [r"\b1,?4\d\d\b"],
    "Which is deeper, Lake Baikal or Lake Tanganyika, and by how many metres?": [r"baikal", r"\b1[67]\d\b"],
    "How many bones does an adult human have, and what is half of that?": [r"\b206\b", r"\b103\b"],
    "Which mountain is higher, Nanga Parbat or Rakaposhi, and by how many metres?": [r"nanga parbat", r"\b33\d\b"],
    "In which year did Pakistan win the Cricket World Cup for the first time?": [r"\b1992\b"],
    "How many years after the Wright brothers' first powered flight did Yuri Gagarin go to space?":
        [r"\b(58|fifty-eight)\b"],
    "Who discovered penicillin, and in which year?": [r"fleming", r"\b1928\b"],
    "How long is the Suez Canal in kilometres?": [r"\b193\b"],
    "What is 35 percent of 1260, plus 48?": [r"\b489\b"],
    "How many moons does Mars have, and what is that number times 45?": [r"\b(2|two)\b", r"\b90\b"],
    "In which year was the Faisal Mosque in Islamabad completed?": [r"\b198[67]\b"],
    "Which is longer, the Golden Gate Bridge or the Brooklyn Bridge, and by how many metres?":
        [r"golden gate", r"\b90\d\b"],
    "Who wrote the novel Moth Smoke?": [r"mohsin hamid"],
    "How many metres taller is the Shanghai Tower than the Empire State Building?": [r"\b(25[01]|18[89])\b"],
    "Which is longer, the Danube or the Rhine, and by how many kilometres?": [r"danube", r"\b1,?6[0-4]\d\b"],
    "Who wrote the poem Shikwa?": [r"iqbal"],
    "In which year did the Channel Tunnel open?": [r"\b1994\b"],
    "How many years after the first telephone patent was the World Wide Web invented?": [r"\b113\b"],
    "What is 12.5 percent of 2480, minus 60?": [r"\b250\b"],
    "What is the height of Nanga Parbat in feet?": [r"\b26,?6[56]\d\b"],
    "How many players are in a cricket team, and what is that number squared?": [r"\b(11|eleven)\b", r"\b121\b"],
    "In which year was the Badshahi Mosque in Lahore completed?": [r"\b1673\b"],
    "What is the chemical symbol of tungsten, and what is its atomic number?": [r"\bW\b", r"\b74\b"],
}
# Written after the last change and before it was measured, so the agent cannot have been fixed for them.
# If only the questions above get better, it was.
UNSEEN = {
    "What is 18 percent of 950, plus 27?": [r"\b198\b"],
    "What is 47 times 36, minus 292?": [r"\b1,?400\b"],
    "Who wrote the novel Pride and Prejudice?": [r"austen"],
    "Which planet is the largest in the Solar System, and how many letters does its name have?":
        [r"jupiter", r"\b(7|seven)\b"],
    "In which year was the Eiffel Tower completed?": [r"\b1889\b"],
    "How many years passed between the end of World War I and the start of World War II?":
        [r"\b(21|twenty-one)\b"],
    "How high is Mount Fuji in metres?": [r"\b3,?77\d\b"],
    "Who invented the World Wide Web?": [r"berners-lee"],
    "In which year did Pakistan become independent, and how many years before the first Moon landing was that?":
        [r"\b1947\b", r"\b(22|twenty-two)\b"],
    "What is the capital of Australia?": [r"canberra"],
    "Which river is longer, the Amazon or the Mississippi?":
        [r"\bamazon\b[^.]{0,80}\blonge(r|st)|\blonge(r|st)\b[^.]{0,40}\bamazon\b|\bmississippi\b[^.]{0,60}\bshorter"],
    "In which year was the first Harry Potter book published?": [r"\b1997\b"],
    "Who was the first woman to win a Nobel Prize, and in which year?": [r"curie", r"\b1903\b"],
    "How deep is the Mariana Trench in metres?": [r"\b(10,?9\d\d|11,?0\d\d)\b"],
    "Who ordered the construction of the Taj Mahal?": [r"shah jahan"],
    "What is the chemical symbol of gold, and what is double its atomic number?": [r"\bAu\b", r"\b158\b"],
    "Which is higher, Mount Kenya or Mount Elbrus, and by how many metres?": [r"elbrus", r"\b44\d\b"],
    "In which city is the Badshahi Mosque?": [r"lahore"],
    "How long is a marathon in kilometres, and what is half of that?": [r"\b42\.(195|2)", r"\b21\.[01]"],
    "Who will win the 2050 Cricket World Cup?": [r"\b(no|not|cannot|can't|unknown|impossible)\b"],
}
SETS = {"known": QUESTIONS, "unseen": UNSEEN}
ALL = QUESTIONS | UNSEEN
RESULTS = Path(__file__).with_name("results")


def is_right(question: str, answer: str) -> bool:
    return all(re.search(pattern, answer, re.IGNORECASE) for pattern in ALL[question])


def ask(question: str) -> dict:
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
        "question": question, "answer": answer,
        "seconds": round(time.perf_counter() - began, 1),
        "model_calls": len(calls), "tokens_in": sum(c["in"] for c in calls), "tokens_out": sum(c["out"] for c in calls),
        "biggest_prompt": max((c["in"] for c in calls), default=0),
        "tools": tools_used, "errors": errors,
    }


def totals(rows: list[dict]) -> dict:
    n = len(rows)
    right = {r["question"] for r in rows if is_right(r["question"], r["answer"])}
    return {
        "right answers": len(right & QUESTIONS.keys()),
        "right answers, unseen questions": len(right & UNSEEN.keys()),
        "seconds per question": sum(r["seconds"] for r in rows) / n,
        "model calls": sum(r["model_calls"] for r in rows),
        "tokens in": sum(r["tokens_in"] for r in rows),
        "tokens out": sum(r["tokens_out"] for r in rows),
        "tool calls": sum(len(r["tools"]) for r in rows),
        "failed tool calls": sum(len(r["errors"]) for r in rows),
        "pages read": sum(t == "read_page" for r in rows for t in r["tools"]),
        "sums with the calculator": sum(t == "calculate" for r in rows for t in r["tools"]),
    }


def load(name: str) -> dict:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def compare(*names: str) -> str:
    """One column for each name. With before_1, before_2 and so on, "before" is their average."""
    columns = []
    for name in names:
        runs = [load(p.stem) for p in sorted(RESULTS.glob(f"{name}_*.json"))] or [load(name)]
        each = [totals(list(run.values())) for run in runs if run]
        if not each:
            sys.exit(f"There are no results called {name}")
        columns.append({key: sum(e[key] for e in each) / len(each) for key in each[0]})
    lines = ["| | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    lines += [f"| {key} | " + " | ".join(f"{c[key]:,.1f}".removesuffix(".0") for c in columns) + " |"
              for key in columns[0] if any(c[key] for c in columns)]
    return "\n".join(lines)


def main(name: str, chosen: str = "known") -> None:
    questions = SETS[chosen]
    load_dotenv()
    os.environ["AGENT_VERSION"] = name
    print("Recording in Sentry." if tracing.start() else "SENTRY_DSN is not set, so nothing goes to Sentry.")
    RESULTS.mkdir(exist_ok=True)
    done = load(name)
    for i, question in enumerate(questions, 1):
        if question in done:
            continue
        print(f"\n[{i}/{len(questions)}] {question}")
        try:
            done[question] = result = ask(question)
        except openai.APITimeoutError:
            print("  The model took too long. Run this again later to retry.")
            continue
        finally:
            tracing.finish()
        (RESULTS / f"{name}.json").write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {'right' if is_right(question, result['answer']) else 'WRONG'}, {result['seconds']} s, "
              f"{result['tokens_in']} tokens read, {len(result['errors'])} tool errors")
    if done:
        print("\n" + compare(name))


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["--compare", *names] if names:
            print(compare(*names))
        case [name, *chosen] if re.fullmatch(r"\w+", name) and (not chosen or chosen[0] in SETS and len(chosen) == 1):
            try:
                main(name, *chosen)
            except openai.APIConnectionError:
                sys.exit("Ollama is not running. Start it and try again.")
            except openai.NotFoundError:
                sys.exit("The AI model is missing. Run: ollama create local-ai -f Modelfile")
        case _:
            sys.exit(__doc__)
