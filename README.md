# Web Research Agent

[Watch the demo video (1:49)](docs/demo.mp4)

Ask a question. The agent plans, searches the web, reads pages, does the arithmetic and answers
with its sources. The agent loop is written from scratch, with no agent framework, so every
step is easy to see.

The AI runs on your computer for free. It needs no API key and no paid service.

1. Install [Ollama](https://ollama.com) and Python 3.11 or newer.
2. Create the AI model. This is a one-time download of about 3.3 GB, shared by all four apps in this set:

```
ollama create local-ai -f Modelfile
```

3. Run it:

```
pip install -r requirements.txt
python main.py "Which is taller, K2 or Everest, and by what percentage?"
python main.py "How long is the Indus?" --save indus.md     # keeps the answer and the pages it read
```

## How it works

1. The question and a list of tools go to the model.
2. The model either answers, or asks for a tool to be run.
3. `agent.py` runs the tool and sends the result back. A search also looks inside the first two pages it finds.
4. This repeats until there is an answer, or 10 steps have passed.
5. The answer is checked. If it is empty, has a number that is in no tool result, or only promises to do
   something, it goes back to the model, at most three times.

| Tool | What it does |
|---|---|
| `web_search` | Searches the web with no API key needed |
| `read_page` | Reads the text of a page |
| `calculate` | Exact arithmetic |
| `ask_documents` | Optional: asks your own files through `doc-chat-api` |

## Safety

Web pages can contain text written to trick an AI agent, so:

- Every tool only reads. None can send, buy or delete.
- `read_page` opens only URLs from search results or your question, so a page cannot steer the
  agent to an address that leaks data.
- Addresses on your own computer or network are refused, including after redirects.
- The calculator parses arithmetic and never runs code.

## See what the agent does

Set `SENTRY_DSN` in `.env` to record every run in [Sentry](https://sentry.io), which has a free plan. You see
each model call with its time and tokens, and each tool call with its result or error. The model still runs on
your computer, but **your questions, the pages read and the answers are sent to Sentry**. With `DOC_CHAT_KEY`
set, only times, token counts and tool names are sent.

![A trace in Sentry: one question took 46 minutes](docs/sentry/10-one-run-46-minutes.jpg)

`measure.py` asks the same 40 questions every time, so you can compare the agent before and after a change.
Add `unseen` for 20 more that the agent was not fixed for:

```
python measure.py before
python measure.py after
python measure.py --compare before after
```

The first and the last version, each asked all 60 questions three times, with `qwen2.5:3b` on the free computers
of GitHub Actions. Every answer is in `docs/results`:

| | First | Last |
|---|---:|---:|
| Failed tool calls | 177 of 369 | 59 of 413 |
| Right answers, 40 known questions | 96 of 120 | 98 of 120 |
| Right answers, 20 new questions | 48 of 60 | 54 of 60 |
| Average time for a question | 39 seconds | 57 seconds |
| Tokens read by the model | 359,392 | 729,199 |

The failures are mostly gone. The answers got only a little better, and a part of that can be luck.

On Windows, `START-HERE.bat` installs what is needed, asks for the key and starts the first test.

## Tests

`pytest` uses a scripted model, so it needs no key and no internet.

## Known limits

- A small local model makes more mistakes than a large one. Check its sources.
- The free search can be rate limited. Wait a little and try again if so.
- Pages that need JavaScript or a login cannot be read.
- If you connect private documents, words from them could end up in a web search. Leave
  `DOC_CHAT_URL` empty when that matters.
- The public-address check happens just before the connection, so it does not stop DNS
  rebinding. Run the agent in an isolated network if you host it for others.
