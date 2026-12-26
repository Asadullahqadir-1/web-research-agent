# Web Research Agent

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
```

## How it works

1. The question and a list of tools go to the model.
2. The model either answers, or asks for a tool to be run.
3. `agent.py` runs the tool and sends the result back. A search also looks inside the first page it finds.
4. This repeats until there is an answer, or 10 steps have passed.
5. The answer is checked. If it has a number that is in no tool result, or only promises to do something, it
   goes back to the model, at most twice.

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

`measure.py` asks the same 20 questions every time, so you can compare the agent before and after a change:

```
python measure.py before
python measure.py after
python measure.py --compare before after
```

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
