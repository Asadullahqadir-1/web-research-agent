"""The tools the agent can call. All of them only read; none can change anything."""
import ast
import ipaddress
import operator
import os
import re
import socket
from functools import partial
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx
from ddgs import DDGS

MAX_PAGE_BYTES = 2_000_000
MAX_RESULT_CHARS = 4_000  # ten results must fit in the local model's memory window


# ---------- calculator ----------
OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.USub: operator.neg, ast.Pow: operator.pow,
}


def calculate(expression: str) -> str:
    """Arithmetic only. Walks the syntax tree instead of using eval, which could run any code."""
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](value(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("power too large")
            return OPS[type(node.op)](left, right)
        raise ValueError("only numbers and + - * / % ** are allowed")

    if len(expression) > 200:
        raise ValueError("expression too long")
    return str(value(ast.parse(expression, mode="eval").body))


# ---------- web pages ----------
class TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer"}

    def __init__(self):
        super().__init__()
        self.parts, self.skipping = [], 0

    def handle_starttag(self, tag, attrs):
        self.skipping += tag in self.SKIP

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1

    def handle_data(self, data):
        if not self.skipping and data.strip():
            self.parts.append(data.strip())


def check_public(url: str) -> None:
    """Refuse addresses inside the user's own machine or network."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("only http and https addresses are allowed")
    port = parts.port or (443 if parts.scheme == "https" else 80)
    for info in socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("that address is not on the public internet")


def fetch_page(url: str, client: httpx.Client | None = None) -> str:
    client = client or httpx.Client(timeout=15, headers={"User-Agent": "web-research-agent/1.0"})
    with client:
        for _ in range(5):
            check_public(url)  # checked again on every redirect
            with client.stream("GET", url, follow_redirects=False) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers["location"])
                    continue
                r.raise_for_status()
                kind = r.headers.get("content-type", "")
                if not kind.startswith(("text/", "application/json", "application/xhtml")):
                    raise ValueError(f"cannot read content of type {kind or 'unknown'}")
                body = b""
                for part in r.iter_bytes():
                    body += part
                    if len(body) > MAX_PAGE_BYTES:
                        break
                text = body.decode(r.encoding or "utf-8", errors="replace")
                if "html" in kind:
                    parser = TextExtractor()
                    parser.feed(text)
                    text = "\n".join(parser.parts)
                return text
    raise ValueError("too many redirects")


# One at a time, in this order. Asking for "any engine" also asks Mojeek, which made us wait 10 seconds for nothing.
ENGINES = ("yahoo", "brave", "duckduckgo", "startpage")


def wikipedia(query: str) -> list[dict]:
    """The last resort: Wikipedia's own search, which is made for programs and needs no key."""
    r = httpx.get("https://en.wikipedia.org/w/api.php", timeout=10, headers={"User-Agent": "web-research-agent/1.0"},
                  params={"action": "query", "list": "search", "srsearch": query, "srlimit": 4, "format": "json"})
    r.raise_for_status()
    return [{"title": hit["title"], "url": "https://en.wikipedia.org/wiki/" + hit["title"].replace(" ", "_"),
             "snippet": unescape(re.sub("<[^>]+>", "", hit["snippet"]))} for hit in r.json()["query"]["search"]]


def one_engine(engine: str, query: str) -> list[dict]:
    return [{"title": r["title"], "url": r["href"], "snippet": r["body"]}
            for r in DDGS(timeout=5).text(query, max_results=5, backend=engine)
            if r["href"].startswith("http")]  # some engines return links that only work on their own site


def web_search(query: str) -> list[dict]:
    searches = [partial(one_engine, engine) for engine in ENGINES] + [wikipedia]
    for search in searches:
        try:
            if results := search(query):
                return results
        except Exception:  # each engine fails in its own way, and the next one may work
            continue
    raise RuntimeError("no search engine answered. Try other words, or answer from what you have")


def passages(text: str, query: str, most: int = 700) -> str:
    """The parts of a page that are about the query, in their order. A whole page costs a slow model minutes."""
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 3}
    # A line on its own is often only half a fact, such as "Height" above "8,849 m"
    lines = [line for line in text.splitlines() if line.strip()]
    parts = [" ".join(lines[i:i + 4]) for i in range(0, len(lines), 4)]

    def score(part: str) -> int:
        found = sum(word in part.lower() for word in words)
        return found * 2 + bool(re.search(r"\d", part)) if found else 0

    best, size = set(), 0
    for i in sorted(range(len(parts)), key=lambda i: -score(parts[i])):
        if not score(parts[i]) or size >= most:
            break
        best.add(i)
        size += len(parts[i][:350])
    return "\n".join(parts[i][:350] for i in sorted(best))


# ---------- the toolbox ----------
def _schema(name, description, parameter, about):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": [parameter],
                       "properties": {parameter: {"type": "string", "description": about}}},
    }}


class Toolbox:
    """Runs tools for one question and remembers which pages the agent may open."""

    def __init__(self, question: str, search=web_search, fetch=fetch_page):
        self.search, self.fetch = search, fetch
        self.allowed = {u.rstrip(".,;)") for u in re.findall(r"https?://\S+", question)}
        self.opened: list[str] = []
        self.searched: dict[str, str] = {}
        self.docs_url, self.docs_key = os.getenv("DOC_CHAT_URL"), os.getenv("DOC_CHAT_KEY")
        self.tools = {
            "web_search": (self._search, _schema(
                "web_search", "Search the web. Returns titles, URLs and snippets.", "query", "Short search query")),
            "read_page": (self._read, _schema(
                "read_page", "Read a page. Only URLs from search results or the user's question work.",
                "url", "Exact URL")),
            "calculate": (calculate, _schema(
                "calculate", "Do exact arithmetic.", "expression", "For example (120-95)/95*100")),
        }
        if self.docs_url and self.docs_key:
            self.tools["ask_documents"] = (self._docs, _schema(
                "ask_documents", "Ask a question about the user's own uploaded documents.", "question", "Question"))

    @property
    def schemas(self) -> list[dict]:
        return [schema for _, schema in self.tools.values()]

    def run(self, name: str, arguments: dict) -> str:
        """Errors go back to the model as text, so it can try something else."""
        if name not in self.tools:
            return f"Error: there is no tool called {name}"
        function, schema = self.tools[name]
        parameter = schema["function"]["parameters"]["required"][0]
        if not isinstance(arguments, dict) or not isinstance(arguments.get(parameter), str):
            return f"Error: {name} needs a text argument called {parameter}"
        try:
            return function(arguments[parameter])[:MAX_RESULT_CHARS] or "(empty)"
        except Exception as e:
            return f"Error: {e}"

    def _search(self, query: str) -> str:
        key = " ".join(sorted(re.findall(r"\w+", query.lower())))
        if key in self.searched:
            return "You already searched for this. The result was:\n" + self.searched[key][:600]
        results = self.search(query)
        self.allowed.update(r["url"] for r in results)
        found = "\n\n".join(f"{r['title']}\n{r['url']}\n{r['snippet'][:300]}" for r in results) or "No results."
        found += self._look_inside(results, query)
        self.searched[key] = found
        return found

    def _look_inside(self, results: list[dict], query: str) -> str:
        """Opens the first page that can be read. The model was told to do this itself, and did not."""
        for result in results[:3]:
            try:
                if text := passages(self.fetch(result["url"]), query):
                    self.opened.append(result["url"])
                    return f"\n\nFrom the page {result['url']}:\n{text}"
            except Exception:
                continue
        return ""

    def _read(self, url: str) -> str:
        # Without this, text hidden in a web page could tell the agent to open
        # attacker.com/?data=<something private> and leak it.
        if url not in self.allowed:
            raise ValueError("open only URLs from search results or the user's question")
        text = self.fetch(url)
        self.opened.append(url)
        return text

    def _docs(self, question: str) -> str:
        r = httpx.post(self.docs_url.rstrip("/") + "/v1/ask", json={"question": question},
                       headers={"Authorization": f"Bearer {self.docs_key}"}, timeout=90)
        r.raise_for_status()
        return r.json()["answer"]
