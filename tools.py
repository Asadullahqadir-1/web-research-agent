"""The tools the agent can call. All of them only read; none can change anything."""
import ast
import ipaddress
import operator
import os
import re
import socket
import time
from functools import partial
from html import unescape
from html.parser import HTMLParser
from itertools import zip_longest
from urllib.parse import quote, unquote, urljoin, urlsplit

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
    # Models copy numbers and signs the way people write them
    expression = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", expression)
    for sign, python in (("\u00d7", "*"), ("\u00f7", "/"), ("\u2212", "-"), ("^", "**")):
        expression = expression.replace(sign, python)
    return str(value(ast.parse(expression.strip(), mode="eval").body))


# ---------- web pages ----------
FACT = "- "  # how a line from a fact box starts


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


class FactBox(HTMLParser):
    """The box beside a Wikipedia article: "Elevation: 7,788 m". The plain text of the page leaves it out."""
    HIDDEN = {"style", "script", "sup"}

    def __init__(self):
        super().__init__()
        self.rows, self.cells, self.depth, self.hidden, self.done = [], [], 0, 0, False

    def handle_starttag(self, tag, attrs):
        if tag == "table" and not self.done and (self.depth or "infobox" in (dict(attrs).get("class") or "")):
            self.depth += 1
        elif self.depth:
            self.hidden += tag in self.HIDDEN
            if tag in ("th", "td"):
                self.cells.append("")
            elif tag in ("br", "li", "div") and self.cells:
                self.cells[-1] += " "

    def handle_endtag(self, tag):
        if not self.depth:
            return
        if tag in self.HIDDEN and self.hidden:
            self.hidden -= 1
        if tag == "tr":
            cells = [" ".join(cell.split()) for cell in self.cells]
            if len(cells) == 2 and all(cells):
                self.rows.append(f"{FACT}{cells[0]}: {cells[1][:120]}")
            self.cells = []
        if tag == "table":
            self.depth -= 1
            self.done = not self.depth

    def handle_data(self, data):
        if self.depth and self.cells and not self.hidden:
            self.cells[-1] += data


def fact_box(title: str) -> str:
    try:
        parser = FactBox()
        parser.feed(ask_wikipedia(action="parse", page=title, prop="text", section=0, redirects=1)["text"]["*"])
        return "\n".join(parser.rows)
    except Exception:  # many pages have none, and the text of the page is enough then
        return ""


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
    if client is None and url.startswith(WIKIPEDIA):  # clean text, without the menus of the page
        title = unquote(url.removeprefix(WIKIPEDIA)).split("#")[0]
        pages = ask_wikipedia(prop="extracts", explaintext=1, redirects=1, titles=title)["pages"]
        return f"{fact_box(title)}\n{next(iter(pages.values())).get('extract') or ''}".strip()
    client = client or httpx.Client(timeout=15, headers={"User-Agent": USER_AGENT})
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


WIKIPEDIA = "https://en.wikipedia.org/wiki/"
# Wikipedia asks programs to say what they are and where to reach the author, and refuses many that do not
USER_AGENT = "web-research-agent/1.0 (https://github.com/Asadullahqadir-1/web-research-agent)"


def ask_wikipedia(**params) -> dict:
    """Wikipedia's own interface for programs. It needs no key."""
    for wait in (2, 5, None):
        r = httpx.get("https://en.wikipedia.org/w/api.php", timeout=10, headers={"User-Agent": USER_AGENT},
                      params={"action": "query", "format": "json", **params})
        if r.status_code != 429 or wait is None:  # 429: asked too often
            break
        time.sleep(min(float(r.headers.get("retry-after") or wait), 10))
    r.raise_for_status()
    data = r.json()
    return data.get("query") or data["parse"]


def names_in(query: str) -> list[str]:
    """What the query calls by name: "Nile vs Indus river length" names Nile and Indus."""
    word = r"\b[a-z]?[A-Z0-9][\w.'-]*"  # also iPhone
    name = rf"{word}(?:\s+(?:of\s+(?:the\s+)?)?{word})*"
    found = (n for n in re.findall(name, query) if n.lower() not in SMALL_WORDS and re.search("[A-Z]", n))
    return list(dict.fromkeys(found))[:2]


def wikipedia(query: str) -> list[dict]:
    exact = [hit for name in names_in(query) for hit in
             ask_wikipedia(list="prefixsearch", pssearch=name, pslimit=1)["prefixsearch"]]
    if len(exact) == 2 and re.search(r"\b(vs|versus|or|than)\b", query):
        hits, first = [], exact  # two things to compare: their own pages say more than any search
    else:
        hits, first = exact + ask_wikipedia(list="search", srsearch=query, srlimit=8)["search"], []
    asked = words_of(query)

    def about(hit) -> float:
        """How much of the title was asked for: "Karakoram Highway" before "Karakoram" and "Pakistan"."""
        title = words_of(hit["title"])
        return len(title & asked) * len(title & asked) / (len(title) or 1)
    return [{"title": hit["title"], "url": WIKIPEDIA + quote(hit["title"].replace(" ", "_")),
             "snippet": unescape(re.sub("<[^>]+>", "", hit.get("snippet", "")))}
            for hit in first + sorted(hits, key=about, reverse=True)[:5]]


def one_engine(engine: str, query: str) -> list[dict]:
    return [{"title": r["title"], "url": r["href"], "snippet": r["body"]}
            for r in DDGS(timeout=5).text(query, max_results=5, backend=engine)
            if r["href"].startswith("http")]  # some engines return links that only work on their own site


def web_search(query: str) -> list[dict]:
    def attempt(search) -> list[dict]:
        try:
            return search(query)
        except Exception:  # each one fails in its own way, and the next one may work
            return []

    web = next(filter(None, (attempt(partial(one_engine, engine)) for engine in ENGINES)), [])
    known = attempt(wikipedia)
    # The first two from Wikipedia, then one from each in turn
    mixed = known[:2] + [r for pair in zip_longest(web, known[2:]) for r in pair if r]
    results = list({r["url"]: r for r in mixed}.values())[:5]
    if not results:
        raise RuntimeError("no search engine answered. Try other words, or answer from what you have")
    return results


SMALL_WORDS = set("a an and are between by did do does for from how in is it many much of on or than the to was were "
                  "what when where which who with".split())


def words_of(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower())) - SMALL_WORDS


# What the answer looks like when the query asks for a size or a time
NUMBERS = (
    (r"\b(height|high|higher|tall|taller|deep|deeper|depth|long|longer|length|width)\b",
     r"\d\s?(m|km|ft|mi|miles?|met(er|re)s?|kilomet(er|re)s?|feet)\b"),
    (r"\b(year|years|date|when)\b", r"\b1[0-9]{3}\b|\b20[0-9]{2}\b"),
)


def passages(text: str, query: str, most: int = 700) -> str:
    """The parts of a page that are about the query, in their order. A whole page costs a slow model minutes."""
    asked = words_of(query)
    wanted = next((number for ask, number in NUMBERS if re.search(ask, query.lower())), None)
    lines = text.split("\n")
    facts = [x for x in lines if x.startswith(FACT) and (words_of(x) & asked or wanted and re.search(wanted, x))]
    facts = "\n".join(sorted(facts, key=lambda x: -len(words_of(x) & asked))[:6])[:400]
    text = "\n".join(x for x in lines if not x.startswith(FACT))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", text) if len(s.strip()) > 2]
    # Short pieces are joined, because "Length" and "1,300 km" say nothing apart
    parts = [""]
    for sentence in sentences:
        if len(parts[-1]) + len(sentence) > 280 and parts[-1]:
            parts.append("")
        parts[-1] = f"{parts[-1]} {sentence}".strip()[:450]
    found = [words_of(pair) & asked for pair in parts]
    # A word that is everywhere on the page says little about where the answer is
    worth = {word: 1 / (1 + sum(word in f for f in found)) for word in asked}

    def score(i: int) -> float:
        return sum(worth[word] for word in found[i]) * (2 if re.search(wanted or r"\d", parts[i]) else 1)

    best, size = {0}, len(parts[0])  # a page starts with what matters most
    for i in sorted(range(len(parts)), key=score, reverse=True):
        if size >= most or not found[i]:
            break
        if i not in best:
            best.add(i)
            size += len(parts[i])
    return "\n".join([facts] * bool(facts) + [parts[i] for i in sorted(best)])


# ---------- the toolbox ----------
def _schema(name, description, parameter, about):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": [parameter],
                       "properties": {parameter: {"type": "string", "description": about}}},
    }}


def end_of(url: str) -> str:
    """Take off the punctuation of the sentence around an address, but not a bracket that belongs to it."""
    while url and (url[-1] in ".,;:!?\"'" or url[-1] == ")" and url.count(")") > url.count("(")):
        url = url[:-1]
    return url


class Toolbox:
    """Runs tools for one question and remembers which pages the agent may open."""

    def __init__(self, question: str, search=web_search, fetch=fetch_page):
        self.search, self.fetch = search, fetch
        self.allowed = {end_of(u) for u in re.findall(r"https?://\S+", question)}
        self.opened: list[str] = []
        self.results: list[str] = []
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
        self.results += [r["url"] for r in results[:3]]
        found = "\n\n".join(f"{r['title']}\n{r['url']}\n{r['snippet'][:160]}" for r in results[:4]) or "No results."
        found += self._look_inside(results, query)
        self.searched[key] = found
        return found

    def _look_inside(self, results: list[dict], query: str) -> str:
        """Opens the first two pages that can be read. The model was told to do this itself, and rarely did."""
        inside = ""
        for result in results[:4]:
            try:
                text = passages(self.fetch(result["url"]), query)
            except Exception:
                continue
            if text:
                self.opened.append(result["url"])
                inside += f"\n\nFrom the page {result['url']}:\n{text}"
            if inside.count("From the page") == 2:
                break
        return inside

    def _read(self, url: str) -> str:
        # Without this, text hidden in a web page could tell the agent to open
        # attacker.com/?data=<something private> and leak it.
        if url not in self.allowed:
            raise ValueError("open only URLs from search results or the user's question: "
                             + (", ".join(self.results[-3:]) or "none yet, so search first"))
        text = self.fetch(url)
        self.opened.append(url)
        return text

    def _docs(self, question: str) -> str:
        r = httpx.post(self.docs_url.rstrip("/") + "/v1/ask", json={"question": question},
                       headers={"Authorization": f"Bearer {self.docs_key}"}, timeout=90)
        r.raise_for_status()
        return r.json()["answer"]
