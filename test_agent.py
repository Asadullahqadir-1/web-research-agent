"""Run with: pytest   (no API key or internet needed)"""
import json
import socket

import httpx
import pytest
from openai.types.chat import ChatCompletionMessage

import tools
from agent import problem_with, run_agent
from tools import Toolbox, calculate, check_public, fetch_page


def calls(*items):
    return ChatCompletionMessage.model_validate({"role": "assistant", "tool_calls": [
        {"id": f"c{i}", "type": "function",
         "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
        for i, (name, args) in enumerate(items)]})


def says(text):
    return ChatCompletionMessage(role="assistant", content=text)


def script(*replies):
    """A pretend model that plays fixed replies and records what it was sent."""
    queue, seen = list(replies), []

    def llm(messages, tools):
        seen.append((list(messages), tools))
        return queue.pop(0)
    return llm, seen


def fake_search(query):
    return [{"title": "Lahore", "url": "https://example.com/lahore", "snippet": "A city."}]


def test_agent_searches_reads_and_answers():
    llm, seen = script(calls(("web_search", {"query": "lahore"})),
                       calls(("read_page", {"url": "https://example.com/lahore"})),
                       says("Done"))
    box = Toolbox("Tell me about Lahore", fake_search, lambda url: "Page text")
    assert run_agent("Tell me about Lahore", box, llm) == "Done"
    assert seen[-1][0][-1]["content"] == "Page text"
    assert set(box.opened) == {"https://example.com/lahore"}


def test_bad_tool_calls_are_reported_not_fatal():
    llm, seen = script(calls(("web_search", "{broken"), ("delete_all", {}), ("calculate", {"expression": "1/0"})),
                       says("ok"))
    assert run_agent("q", Toolbox("q", fake_search), llm) == "ok"
    results = [m["content"] for m in seen[-1][0] if m["role"] == "tool"]
    assert len(results) == 3 and all(r.startswith("Error") for r in results)


def test_step_limit_forces_an_answer_without_tools():
    llm, seen = script(*[calls(("calculate", {"expression": "1+1"}))] * 3, says("Best guess"))
    assert run_agent("q", Toolbox("q"), llm, max_steps=3) == "Best guess"
    assert seen[-1][1] is None


def test_agent_cannot_open_urls_it_was_told_about_by_a_page():
    box = Toolbox("Summarise https://example.com/a.", fake_search, lambda url: "text")
    assert box.run("read_page", {"url": "https://example.com/a"}) == "text"
    assert box.run("read_page", {"url": "https://evil.test/?secret=1"}).startswith("Error")


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://169.254.169.254/latest", "http://[::1]/",
                                 "http://10.0.0.5/", "file:///etc/passwd"])
def test_private_addresses_are_refused(url):
    with pytest.raises(ValueError):
        check_public(url)


def test_redirect_to_private_address_is_refused(monkeypatch):
    def resolve(host, port, **_):
        ip = "93.184.215.14" if host == "ok.example" else host
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
    monkeypatch.setattr(tools.socket, "getaddrinfo", resolve)
    transport = httpx.MockTransport(lambda r: httpx.Response(302, headers={"location": "http://127.0.0.1/admin"}))
    with pytest.raises(ValueError, match="public internet"):
        fetch_page("http://ok.example/", httpx.Client(transport=transport))


def test_page_text_leaves_out_scripts(monkeypatch):
    monkeypatch.setattr(tools, "check_public", lambda url: None)
    html = "<html><script>bad()</script><h1>Title</h1><p>Body</p></html>"
    transport = httpx.MockTransport(lambda r: httpx.Response(200, html=html))
    assert fetch_page("http://ok.example/", httpx.Client(transport=transport)) == "Title\nBody"


def test_calculator_is_exact_and_refuses_code():
    assert calculate("(120-95)/95*100").startswith("26.3")
    for bad in ["__import__('os')", "9**9**9", "'a'*9"]:
        with pytest.raises((ValueError, SyntaxError)):
            calculate(bad)


def test_search_goes_on_to_the_next_engine(monkeypatch):
    asked = []

    def engine(name, query):
        asked.append(name)
        if name == tools.ENGINES[0]:
            raise TimeoutError
        return [] if name == tools.ENGINES[1] else [{"title": "t", "url": "https://a.example", "snippet": "s"}]
    monkeypatch.setattr(tools, "one_engine", engine)
    monkeypatch.setattr(tools, "wikipedia", lambda query: [{"title": "w", "url": "https://w.example", "snippet": ""}])
    assert [r["title"] for r in tools.web_search("q")] == ["w", "t"]
    assert asked == list(tools.ENGINES)[:3]


def test_search_says_so_when_nothing_answers(monkeypatch):
    def broken(*_):
        raise TimeoutError
    monkeypatch.setattr(tools, "one_engine", broken)
    monkeypatch.setattr(tools, "wikipedia", broken)
    assert Toolbox("q").run("web_search", {"query": "q"}).startswith("Error: no search engine answered")


def test_a_search_looks_inside_the_first_readable_page():
    def fetch(url):
        if url.endswith("broken"):
            raise ValueError
        return "Menu\nLogin\nAbout\nHelp\nThe Karakoram Highway\nLength\n1,300 km\n(810 mi)\nBuy a hat"

    def search(query):
        return [{"title": "x", "url": f"https://example.com/{end}", "snippet": ""} for end in ("broken", "good")]
    box = Toolbox("q", search, fetch)
    found = box.run("web_search", {"query": "karakoram highway length"})
    assert "810 mi" in found
    assert box.opened == ["https://example.com/good"]


def test_the_same_search_is_not_done_twice():
    count = []
    box = Toolbox("q", lambda query: count.append(1) or fake_search(query), lambda url: "")
    box.run("web_search", {"query": "Lahore city"})
    assert "already searched" in box.run("web_search", {"query": "city lahore"})
    assert len(count) == 1


def test_an_empty_answer_or_a_plan_is_sent_back():
    llm, seen = script(says(""), says("We can use the calculate tool:"), says("It is done"))
    assert run_agent("q", Toolbox("q"), llm) == "It is done"
    assert "empty" in seen[1][0][-1]["content"]


def test_a_number_from_nowhere_is_sent_back():
    llm, seen = script(calls(("web_search", {"query": "x"})), says("That is 18 years."),
                       calls(("calculate", {"expression": "2007-1969"})), says("That is 38 years."))
    box = Toolbox("q", lambda q: [{"title": "1969, 2007", "url": "https://a.example", "snippet": ""}], lambda url: "")
    assert run_agent("How long?", box, llm) == "That is 38 years."
    assert "18" in seen[2][0][-1]["content"]


def test_an_answer_that_only_promises_is_sent_back():
    llm, _ = script(says("Let's calculate it."), calls(("calculate", {"expression": "2*118"})), says("It is 236."))
    assert run_agent("What is 2 times 118?", Toolbox("q"), llm) == "It is 236."


def test_the_agent_gives_up_checking_after_three_tries():
    llm, seen = script(*[says("It is 777.")] * 4)
    assert run_agent("How many?", Toolbox("q"), llm) == "It is 777."
    assert len(seen) == 4


def test_the_same_number_can_be_written_in_two_ways():
    from agent import numbers
    assert numbers("8,849 m and 5.0") == numbers("8849 and 5")


def test_only_the_parts_about_the_question_are_taken():
    filler = "The highway has many visitors who take photos of the mountains every summer. " * 40
    page = f"The Karakoram Highway is a road.\n{filler}\nIts total length is 1,300 km (810 mi).\n{filler}"
    found = tools.passages(page, "length of the Karakoram Highway in miles")
    assert found.startswith("The Karakoram Highway is a road") and "810 mi" in found
    assert len(found) < 1200


def test_wikipedia_puts_the_page_that_was_asked_for_first(monkeypatch):
    titles = ["Pakistan", "Karakoram", "Karakoram Highway"]
    monkeypatch.setattr(tools, "ask_wikipedia", lambda **_: {
        "prefixsearch": [], "search": [{"title": t, "snippet": ""} for t in titles]})
    assert tools.wikipedia("Karakoram Highway length")[0]["url"].endswith("/Karakoram_Highway")


@pytest.mark.parametrize("query, names", [
    ("Nile vs Indus river length", ["Nile", "Indus"]), ("When was Minar-e-Pakistan completed", ["Minar-e-Pakistan"]),
    ("Which is taller, K2 or Mount Everest", ["K2", "Mount Everest"]), ("number of known elements", []),
])
def test_names_in_a_query_are_found(query, names):
    assert tools.names_in(query) == names


def test_the_fact_box_is_read_and_only_the_useful_rows_are_given():
    parser = tools.FactBox()
    parser.feed('<table class="infobox vcard"><tr><th colspan="2">Rakaposhi</th></tr><tr><th>Elevation</th>'
                '<td><style>.x{}</style>7,788 m<sup>[1]</sup><br>(25,551 ft)</td></tr>'
                '<tr><th>Country</th><td>Pakistan</td></tr></table><table><tr><th>No</th><td>5 m</td></tr></table>')
    assert parser.rows == ["- Elevation: 7,788 m (25,551 ft)", "- Country: Pakistan"]
    found = tools.passages("\n".join(parser.rows) + "\nRakaposhi is a mountain in Pakistan.", "Rakaposhi height")
    assert found == "- Elevation: 7,788 m (25,551 ft)\nRakaposhi is a mountain in Pakistan."


def test_a_sum_of_found_numbers_is_not_a_number_from_nowhere():
    messages = [{"role": "system", "content": ""}, {"role": "user", "content": "Which is deeper?"},
                {"role": "tool", "content": "Baikal: 1,642 m. Tanganyika: 1,470 m."}]
    assert problem_with("Baikal: 1,642 m - 1,470 m = 172 m deeper.", messages) is None
    assert "535" in problem_with("Baikal (1,642 m) is 535 m deeper than Tanganyika (1,470 m).", messages)


def test_only_the_first_tool_calls_of_a_long_list_are_run():
    llm, seen = script(calls(*[("calculate", {"expression": f"{i}+1"}) for i in range(48)]), says("ok"))
    run_agent("q", Toolbox("q"), llm)
    assert sum(m["role"] == "tool" for m in seen[-1][0]) == 5
    assert len(seen[-1][0][2]["tool_calls"]) == 5


def test_brackets_in_an_address_are_kept():
    java = "https://en.wikipedia.org/wiki/Java_(island)"
    assert Toolbox(f"Read {java}.").allowed == {java} and Toolbox(f"Read this (see {java}).").allowed == {java}
    assert Toolbox("Is https://a.example/x, right?").allowed == {"https://a.example/x"}


def test_calculator_reads_sums_as_people_write_them():
    assert calculate("1,200*3") == "3600" and calculate("1,234,567 \u2212 7") == "1234560"
    assert calculate("8 \u00d7 3") == "24" and calculate("6 \u00f7 2") == "3.0" and calculate("2^10") == "1024"
    with pytest.raises(ValueError):
        calculate("1,20")


def test_a_wrong_setting_gives_one_clear_line():
    import os
    import subprocess
    import sys
    from pathlib import Path
    main = Path(__file__).with_name("main.py")
    r = subprocess.run([sys.executable, str(main), "Hello"], capture_output=True, text=True,
                       env={**os.environ, "OLLAMA_URL": "https://example.com/v1", "SENTRY_DSN": ""})
    assert r.returncode == 1 and "Traceback" not in r.stderr and "must point to this computer" in r.stderr


def test_saved_answer_lists_each_page_once():
    from main import to_markdown
    text = to_markdown("Why?", "Because. ", ["https://a.example", "https://b.example", "https://a.example"])
    assert text == "# Why?\n\nBecause.\n\n## Pages read\n\n- <https://a.example>\n- <https://b.example>\n"
    assert to_markdown("Why?", "Because.", []) == "# Why?\n\nBecause.\n"
