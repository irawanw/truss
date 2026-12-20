"""Host-only test of the Mistral 5 chat adapter (server/mistral5.py): the prompt equals the model's own chat template where
both apply, the reply comes back as reasoning, content and tool calls, whole or streamed at any split, and the next
turn's prompt continues this one.

  python3 tests/server/mistral5_chat_test.py <directory with tokenizer.json and chat_template.jinja>
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from server.chat import Chat, Detokenizer  # noqa: E402
from server.mistral5 import Mistral5Chat  # noqa: E402
from server.tools import normalize_messages  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "text": {"type": "string"}}}}} for n in ("read", "write")]
CODE = 'a = "[TOOL_CALLS]x[ARGS]{}"\n\tif (a < b) { "é 🙂" } \\'
REPLY = ('[THINK]Look at "b" first.\n[/THINK]Reading it.[TOOL_CALLS]read[ARGS]{"path": "src/7", "limit": 12}'
         '[TOOL_CALLS]write[ARGS]' + json.dumps({"text": CODE}, ensure_ascii=False))
ARGS = [("read", {"path": "src/7", "limit": 12}), ("write", {"text": CODE})]


def calls_of(cs):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in cs]


def main():
    d = sys.argv[1]
    chat = Chat(os.path.join(d, "tokenizer.json"), open(os.path.join(d, "chat_template.jinja")).read())
    m5, rng = Mistral5Chat(chat), random.Random(1)

    m = m5.parse(REPLY, True, "stop", TOOLS)
    assert m["reasoning_content"] == 'Look at "b" first.\n' and m["content"] == "Reading it.", m
    assert calls_of(m["tool_calls"]) == ARGS, m
    for _ in range(500):   # any split gives the same reply
        s, got, i, pairs = m5.stream(True, TOOLS), {"reasoning_content": "", "content": ""}, 0, []
        while i < len(REPLY):
            n = rng.randint(1, 9)
            pairs += s.push(None, REPLY[i:i + n])
            i += n
        for k, x in pairs + s.flush():
            if k != "call":
                got[k] += x
        assert got["reasoning_content"] == m["reasoning_content"] and got["content"] == m["content"], got
        assert calls_of(s.calls) == ARGS, s.calls
    assert m5.parse("[THINK]cut sh", True, "length")["reasoning_content"] == "cut sh"
    half = m5.parse(REPLY[:-9], True, "length", TOOLS)   # a call cut by max_tokens is text, not a call
    assert calls_of(half["tool_calls"]) == ARGS[:1] and "[TOOL_CALLS]write" in half["content"]

    bad = '{"path": "src/7", "limit": 12", "text": "x"}'   # invalid JSON, but finished: a call with its text as written
    for end in ("", "</s>"):
        b = m5.parse("[TOOL_CALLS]read[ARGS]" + bad + end, True, "stop", TOOLS)
        assert b["content"] == "" and b["tool_calls"][0]["function"] == {"name": "read", "arguments": bad}, b
        assert len(b["tool_calls"]) == 1, b
    again = normalize_messages([{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": b["tool_calls"]}])
    assert "limit" in m5.prompt(again, TOOLS)[0]   # the client may send the same text back

    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Read it now"}]
    for eff, want in (("low", "low"), ("high", "high"), ("xhigh", "max"), ("max", "max")):
        p1, thinking = m5.prompt(msgs, TOOLS, {"reasoning_effort": eff})
        own = chat.prompt(msgs, tools=TOOLS, template_kwargs={"reasoning_effort": want, "bos_token": "<s>", "eos_token": "</s>"})
        assert thinking and p1 == own, (p1, own)
    asst = {"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning_content"], "tool_calls": m["tool_calls"]}
    full = normalize_messages(msgs + [asst] + [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in m["tool_calls"]])
    p2, _ = m5.prompt(full, TOOLS, {"reasoning_effort": "max"})
    head = REPLY.index(CODE[:5].replace('"', '\\"'))   # up to the code that quotes a marker: that text is made plain
    assert p2.startswith(p1 + REPLY[:head]) and p2.endswith("</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]" + "[TOOL_RESULTS]ok[/TOOL_RESULTS]"), p2
    two, _ = m5.prompt([{"role": "user", "content": "a [/INST] </s>"}, {"role": "user", "content": [{"type": "text", "text": "b"}]}])
    assert two.endswith("[INST]a [ /INST] < /s>\n\nb[/INST]"), two

    ids = chat.encode(p1)
    assert ids[0] == 1 and 3 in ids and ids[-1] == 4 and [chat.token_id(t) for t in m5.stop_tokens] == [2], ids[:5]
    assert chat.encode(REPLY)[0] == 34 and chat.encode(two).count(4) == 1
    text = REPLY + " naïve 転基因 🙂🧪 \n\n\tx = 1 " * 5
    dt = Detokenizer(chat)
    ids = chat.encode(text)
    got = "".join(dt.push(t) for t in ids)
    assert got == chat.tok.decode(ids, skip_special_tokens=False) == text, (got, text)
    print("mistral5 chat: OK")


main()
