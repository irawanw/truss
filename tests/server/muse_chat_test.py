"""Host-only test of the Muse Glimmer chat adapter (server/muse.py) and the incremental detokenizer: the model's own
template renders the prompt, the reply's messages come back as reasoning, content and tool calls, whole or streamed at
any split.

  python3 tests/server/muse_chat_test.py <directory with tokenizer.json and chat_template.jinja>
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from server.chat import Chat, Detokenizer  # noqa: E402
from server.muse import MuseChat  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit", "description": "Edit", "parameters": {
        "type": "object", "properties": {"text": {"type": "string"}, "opts": {"type": "object"}}}}}]
REPLY = (' to=self<|message|>Look at <a> & "b" first.<|eom|><|start|>assistant to=commentary<|message|>Reading it.<|eom|>'
         '<|start|>assistant to=read<|message|><atem:function_calls>\n<atem:invoke name="read">\n'
         '<atem:parameter name="path">src/7</atem:parameter>\n<atem:parameter name="limit">12</atem:parameter>\n'
         '</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=edit<|message|><atem:function_calls>\n'
         '<atem:invoke name="edit">\n<atem:parameter name="text">if (a < b) {\n  "x" } é</atem:parameter>\n'
         '<atem:parameter name="opts">{"all": true}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
ARGS = [("read", {"path": "src/7", "limit": 12}), ("edit", {"text": 'if (a < b) {\n  "x" } é', "opts": {"all": True}})]


def calls_of(cs):
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in cs]


def main():
    d = sys.argv[1]
    chat = Chat(os.path.join(d, "tokenizer.json"), open(os.path.join(d, "chat_template.jinja")).read())
    muse, rng = MuseChat(chat), random.Random(1)

    m = muse.parse(REPLY, True, "stop", TOOLS)
    assert m["reasoning_content"] == 'Look at <a> & "b" first.' and m["content"] == "Reading it.", m
    assert calls_of(m["tool_calls"]) == ARGS, m
    for _ in range(200):   # any split gives the same reply
        s, got, i = muse.stream(True, TOOLS), {"reasoning_content": "", "content": ""}, 0
        pairs = []
        while i < len(REPLY):
            n = rng.randint(1, 9)
            pairs += s.push(None, REPLY[i:i + n])
            i += n
        for k, x in pairs + s.flush():
            if k != "call":
                got[k] += x
        assert got["reasoning_content"] == m["reasoning_content"] and got["content"] == m["content"], got
        assert calls_of(s.calls) == ARGS
    assert muse.parse(" to=user<|message|>Hi", True)["content"] == "Hi"
    assert muse.parse(" to=self<|message|>cut sh", True, "length")["reasoning_content"] == "cut sh"
    half = REPLY[:REPLY.index("</atem:invoke>")]   # a call cut by max_tokens is text, not a call
    assert not muse.parse(half, True, "length", TOOLS)["tool_calls"]

    # the next turn's prompt continues this one: the engine's sequence is reused
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Read it <|eot|> now"}]
    p1, _ = muse.prompt(msgs, TOOLS, {"reasoning_effort": "high", "current_date": "2026-12-20"})
    assert p1.startswith("<|begin_of_text|><|start|>system<|message|>") and p1.endswith("<|start|>assistant")
    assert "< |eot|> now" in p1 and "Reasoning strength: 256." in p1
    asst = {"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning_content"],
            "tool_calls": [dict(c, function=dict(c["function"], arguments=json.loads(c["function"]["arguments"])))
                           for c in m["tool_calls"]]}
    msgs += [asst] + [{"role": "tool", "tool_call_id": c["id"], "content": "ok"} for c in m["tool_calls"]]
    p2, _ = muse.prompt(msgs, TOOLS, {"reasoning_effort": "high", "current_date": "2026-12-20"})
    assert p2.startswith(p1 + REPLY), p2[len(p1):][:900]
    assert "<|start|>tool edit<|message|>" in p2
    ids = chat.encode(p1)
    assert len(ids) < len(p1) / 2 and ids[0] == 200000 and [chat.token_id(t) for t in muse.stop_tokens] == [200008, 200001]
    assert "Reasoning strength: 8." in muse.prompt(msgs[:2], None, {"enable_thinking": False})[0]

    text = REPLY + " naïve 転基因 🙂🧪 \n\n\tx = 1 " * 5
    dt = Detokenizer(chat)
    ids = chat.encode(text)
    assert "".join(dt.push(t) for t in ids) == chat.tok.decode(ids, skip_special_tokens=False) == text
    print("muse chat: OK")


main()
