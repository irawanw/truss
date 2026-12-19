"""Muse Glimmer chat for the OpenAI server.

The prompt is the model's own chat_template.jinja (it ends with `<|start|>assistant`). The reply is a run of messages,
each ` to=RECIPIENT<|message|>BODY` closed by `<|eom|>` (another message follows, opened with `<|start|>assistant`) or
`<|eot|>` (the turn is over). Recipient `self` is the reasoning, `user` the answer, `commentary` text shown while the model
goes on working; any other name is a tool call:

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

a string value as it is, any other as JSON. The parser is ported from Basalt's serve/models/museglimmer.py.
Interface (a chat dialect, server/engine.py): prompt(), stream(), parse() and the attributes below.
"""
import json
import re
import uuid

from server.tools import _schema_types, _value

BOS, START, MESSAGE = "<|begin_of_text|>", "<|start|>", "<|message|>"
EOM, EOT, END_TEXT = "<|eom|>", "<|eot|>", "<|end_of_text|>"
ENDS = (EOM, EOT, END_TEXT, START)
MAX_HEADER = 512   # characters without <|message|> that cannot be a header any more
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)">(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>', re.S)


def unattr(s: str) -> str:
    """A name as the template's esc_attr wrote it, back to its text."""
    for a, b in (("&quot;", '"'), ("&#39;", "'"), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        s = s.replace(a, b)
    return s


class MuseChat:
    sampling = dict(temperature=1.0, top_p=0.95, top_k=64, min_p=0.0)   # the model's generation_config.json
    efforts = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh",
               "max": "xhigh"}
    image_spans = False   # no image input
    think_tag = False   # the reasoning is a message, not a block the prompt opens: no </think> to ban or to feed
    turn_token = START
    stop_tokens = (EOT, END_TEXT)

    def __init__(self, chat):
        self.chat = chat

    def prompt(self, messages, tools=None, template_kwargs=None):
        """(prompt, thinking). The template cannot turn the reasoning off: off is its lowest strength."""
        kw = dict(template_kwargs or {})
        if kw.pop("enable_thinking", True) is False:
            kw["reasoning_effort"] = "low"
        return self.chat.prompt(messages, tools=tools, template_kwargs=dict(kw, bos_token=BOS)), True

    def stream(self, thinking, tools=None):
        return MuseStream(tools)

    def parse(self, text, thinking, finish="stop", tools=None):
        s, msg = MuseStream(tools), {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": []}
        for kind, x in s.push(None, text) + s.flush():
            if kind == "call":
                msg["tool_calls"].append({k: v for k, v in x.items() if k != "index"})
            else:
                msg[kind] += x
        return msg


class MuseStream:
    """The streaming reply: ("reasoning_content"|"content", text) deltas and ("call", whole call) events. `state` is
    "header" (a message's header is arriving), a text kind, or "call" (a tool message, read whole at its end); text is
    held back while it may still be the start of a marker."""

    def __init__(self, tools=None):
        self.state, self.buf, self.calls = "header", "", []
        self.types = _schema_types(tools)

    def push(self, tok, delta):
        self.buf += delta
        out = []
        while self._header() if self.state == "header" else self._body(out):
            pass
        return out

    def flush(self):
        """The end of the reply: the message in flight ends here (a tool message with a whole invoke is still a call)."""
        out, buf, self.buf = [], self.buf, ""
        if self.state == "call":
            self._emit_calls(out, buf)
        elif self.state != "header" and buf:
            out.append((self.state, buf))
        return out

    def _header(self):
        b = self.buf
        if b.startswith(START):
            self.buf = b[len(START):]
            return True
        at = b.find(MESSAGE)
        if at < 0:   # an end marker or too much text: not a header, so it is the answer
            if any(m in b for m in ENDS) or len(b) > MAX_HEADER:
                self.state = "content"
                return True
            return False
        head = b[:at].strip().removeprefix("assistant").strip()
        to = head.removeprefix("to=").strip()
        self.buf = b[at + len(MESSAGE):]
        self.state = ("reasoning_content" if to == "self" else
                      "content" if to in ("user", "commentary", "") or not self.types else "call")
        return True

    def _body(self, out):
        ends = [(i, m) for m in ENDS if (i := self.buf.find(m)) >= 0]
        if not ends:
            if self.state != "call":
                keep = max((k for m in ENDS for k in range(1, len(m)) if self.buf.endswith(m[:k])), default=0)
                text, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                if text:
                    out.append((self.state, text))
            return False
        i, m = min(ends)
        body, self.buf = self.buf[:i], self.buf[i + (0 if m == START else len(m)):]
        if self.state == "call":
            self._emit_calls(out, body)
        elif body:
            out.append((self.state, body))
        self.state = "header"
        return bool(self.buf)

    def _emit_calls(self, out, body):
        found = _INVOKE.findall(body)
        if not found and body.strip():   # a message to a tool with no whole call in it: text
            out.append(("content", body))
        for name, params in found:
            name = unattr(name)
            types = self.types.get(name) or {}
            args = {unattr(k): _value(v, types.get(unattr(k))) for k, v in _PARAM.findall(params)}
            call = {"index": len(self.calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
            self.calls.append(call)
            out.append(("call", call))
