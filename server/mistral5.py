"""Mistral 5 (NemoChonk) chat for the OpenAI server. Prompt rendering and reply parser are ported from Basalt's
serve/models/mistral5.py (the release's v15 instruct format); interface: a chat dialect (server/engine.py).

    <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][json][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort":
    "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer[TOOL_CALLS]NAME[ARGS]{json}</s>
    [TOOL_RESULTS]result[/TOOL_RESULTS]

The model opens its reasoning itself. Consecutive messages of one role are one turn, their texts a blank line apart.
Control-token text inside a message is kept out of the control vocabulary by a space after its bracket: `[ INST]`.
"""
import json
import re
import uuid

EOS, THINK, THINK_END, CALL, ARGS = "</s>", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
HOLD = (THINK, THINK_END, CALL, ARGS, EOS)
_CONTROL = re.compile(r"\[(?=/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_RESULTS|MODEL_SETTINGS|THINK|TOOL_CALLS|"
                      r"TOOL_CONTENT|ARGS|CALL_ID|IMG|IMG_BREAK|IMG_END|PREFIX|MIDDLE|SUFFIX|AUDIO|BEGIN_AUDIO)\])"
                      r"|<(?=(?:/?s|unk|pad|SPECIAL_\d+)>)")


def plain(text: str) -> str:
    """Message text without control tokens."""
    return _CONTROL.sub(lambda m: m.group() + " ", text)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text") or "" for p in content or [] if isinstance(p, dict))


def _tool(t):
    f = t.get("function", t)
    return {"type": "function", "function": {"name": f.get("name", ""), "description": f.get("description", ""),
                                             "parameters": f.get("parameters", {})}}


def _dump(x) -> str:
    return plain(json.dumps(x, ensure_ascii=False))


def render(messages, tools=None, effort="high") -> str:
    out, head, i = ["<s>"], False, 0
    while i < len(messages):
        role, end = messages[i].get("role"), i + 1
        while role in ("user", "assistant") and end < len(messages) and messages[end].get("role") == role:
            end += 1
        run, i = messages[i:end], end
        if role in ("system", "developer"):
            out.append("[SYSTEM_PROMPT]" + plain(_text(run[0].get("content"))) + "[/SYSTEM_PROMPT]")
        elif role == "user":
            if not head:   # the tools and the settings stand ahead of the first user turn
                if tools:
                    out.append("[AVAILABLE_TOOLS]" + _dump([_tool(t) for t in tools]) + "[/AVAILABLE_TOOLS]")
                out.append("[MODEL_SETTINGS]" + json.dumps({"reasoning_effort": effort}) + "[/MODEL_SETTINGS]")
                head = True
            texts = [t for t in (_text(m.get("content")) for m in run) if t]
            out.append("[INST]" + plain("\n\n".join(texts)) + "[/INST]")
        elif role == "assistant":
            text = False   # the last piece is text
            for m in run:
                if m.get("reasoning_content"):
                    out.append(THINK + plain(m["reasoning_content"]) + THINK_END)
                    text = False
                if t := _text(m.get("content")):
                    out.append(("\n\n" if text else "") + plain(t))
                    text = True
            for m in run:
                for c in m.get("tool_calls") or []:
                    f = c.get("function", c)
                    a = f.get("arguments", {})
                    out.append(CALL + plain(f.get("name", "")) + ARGS + (plain(a) if isinstance(a, str) else _dump(a)))
            out.append(EOS)
        elif role == "tool":
            out.append("[TOOL_RESULTS]" + plain(_text(run[0].get("content"))) + "[/TOOL_RESULTS]")
        else:
            raise ValueError(f"unknown role {role!r}")
    return "".join(out)


class Mistral5Chat:
    sampling = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)   # the model's generation_config.json
    efforts = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}
    image_spans = False   # no image input yet
    think_tag = False   # the model opens and closes its own block
    turn_token = "[INST]"
    stop_tokens = (EOS,)

    def __init__(self, chat):
        self.chat = chat

    def prompt(self, messages, tools=None, template_kwargs=None):
        """(prompt, thinking). The release has no switch for the reasoning: off is its lowest effort."""
        kw = template_kwargs or {}
        effort = "low" if kw.get("enable_thinking", True) is False else kw.get("reasoning_effort") or "high"
        effort = self.efforts.get(effort, effort)
        if effort not in ("low", "high", "max"):
            raise ValueError(f"reasoning_effort {effort!r}: use low, high or max")
        return render(messages, tools, effort), True

    def stream(self, thinking, tools=None):
        return Mistral5Stream()

    def parse(self, text, thinking, finish="stop", tools=None):
        s, msg = Mistral5Stream(), {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": []}
        for kind, x in s.push(None, text) + s.flush():
            if kind == "call":
                msg["tool_calls"].append({k: v for k, v in x.items() if k != "index"})
            else:
                msg[kind] += x
        return msg


class Mistral5Stream:
    """The streaming reply: ("reasoning_content"|"content", text) deltas and ("call", whole call) events. Text that may
    still grow into a marker is held back; a marker inside a JSON string of a call's arguments is the arguments' text."""

    def __init__(self):
        self.state, self.buf, self.calls = "content", "", []
        self.name, self.args = None, ""
        self.in_str = self.esc = False   # inside a JSON string of the arguments
        self.lead = True                 # nothing of the answer written yet: leading newlines are format

    def push(self, tok, delta):
        self.buf += delta
        out = []
        while self._call(out) if self.state == "call" else self._body(out):
            pass
        return out

    def flush(self):
        out, buf, self.buf = [], self.buf, ""
        if self.state == "call":
            if self.name is None:
                self._emit(out, "content", CALL + buf)
            else:
                self.args += buf.removesuffix(EOS)
                self._end_call(out)
            self.state = "content"
        else:
            self._emit(out, self.state, buf)
        return out

    def _emit(self, out, kind, text):
        if kind == "content" and self.lead:
            text = text.lstrip("\n")
            self.lead = not text
        if text:
            out.append((kind, text))

    def _held(self, marks):
        return max((k for m in marks for k in range(1, len(m)) if self.buf.endswith(m[:k])), default=0)

    def _body(self, out):
        marks = {THINK_END: "content"} if self.state == "reasoning_content" else {THINK: "reasoning_content", CALL: "call"}
        found = [(at, m) for m in marks if (at := self.buf.find(m)) >= 0]
        if found:
            at, m = min(found)
            self._emit(out, self.state, self.buf[:at])
            self.buf, self.state = self.buf[at + len(m):], marks[m]
            return True
        cut = len(self.buf) - self._held(HOLD)
        self._emit(out, self.state, self.buf[:cut])
        self.buf = self.buf[cut:]
        return False

    def _call(self, out):
        if self.name is None:
            at = self.buf.find(ARGS)
            if at < 0:
                return False
            self.name, self.buf = self.buf[:at].strip(), self.buf[at + len(ARGS):]
        at = self._next_call()
        cut = at if at >= 0 else len(self.buf) - self._held((CALL, EOS))
        self.args += self.buf[:cut]
        self.buf = self.buf[cut:]
        if at < 0:
            return False
        self._end_call(out)
        self.buf = self.buf[len(CALL):]
        return True

    def _next_call(self):
        """Where the next call starts in the arguments (-1: not yet), and the string state after the text passed."""
        in_str, esc, cut = self.in_str, self.esc, len(self.buf) - self._held((CALL, EOS))
        for i, c in enumerate(self.buf):
            if i == cut:   # held back: scanned again with the next delta
                break
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "[" and self.buf.startswith(CALL, i):
                return i
        self.in_str, self.esc = in_str, esc
        return -1

    def _end_call(self, out):
        raw, name = self.args.strip().removesuffix(EOS).rstrip(), self.name
        self.name, self.args, self.in_str, self.esc = None, "", False, False
        try:
            args = json.loads(raw) if raw else {}
        except ValueError:
            args = None
        if isinstance(args, dict):
            args = json.dumps(args, ensure_ascii=False)
        elif name and raw.startswith("{") and raw.endswith("}"):
            args = raw   # a finished call with invalid JSON stays a call, its text as written, as in vLLM's Mistral parser
            # (_extract_args_json): the client answers it with a result or an error; as plain text it would end the turn
        else:            # a call cut by the token limit: the text as the model wrote it
            return self._emit(out, "content", CALL + name + ARGS + raw)
        call = {"index": len(self.calls), "id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": args}}
        self.calls.append(call)
        out.append(("call", call))
