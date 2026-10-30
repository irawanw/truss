"""Loop guard: spot an agent that keeps saying the same line turn after turn, and answer that request from a cold
prompt read instead of the reused prompt cache.

Why: 10-30 the STRAND executor (oh-my-pi on this server) opened turn after turn with "The header is accurate." while
its prompt was served from the reused sequence (prompt cache + checkpoint). If a reused cache ever drifts from what a
fresh read of the same tokens would hold (an image conversation's rope offset, a checkpoint restored to the wrong
place), the model sees a corrupted past and repeats itself. A cold read rebuilds the sequence from the tokens alone,
so a cache fault cannot survive it; when the loop is the model's own, the cold read costs one slow prompt and changes
nothing else.

Inputs: the request's normalized chat messages. Output: (the repeated line or None, whether to read the request cold).
Rule: a line of at least MIN_CHARS characters that opens or appears in at least HITS of the last WINDOW assistant
messages. A reason is acted on at most once per COOLDOWN_S (the same loop must not make every later request a cold
read; a new line, or the same one after the cooldown, flushes again).
Gate: TRUSS_LOOP_FLUSH=1 turns the cold read on (default off: the loop is still logged).
Measured 10-30 (tests/server/cache_ab_live.py, flashnext-x31, ~15K-token prompts, greedy): the reused sequence, the
restored checkpoint and a cold read gave byte-identical replies in 2 of 2 trials; and a live cold read did not stop the
executor's loop. The loop was the model copying its own context, so the fix is a fresh agent session; the log line
is the signal for it.
How to change safely: tests/server/loop_guard_test.py pins the rule; keep MIN_CHARS high enough that short stock
lines ("Done.", "Let me check.") never count."""
import os
import time

WINDOW, HITS, MIN_CHARS, COOLDOWN_S = 8, 4, 20, 600


def _text(msg):
    """The assistant message's own text (content string or text parts, plus its reasoning if the client sent it)."""
    c = msg.get("content")
    parts = [c] if isinstance(c, str) else [p.get("text", "") for p in (c or []) if isinstance(p, dict)]
    r = msg.get("reasoning_content")
    return "\n".join([*(p for p in parts if p), *([r] if isinstance(r, str) else [])])


def repeated_line(messages):
    """The line that recurs across the recent assistant turns, or None."""
    turns = [m for m in messages if m.get("role") == "assistant"][-WINDOW:]
    seen = {}
    for m in turns:
        lines = {ln.strip() for ln in _text(m).replace(". ", ".\n").splitlines()}
        for ln in lines:
            if len(ln) >= MIN_CHARS:
                seen[ln] = seen.get(ln, 0) + 1
    hit = max(seen.items(), key=lambda kv: kv[1], default=(None, 0))
    return hit[0] if hit[1] >= HITS else None


class LoopGuard:
    """Per-server state: which reasons were acted on and when (the cooldown)."""

    def __init__(self, enabled=None, clock=time.monotonic):
        self.enabled = os.environ.get("TRUSS_LOOP_FLUSH", "0") == "1" if enabled is None else enabled
        self.clock, self.last = clock, {}

    def check(self, messages):
        """(the repeated line or None, whether to read this request cold)."""
        line = repeated_line(messages)
        if line is None:
            return None, False
        now = self.clock()
        if now - self.last.get(line, -COOLDOWN_S - 1) <= COOLDOWN_S:
            return None, False
        self.last[line] = now
        return line, self.enabled
