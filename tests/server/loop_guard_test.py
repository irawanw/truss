"""Host-only test of server/loop_guard.py: a line repeated across >= HITS of the last WINDOW assistant turns is the
reason for a cold read, short stock lines never count, and one reason fires at most once per cooldown.

  python3 tests/server/loop_guard_test.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from server.loop_guard import COOLDOWN_S, HITS, LoopGuard, repeated_line  # noqa: E402

A = lambda t: {"role": "assistant", "content": t}
U = lambda t: {"role": "user", "content": t}
LOOP = "The header is accurate."

msgs = [U("go")] + [A(f"{LOOP} Next file number {i} is being edited now.") if i % 2 == 0 else U("tool result") for i in range(2 * HITS)]
assert repeated_line(msgs) == "The header is accurate.", repeated_line(msgs)
assert repeated_line(msgs[:-2]) is None                                   # HITS - 1 repeats: not a loop yet
assert repeated_line([A("Done.")] * 8) is None                            # short stock lines never count
assert repeated_line([A([{"type": "text", "text": LOOP}])] * HITS) == "The header is accurate."   # content parts

t = [0.0]
g = LoopGuard(enabled=True, clock=lambda: t[0])
assert g.check(msgs) == ("The header is accurate.", True)
assert g.check(msgs) == (None, False)                                     # same loop inside the cooldown: silent
t[0] = COOLDOWN_S + 1
assert g.check(msgs) == ("The header is accurate.", True)                 # again after the cooldown
assert LoopGuard(enabled=False).check(msgs) == ("The header is accurate.", False)   # default: logged, not flushed
print("loop_guard_test: ok")
