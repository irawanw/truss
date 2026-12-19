"""Batched decode steps (--batch-slots): one engine pass carrying one row per ready sequence.

Without this the server steps one sequence per engine call, so eight concurrent requests cost eight passes and eight
times the wall clock. The engine's cross-slot pass (engine::Pipeline::xrows, reached as truss_xrows_ready) takes up to
truss_decode_rows() rows of DIFFERENT sequences in one pass for about the cost of one - measured on PAW-27B-X3.1:
eight rows in 43 ms against 248 ms for the same eight run one at a time, with every row equal to that slot's solo run.

What joins a batch: greedy single-token steps, and - when a drafter is loaded - one speculative round per ready lane
(truss_spec_xstep: draft d rows per slot, ONE verify pass over S*(1+d) rows, accept each slot's matching prefix).
A prompt is a pass of its own and stays on the path it has always taken (the engine interleaves its chunks with the
decode rounds); a sampled request keeps its per-slot call, because sampling needs its own penalties, seed and logits
row while the batch returns one argmax per row.

Prefills are not driven from here on purpose: the owner only ever runs decode passes. A prompt that spans several
engine chunks releases the stage between them, which is where these rounds fit; cutting a prompt below --chunk would
move the row boundaries the kernels tile on (measured, server/engine.py) and change which token comes out first.
"""
import threading
import time

from server.truss_ctypes import TrussError

GATHER_MS = 2.0   # after the first row is ready, how long the owner waits for the lanes that could still join


class Batcher:
    """One owner thread runs the passes. A request publishes (slot, token), waits, and gets its row's answer back."""

    def __init__(self, model, log, busy_count, prefill=lambda: False, draft_max_slots=2):
        self.model, self.log, self.busy_count = model, log, busy_count
        self.draft_max_slots = draft_max_slots
        self.prefill = prefill        # True while some lane is reading its prompt
        self.rows = model.decode_rows()   # 0: this libtruss has no cross-slot call, so every lane stays on its own
        self.spec = getattr(model, "drafts", 0) > 0 and hasattr(model, "spec_xstep")
        self.lanes = max(1, self.rows // (model.drafts + 1)) if self.spec else self.rows
        self._ready = []                  # [(slot idx, token, event, box)], in arrival order
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="truss-batch")
        if self.rows:
            self._thread.start()

    def step(self, slot_idx, token):
        """This slot's next greedy token, batched with whoever else is ready. Raises TrussError for this slot alone."""
        if self.spec:
            raise RuntimeError("batcher: a drafter is loaded, use spec_step()")
        if self.prefill():
            # Another lane is reading its prompt. That pass samples its first token from the model's one logits row,
            # and a cross-slot pass writes rows of its own, so no round may slip between that pass and its sample:
            # this lane steps alone, exactly as it did before batching existed, and the two interleave as usual.
            tok, err = self._one(slot_idx, token)
            if err is not None:
                raise err
            return tok
        ev, box = threading.Event(), [0, None]
        with self._cond:
            self._ready.append((slot_idx, token, ev, box))
            self._cond.notify_all()
        ev.wait()
        if box[1] is not None:
            raise box[1]
        return box[0]

    def spec_step(self, slot_idx, token):
        """One speculative round for this slot: (emitted [anchor + accepted drafts], bonus token)."""
        if not self.spec:
            raise RuntimeError("batcher: no drafter loaded")
        if self.prefill():
            # A prompt is reading: one plain row, not a verify window (the window's state work would race the
            # prompt's caches). The lane still advances, and the next round drafts again.
            try:
                return [token], self.model.eval_argmax_s(slot_idx, [token])
            except TrussError as e:
                raise e
        ev, box = threading.Event(), [None, None]
        with self._cond:
            self._ready.append((slot_idx, token, ev, box))
            self._cond.notify_all()
        ev.wait()
        if box[1] is not None:
            raise box[1]
        return box[0]

    def _one(self, slot_idx, token):
        """The per-slot step: (token, error), so one lane's failure stays that lane's own."""
        try:
            return self.model.eval_argmax_s(slot_idx, [token]), None
        except TrussError as e:
            return 0, e
        except Exception as e:   # generate() unwinds on TrussError only, and a failed row must clear its cache
            return 0, TrussError(f"batched step failed: {e}")

    def _one_spec(self, slot_idx, token):
        try:
            return self.model.spec_step_s(slot_idx, token), None
        except TrussError as e:
            return None, e
        except Exception as e:
            return None, TrussError(f"batched speculative step failed: {e}")

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def _wait_ready(self):
        """Block until a lane wants a step, then hold the round open briefly so the other lanes join the same pass."""
        with self._cond:
            while not self._ready and not self._stop.is_set():
                self._cond.wait(0.05)
            if not self._ready:
                return []
            if self.prefill():   # see step(): no round beside a prompt pass, and the lanes are stepping solo anyway
                self._cond.wait(0.005)
                return []
            want = min(self.lanes, max(1, self.busy_count()))   # lanes that could still join this round
            deadline = time.time() + GATHER_MS / 1000.0
            while len(self._ready) < want and not self._stop.is_set() and time.time() < deadline:
                self._cond.wait(max(0.0002, deadline - time.time()))
            take, self._ready = self._ready[:self.lanes], self._ready[self.lanes:]
        return take

    def _loop(self):
        while not self._stop.is_set():
            take = self._wait_ready()
            if not take:
                continue
            try:
                if self.spec and 0 < len(take) <= self.draft_max_slots:
                    order = sorted(range(len(take)), key=lambda i: take[i][0])   # xverify wants ascending slots
                    emitted, after = self.model.spec_xstep([take[i][0] for i in order],
                                                           [take[i][1] for i in order])
                    res = [None] * len(take)
                    for pos, i in enumerate(order):
                        res[i] = ((emitted[pos], after[pos]), None)
                    self._deliver(take, res)
                else:
                    nxt = self.model.xrows_ready([t[0] for t in take], [t[1] for t in take])
                    if self.spec:   # too many lanes: one row each this round, reported as a draft-less round
                        self._deliver(take, [(([tok], nx), None) for (_, tok, _, _), nx in zip(take, nxt)])
                    else:
                        self._deliver(take, [(t, None) for t in nxt])
            except Exception as e:
                # One row can poison the whole pass (a sequence at the end of its context, say): every lane gets its
                # own call instead, so the healthy ones still advance and only the bad one sees the error.
                self.log(f"batch: a pass of {len(take)} rows failed ({e}); each lane gets its own call")
                self._deliver(take, self._solo(take))

    def _solo(self, take):
        """The per-slot path, row by row: [(answer, error)] aligned with take, one lane's failure not the others'."""
        if self.spec:
            return [self._one_spec(slot_idx, token) for slot_idx, token, _, _ in take]
        return [self._one(slot_idx, token) for slot_idx, token, _, _ in take]

    @staticmethod
    def _deliver(take, results):
        for (_, _, ev, box), (out, err) in zip(take, results):
            box[0], box[1] = out, err
            ev.set()
