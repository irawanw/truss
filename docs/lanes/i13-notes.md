# I13 notes

## Stepping every ready slot in one cross-slot pass from the server (design only, no code yet)

1. The engine already does this and nothing in the server uses it: `engine::Pipeline::xrows` (src/engine/pipeline.h:34-37) is
   one pass of T rows where row t is one decode step of sequence slot t; its own comment says only tk-bench-xslot calls it.
2. The public C API has no door for it: src/api/truss_c.cu:232 `truss_eval_step_s(m, slot, tokens, n, step, logits)` is the
   only step entry and names one slot. Needed: `truss_eval_step_ready(m, slots[], tokens[], n, logits)` - gather, call xrows,
   return the rows run - plus the matching binding in server/truss_ctypes.py, which lists symbols explicitly (lines 69, 105).
3. The change point in server/generate.py is line 233: each request thread calls `self.call(slot, model.spec_step, nxt)` for
   its own slot, so a round is one row. Instead each thread publishes (slot, next token) to a ready queue and waits on its
   own anyio.Event; one owner thread drains up to `Pipeline::fetch_rows()` entries and makes ONE batched call per round.
4. That inverts the lock: today every request takes the engine lock itself, so with a batcher the lock belongs to the owner
   thread for the duration of the pass only - otherwise a second request cannot publish while a pass is in flight.
5. Sampling stays per request: greedy is the device argmax of its row; a sampled request copies its own logits row and
   samples afterwards with its own seed and temperatures, so one pass may mix greedy and sampled slots.
6. Prompts stay out of the batch (xrows is decode-only): a request still reading its prompt must not enter the ready queue,
   and a slot that finishes mid-round is simply not republished - its row was already paid for.
7. Cap the batch by the engine's own limit, `S * (1 + drafts) <= Pipeline::fetch_rows()` (tools/tk-bench/xslot.cu:259, 283),
   and let the rest wait a round rather than failing the pass.
8. Keep a fallback: if a family has no cross-slot path the owner retries that round one slot at a time, so the server degrades
   to today's behaviour instead of dropping requests.

## I16 state (implementation running; this is the resume note)

Built: `truss_xrows_ready` + `truss_decode_rows` + `truss_prefer_xslot` in src/api/truss_c.cu (uncommitted, golden
pending); bindings optional in server/truss_ctypes.py; `--batch-slots` (default off) in server/app.py ->
Engine.init_sequences -> server/batch.py (one owner thread, a ready queue, greedy single-token rows only, drafts=0,
prompts and sampled rows stay per-slot); the hook is server/generate.py's step(). Gates measured on GPU 1, 8 slots x
5120, chunk 4096, 256 tokens: option OFF is byte-identical to the old code on all 19 texts (gate 1 PASS); ON gives
decode C=8 14.40 s / 142.25 tok/s against C=1 8.31 s / 30.81 = 4.59x, mix C=8 35.72 s / 50.51 against the same
lanes run one at a time 80.39 s / 22.44 = 2.25x, 0 fallback lines. OPEN DEFECT: decode-only shape (8 lanes, SAME
139-token prompt) - 1 lane's text differs from its C=1 text from the FIRST token, decode after it fine; it moved
between runs (lane 7 in window C, lane 1 in two of three window E runs; once clean) so it is a timing race, and the
planner's H4 is that the prompt pass's logits row (m->logits, one per model; small_.res, one per stage) is rewritten
by an xrows round before that lane's first token is read. Next: stagger the lanes to confirm the overlap is the
trigger, then keep a batch round from starting while another slot is reading its prompt, re-measure the mix.
