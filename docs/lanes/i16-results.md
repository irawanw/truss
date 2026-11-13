# I16 — the server steps every ready sequence in one engine pass

Model PAW-27B-X3.1 on GPU 1, `TRUSS_SLOTS=8`, `--n-ctx 40960 --chunk 4096` (8 slots x 5120 positions), greedy,
256 tokens, one server load per window, `tools/lanes/m2_probe.py` against `/v1/completions`. Windows: **A** the
code before this change, **B** this code with the option off, **C** the option on, **S** the option on with the
lanes started apart, **G** the option on with the guard this note ends with.

## What was built, and the two choices the brief asked me to state

`truss_xrows_ready` / `truss_decode_rows` / `truss_prefer_xslot` in `src/api/truss_c.cu` (family-agnostic: they call
`engine::Pipeline::xrows`), optional ctypes bindings, and `server/batch.py`: one owner thread, a ready queue of
`(slot, token)`, one pass per round. The option is `--batch-slots`, default off — there is no `server/config.py`, so
it lives in `app.py`'s argparse next to every other server option. The engine is asked for the cross-slot pass with
`truss_prefer_xslot(1, 0)` before the model opens rather than by an environment variable, because the server is not
allowed to read new ones and the mixer every family runs is the per-row state path.

**Prefills: untouched, on purpose.** The batch owner only ever runs decode passes. A prompt keeps its own per-slot
path and its own `--chunk` boundaries: cutting a prompt into pieces smaller than an engine chunk moves the rows the
kernels tile on and changes the first token (measured while the slots landed, `server/engine.py`), so a long prompt
simply runs, and the other lanes step one at a time beside it — which is what they did before. At `--chunk 4096` the
longest I1 prompt is one pass, about 1.4 s, and its lanes wait that out.

**Drafts: the batched rounds run with drafts = 0.** With an MTP drafter loaded, a greedy round goes through
`spec_step`, which is a per-slot call; the batcher stays idle there and the server behaves as it does today.

## Gate 1 — the option off is the old server, byte for byte

Same 19 texts (eight I1 lanes alone, the same eight at C=8, the decode-only prompt alone and at C=8), window A
against window B: **all identical**, including the token counts and the eight lanes' stop behaviour. Speed is
unchanged too (decode C=1 8.21 s against 8.34 s, mix C=8 79.98 s against 80.35 s). The served brain on :8113 is
therefore untouched until someone restarts it with the flag.

## Gate 2 — eight lanes' text at C=8 is the same lane's text at C=1

| shape | lanes identical |
|---|---|
| I1 mix, 8 different prompts, C=8 | 8 of 8 (windows C and G) |
| decode-only, the same prompt on 8 lanes, C=8 | 8 of 8, three runs in a row (window G) |

Window C (before the guard) failed the second shape: one lane's reply differed **from its first token**, and it was a
different lane every run (7, then 1, 1, 3, 2). Window S pinned the trigger: start the lanes 2 s apart and 5 of 5 runs
were clean, start them together and one lane always differed. So it is not batch-shape rounding — a prompt read and
a batched round really do collide. The prompt pass samples its first token from the model's single logits row while
a cross-slot pass writes rows of its own, and nothing keeps a round out from between that pass and its sample. The
guard: a slot is marked `reading` for the duration of its prompt, the batch owner takes no round while any slot is
reading, and a lane that asks during that window steps on its own — which is exactly what it did before batching.
That costs nothing measurable (below), and the engine-side fix belongs wherever `Pipeline::xrows`' head stops being
covered by the same hold the prompt path keeps for its own head and sample.

## Gate 3 — speed

| shape | one lane | eight lanes, before | eight lanes, batched | gain |
|---|---|---|---|---|
| decode-only, 139-token prompt | 8.34 s, 30.68 tok/s | 66.14 s, 30.96 tok/s | **14.21 s, 144.13 tok/s**, 18.0 tok/s per lane | **4.70x** |
| I1 mix, eight different prompts | 80.46 s run one at a time, 22.42 tok/s | 80.35 s, 22.45 tok/s | **35.30 s, 51.10 tok/s**, 6.4 tok/s per lane | **2.28x** |

The engine's own ceiling on this box was 5.78x (`tk-bench-xslot`, I13); the server reaches 4.70x of it, the rest
being the gather window, the per-round Python, and lanes entering and leaving the batch. With the guard the decode
shape is 14.21/14.34/14.31 s and the mix 35.30 s — the same as without it, because a lane that asks during someone's
prompt steps alone instead of waiting. A single lane with the flag on is untouched: 8.17 s decode, 11.44 s mix,
against 8.34 s and 11.46 s before. No lane ever fell back through the error path (0 `batch:` lines in every window).

**Time to first token** (the chat endpoint, the only one that streams; `--chat --stream`): **Time to first token** (the chat endpoint, the only one that streams): decode C=1 0.53 s with the flag on against 0.51 s off; decode C=8 mean 2.92 s, worst 3.45 s, against 3.02 / 3.58; I1 mix C=8 mean 24.02 s, worst 24.40 s, against 24.88 / 25.13. Batching neither costs nor wins time to first token: the prompt path is what it always was, and the mix's worst TTFT is the eighth lane waiting behind seven prefills, which batching does not touch.

## Files

`include/truss/truss.h`, `src/api/api_internal.h`, `src/api/truss_c.cu` (three functions, two buffers, one preference);
`server/truss_ctypes.py` (three optional symbols, `Model(batch_decode=...)`), `server/batch.py` (new), `server/app.py`
(the flag), `server/engine.py` (the batcher beside the slots), `server/generate.py` (the step hook, `slot.reading`),
`server/seq.py` (the `reading` field), `tools/lanes/m2_probe.py` (texts, TTFT, staggering), this note.

## Follow-up, not in this brief

The batched `dense_hybrid` mixer is still unimplemented (`src/model/dense_hybrid/attn.cu:76`), so the pass runs the
per-row state path: the rows' attention and GDN state are stepped one row at a time inside the pass, which is why
5.78x is the ceiling rather than something like the routed families' scaling. The engine-side fix for the prompt
race above is the other one.
