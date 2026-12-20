# Serving PAW-30B-X3.2 (Muse Glimmer 1.5 30B) with TRUSS

One GPU, no CPU tier: the whole model, the drafter and a 262,144-token context stay on one 24 GB card.

## What you need

| | |
|---|---|
| GPU | one 24 GB RTX 30-series card (sm_86). Tested on an RTX 3090 |
| VRAM | 22.4 GB used with the 4.0 bpw pack, the drafter and 262,144 tokens of context; a smaller pack or `--n-ctx` uses less |
| Disk | about 19 GB for the 4.0 bpw pack, the drafter and the tokenizer |
| Software | Linux, CUDA 12 or newer, CMake 3.24+, Python 3.10+ (`fastapi uvicorn anyio numpy transformers torch`) |

Build, download and start: see the model card (README.md on Hugging Face, `docs/hf/PAW-30B-X3.2.md` in the repo).
`chat_template.jinja` must sit next to `tokenizer.json`.

## Settings

| flag or variable | meaning |
|---|---|
| `--mtp`, `--drafts 15` | the DFlash2 drafter and the most tokens it may propose per round; the engine picks the number from the drafter's confidence and the measured cost of a round. Leave both out for plain decoding |
| `--n-ctx` | context tokens. Only the 13 global layers grow with it; the 39 local layers and the drafter keep a ring of their 2,048-token window |
| `--chunk 2048` | prompt rows per pass; 4,096 was not faster |
| `TRUSS_PREFILL_INT8=0` | fp16 prompt reading: about 0.003 lower KL, slower |
| `TRUSS_REASONING_EFFORT` | the server's default when a request names none: `low`, `medium`, `high` or `xhigh` |
| `CUDA_VISIBLE_DEVICES` | the card to use |

Sampling defaults come from the request; the values Meta recommends are in `generation_config.json`.

## Reading the log

```
truss serve: prompt 7853 tokens = 7634 reused + 219 read in 396 ms (552.5 tok/s), 111 generated in 500 ms (222.2 tok/s), ...
```

`read` is the prefill speed of the tokens that were not cached (a few hundred tokens always look slow), `generated` the
decode speed. `drafts accepted N of N` counts accepted drafts only, so it is not an acceptance rate.

## Troubleshooting

- **"illegal memory access" after a short follow-up message:** builds before 2026-12-20 (commit `03799dc`) had a bug for
  reads of 17 to 24 tokens. Update and rebuild.
- When the GPU context is lost the server exits, so run it under a supervisor (systemd, pm2) that restarts it.
- Images are refused: the vision encoder is not supported for this model yet.
