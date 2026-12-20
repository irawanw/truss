# Serving PAW-90B-X3.2 (NemoChonk Nano 95B-A7B) with TRUSS

One GPU plus system RAM: the hottest experts stay on the card, the rest are copied from RAM when the router picks them.

## What you need

| | |
|---|---|
| GPU | one 24 GB RTX 30-series card (sm_86). Tested on an RTX 3090 |
| VRAM | 22.9 GiB used with MTP and 262,144 tokens of context; the experts take whatever is left, so a smaller `--n-ctx` keeps more of them on the card |
| RAM | about 26 GB free |
| Disk | about 40 GB |
| Software | Linux, CUDA 12 or newer, CMake 3.24+, Python 3.10+ (`fastapi uvicorn anyio numpy transformers torch`) |

Build, download and start: see the model card (README.md on Hugging Face, `docs/hf/PAW-90B-X3.2.md` in the repo).
`chat_template.jinja` must sit next to `tokenizer.json`.

## Settings

| flag or variable | meaning |
|---|---|
| `--expert-usage` | the expert profile. Without it the card holds experts in index order and drafting is slower than plain decoding |
| `--mtp`, `--drafts 3`, `--draft-min-p 0.4` | drafting with the MTP block: pass the model file itself to `--mtp`. A draft below the probability ends the round. Leave all three out for plain decoding |
| `--n-ctx` | context tokens |
| `--chunk 2048` | prompt rows per pass |
| `--no-output-cap` | ignore a request's `max_tokens`, so a long reasoning reply can fill the context |
| `reasoning_effort` (request) | `low`, `high` or `max`; `medium` means `high` and `xhigh` means `max` |
| `CUDA_VISIBLE_DEVICES` | the card to use |

Sampling defaults are Mistral's (`generation_config.json`): temperature 1.0, min p 0.005.

## Reading the log

```
truss serve: prompt 75408 tokens = 0 reused + 75408 read in 47626 ms (1583.3 tok/s), 884 generated in 12509 ms (70.7 tok/s), drafts accepted 592 of 818, ...
```

`read` is the prefill speed of the tokens that were not cached (a few hundred tokens always look slow), `generated` the decode speed,
and `drafts accepted A of D` how many of the drafted tokens were kept.
