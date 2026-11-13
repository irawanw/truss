# Code rules

The layout is `docs/04-architecture.md` §8. These rules keep it from needing a refactor as models, codecs and GPUs
are added. A change that breaks one of them needs a line in `TRACKER.md` saying why.

## Documentation (every file, kept current)

Every source file has an entry in `docs/reference/` (the page for its directory): what it computes, API with shapes
and units, data layouts, numerics, invariants, the test that proves it, tunables with the TRACKER row behind each
value, and how to extend or replace it. **A change to a file updates its entry in the same commit**; a new file gets
an entry when it is created. The file's own header comment says what it is and why it is shaped that way; the
reference page adds how it fits with the rest.

## Size and ownership (2026-10-14, user: "maintainable, easy port, easy update, no big file")

- **No big files.** A source file stays under 500 lines (kernels with many tile variants: 800); one responsibility per
  file. A file that grows past it is split before the change that grew it is merged.
- **Model code lives only in `src/model/<family>/`** and is composition: which block each layer uses. Engine,
  blocks, runtime, API and server never name a model family (`docs/ENGINE.md`).
- **Adding a model touches no file outside its folder** except one registry line (and a new block for a new layer
  kind). If it must, fix the abstraction first, gated by `tests/golden/run.sh` (outputs of every other model
  identical byte for byte).

## Where things go

| what | where | example |
|---|---|---|
| a trellis codec (tile format + codebook) | `src/kernels/trellis/codec_<name>.cuh` | `codec_mul1.cuh` |
| pack-time encoder (Viterbi) for a codec | `src/encode/<codec>_encode.{h,cu}` | `v2one_encode.cu` |
| shared device helpers | `src/kernels/trellis/` | `mma.cuh`, `hadamard.cuh` |
| one fused op | `src/kernels/<op>/<op>.{cuh,cu}` | `moe/moe_window.cu` |
| model file reader (host C++, zero-copy mmap) | `src/formats/<format>.{h,cc}` | `gguf.h` |
| model family: hyperparameters, weight binding (and later the step) | `src/model/<family>/` | `qwen4exp/weights.cc` |
| correctness test, one binary per op | `tests/unit/<op>_test.cu` | `moe_window_test.cu` |
| model blocks vs llama-paw activations | `tests/layer/<family>_parity.cu` | `qwen4exp_parity.cu` |
| plain fp32 reference ops (the definition fast kernels are tested against) | `src/kernels/reference/` | `ref_linear.cu` |
| device memory for model tensors, scratch, CUDA checks | `src/core/` | `device_tensors.h` |
| check against an independent reader/tool (script) | `tests/unit/<what>_check.py` | `gguf_reader_check.py` |
| microbenchmark or ablation | `tools/tk-bench/<name>.cu` | `ceiling.cu` |
| model file tools (catalog, pack converter) | `tools/tk-pack/<name>.cc` | `inspect.cc` |
| parity: reference activations, model slices | `tools/tk-parity/` | `llama_dump.cpp`, `slice_gguf.py` |
| codec study or prototype codec (not used by `src/`) | `tools/codec-lab/` | `viterbi_mse.cu`, `proto_v2pair.cuh` |
| results, logs, reports | `~/ML_projects/flashnext/<date>_truss_cpN/` (STORAGE.md), never in this repo | |
| engine runtime (residency, scheduling) | `src/runtime/<name>.{h,cu}` | `expert_store.cu` |
| host-side compute (CPU tier; AVX2/FMA/F16C, `truss_cpu` library) | `src/cpu/<name>.{h,cc}` | `expert_q4.cc` |
| public C API / its implementation | `include/truss/truss.h` / `src/api/` | `truss_c.cu` |
| HTTP server | `server/` (Python, binds libtruss.so) | `app.py` |

Build: `cmake -S . -B build -G Ninja && cmake --build build`. A new file is one line in `CMakeLists.txt`.

## Extension points (add, don't edit)

- **Codec.** Every codec header provides `template <int K> struct Codec` with `NAME`, `TILE_WORDS`, `VEC_WORDS`,
  `TILES_PER_VEC`, a per-lane constructor, `loads(lane)` and `tile(w, sub, f0, f1)` (contract in
  `codec_mul1.cuh`). Kernels take the codec as a template parameter and never call codebook functions directly.
  A new codec = a new header + a case in the rate dispatch + a row in `tools/tk-bench/ceiling.cu`.
- **Model shape.** Ops take a shape struct (`moe::FlashNext`). A new model = a new struct, a `Tune<>`
  specialization, and an explicit instantiation at the bottom of the op's `.cu`.
- **Kernel geometry.** Tunables live in one `Tune<Shape>` per op, set from a measured log that is named in a
  comment. No `#define` knobs.

## Kernel code

- No experiment switches (`#if BISECT`, `NO_DECODE`) in `src/`. Ablations are separate kernels in `tools/tk-bench/`.
- `static_assert` every tiling assumption (tracker rule 14).
- Deterministic: fixed reduction order, no float atomics.
- Device-only work on the caller's stream, so every op can be captured in a CUDA graph.
- Host entry points check their limits and fail loudly. They never clamp.
- A comment says why, not what. Each file starts with what it is and why it is shaped that way.

## Bench budget (HARD RULE, user 2026-11-13)

The old way was the "tk-bench window": golden 7/7, then every arm, a model reload per arm, then the
teacher, solo, solo2 and xslot passes over 512 tokens. That took 30-60 min per round. Later projects copied
it from these docs and spent 30-60 min every round again. It is retired. Older plans and handovers that
describe it are superseded by this section.

- **One window answers one question.** Run only the 1-3 arms that answer it. Do not add arms "while we're at it".
- **One model load per window.** Pass every arm in one process (`--arms "a:ENV=..;b:ENV=.."`). Never reload per arm.
- **Smallest run that reproduces.** Use the fewest tokens, lanes and passes that still show the effect (for
  example 64 steps, not 512). Run the full teacher/solo/xslot suite only for the one final gate number.
- **Run golden 7/7 only before a commit that touches shared code.** Do not run it at the start of every window.
- **Target 6 min or less. Hard cap 10 min.** Write the expected minutes in the brief before launching. If a test
  needs more than 10 min, ask the user first.
- **Give the measured result in a few lines.** The verdict comes first, then the one number that decides the next step.

## Tests

- Compare against an independent reference (llama-paw ggml ops), same device buffers.
- NaN-fill outputs and workspaces before the call (rule 13).
- Exit code is the verdict; print one line per case with the error and the timing.

## Structure check (enforced, ratcheted; user 2026-11-13)

`python3 -I tools/structure_check.py` checks the measurable rules of this page in ~0.5 s; the git pre-commit hook
runs it, so a commit that adds a violation does not land. `tools/structure_baseline.json` holds what was already
there on 11-13: those counts may only go DOWN. New files must be clean.

| rule | limit | why |
|---|---|---|
| `fileLines` | 500 lines (`src/kernels/` 800) | one responsibility per file |
| `fnLines` | functions <= 120 lines | one named step per function, easy to debug |
| `dupBlocks` | no 6-line block that also appears elsewhere | shared code goes in one function / block / template |
| `envReads` | `getenv` / `os.environ` only in `src/engine/options.cc` (C++) and `server/config.py` (Python) | **one source of truth per knob**: an option is a field of `Options`, read once, passed down; never a second read path |
| `familyNames` | no model-family name in `src/engine,runtime,blocks,api` or `server/` | those layers stay family-agnostic (`docs/ENGINE.md`) |
| `history` | no dates, "planner", step ids (I10b, E7) in comments | history lives in git, TRACKER.md, docs/lanes |
| `naming` | C++ functions `snake_case` | one naming scheme (below) |
| `undocumented` | every `src/` file named on a `docs/reference/*.md` page | docs-first rule |

- `--report` lists every file with its counts and its long functions; use it to pick cleanup work.
- After a cleanup, `--update` lowers the baseline (it never raises a count). `--init` is a one-time bootstrap.
- Touching a grandfathered file: leave it no worse; fix what you touch when it is cheap (move a getenv into
  `Options`, extract the duplicated block).

## Naming

- `namespace truss`, one sub-namespace per op (`truss::moe`). Types `CamelCase`, functions and variables
  `snake_case`, compile-time constants `UPPER_CASE`.
- Files `snake_case`; tool binaries `tk-<tool>-<name>`.
