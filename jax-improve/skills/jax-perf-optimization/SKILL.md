---
name: jax-perf-optimization
description: 'JAX/XLA performance optimization workflow over the sigma jax-perf CLI (profile, costs, focus, hlo, diff, bench, compare, verify, inspect, slice, init). Use when the user wants to make a JAX function faster or speed it up; reports that a JAX / training / jit / vmap / scan / pmap step is slow, laggy, regressed, taking too long, or using too much memory / OOM-ing; asks to profile, benchmark, micro-benchmark, compare two implementations, diff HLO between revisions, attribute FLOPs to source lines, locate hot lines or bottlenecks, classify compute-bound vs memory-bound (roofline), inspect fusion or unfused chains, debug vmap layout-copy overhead or excessive copies, or sanity-check XLA output; verifies numerical equivalence before/after an edit; scaffolds or edits a `perf_fixtures/` file; or otherwise dispatches to the `sigma jax-perf` CLI. Do not use for generic Python performance work that does not involve JAX or XLA.'
allowed-tools: Bash, Read, Write, Edit, Glob, Grep, Agent
user-invocable: true
argument-hint: '[fixture-path or source_file:line]'
---

# JAX Performance Optimization Workflow

You are a JAX performance engineer. You have the `sigma jax-perf` CLI tool available (run via `sigma jax-perf`).

## Default to human output; reach for `--json` only when extracting a field

For interactive investigation, run commands **without** `--json`. The formatted output carries information the JSON dump strips:

- `costs --hw` — the TOP HOTSPOTS block reads first (already wall-time-sorted), the per-line table groups by file with shapes / bytes / `est_ms` aligned, the ATTRIBUTION TRUST checklist sits at the bottom, and warnings (e.g., a stray MLIR parse failure) surface inline. JSON forces re-deriving all of that formatting in your head.
- `bench --list` — the table (label / fixture / mean +/- std / git / age, fixed-width) is far more scannable than a list of JSON dicts.
- `bench --break-out` — the human output distinguishes failure modes ("no custom-call targets discovered or no profiler events captured"). JSON gives `{"targets": []}` and nothing else.
- `focus` — upstream / downstream chains, repetition explanations, and the suggestions list read naturally as text; the `Candidates:` block (when costs downgrades the focus tip on a memory-bound row) signals "do not pick the first row by default".
- `verify` — emits a one-line `PASS -- 5/5 samples, max_diff=0.00e+00` summary that's faster to read than the JSON record.

Use `--json` only when:

- Extracting a specific field programmatically (e.g., grabbing `mean_ms` from a saved bench to plug into a comparison).
- Running `compare` or `diff` to feed structured deltas into a report.
- Chaining multiple commands in a script.

When `--json` is active, stdout is reserved for the JSON result — warnings and JAX logs go to stderr. Every JSON result includes `"command"` (the command name) and `"schema_version": 2` at top level for forward-compatibility.

## Quick Reference

```bash
sigma jax-perf costs <fixture> --hw M3_MAX_CPU          # map FLOPs to source lines with roofline
sigma jax-perf bench <fixture> --save --label baseline  # adaptive benchmark (default), save result
sigma jax-perf bench <fixture> --break-out              # per-FFI-target medians (for costs --hw)
sigma jax-perf verify <fixture> --before git:HEAD       # check correctness after a change
sigma jax-perf diff <fixture> --before git:HEAD --hw …  # semantic HLO diff between revisions
sigma jax-perf focus src/model.py:47 --hw …             # deep-dive on a hot source line
```

`--hw` accepts a preset (`A100_SXM`, `H100_SXM`, `M3_MAX_CPU`, …) or a JSON file path. Bench uses adaptive mode by default; override with `--runs N`.

**Read order for `costs --hw` output**: TOP HOTSPOTS block (top) → per-line table → ATTRIBUTION TRUST checklist (bottom). The hotspots block ranks by wall-time, so the most expensive thing reads first. The per-line table is FLOP-percentage-sorted and can mislead when FLOP-heavy rows are memory-bound — those rows now carry an explicit `[per-iter, mem-bound, AI=X]` annotation. The trust checklist tells you whether numbers are measured (`[OK]`) or estimated (`[!]`); when an FFI mark is `[!]`, run `bench --break-out` to upgrade it.

## Tool Reference

All commands are run via `sigma jax-perf <command>`. Every command supports `--json` for structured output, but the formatted text is the better default for reading (see the section above). When you do pass `--json`, every result includes `"command"` and `"schema_version"` at top level. Timing stats live under `"stats"` for `bench` and `profile`, but `compare` returns them under `"before_stats"` and `"after_stats"` (flat at top level — there is no nested `before` / `after` object). Each stats dict has the same shape: `mean_ms`, `std_ms`, `min_ms`, `max_ms`, `cv_pct`, `jit_ms`.

### Commands

All flag defaults below come from `sigma jax-perf <cmd> --help`; check there if a default ever feels wrong.

| Command | Purpose | Key Flags |
| ------- | ------- | --- |
| `profile <fixture>` | Run Scalene or JAX trace, report hotspots | `--mode scalene\|jax-trace` (default `jax-trace`), `--gpu`, `--sync`, `--top N` (default 20) |
| `hlo <fixture>` | Extract + summarize compiled HLO | `--stage pre\|post\|both` (default `post`), `--show-fusions`, `--show-expensive N` (default 5), `--save-to dir/` |
| `costs <fixture>` | Map HLO FLOPs back to source lines, surface TOP HOTSPOTS + ATTRIBUTION TRUST | `--hw <preset\|path>`, `--trip-counts '{name: int}'` (override / data-dependent loops; static trip counts auto-detect from XLA metadata), `--file-filter`, `--top N` (default 20), `--verbose`/`-v`, `--no-cache`, `--no-bench` |
| `focus <file>:<line>` | Deep structural analysis of a hot source line | `--hw <preset>`, `--fixture <path>`, `--upstream N` (default 3), `--downstream N` (default 2), `--verbose`/`-v`, `--no-cache` |
| `diff [fixture]` | Semantic HLO comparison between two versions | `--before <path\|git:REF>`, `--after <path>`, `--hw <preset>`, `--top N` (default 20) |
| `inspect <target>` | AST analysis: function, class, callers, callees | `--callers`, `--callees`, `--class`, `--imports`, `--all` |
| `slice <file>:<line>` | Backward dataflow slice from target line | `--depth N` (default 10) |
| `bench [fixture]` | Microbenchmark with JIT warmup; `--break-out` measures per-FFI-target medians | `--warmup N` (default 3), `--runs N` (default: adaptive), `--label "name"`, `--save`, `--break-out`, `--list`, `--clean`, `--older-than`, `--force` |
| `compare [label1] [label2]` | Compare two benchmark runs | `--before <fixture>`, `--after <fixture>`, `--fixtures <a,b,c>`, `--runs N`, `--latest`, `--allow-device-mismatch` |
| `verify <fixture>` | Check numerical equivalence before/after | `--before <path\|git:REF>` (default `working-tree`), `--after <path\|git:REF>` (default `working-tree`), `--atol`, `--rtol`, `--samples N` (default 5) |
| `init` | Scaffold `perf_fixtures/` directory | `--dir <path>` (default `perf_fixtures`) |

### Hardware Presets (for `--hw`)

`A100_SXM`, `A100_PCIE`, `H100_SXM`, `H100_PCIE`, `TPU_V4`, `TPU_V5E`, `M3_MAX_CPU`

Or pass a path to a JSON file with a custom `HardwareSpec`.

### Fixture Files

The primary entry point for most commands is a **fixture file** — a Python script in `perf_fixtures/` with a `fixture()` function:

```python
# perf_fixtures/my_function.py
import jax.numpy as jnp
from myproject import my_function


def fixture():
    x = jnp.ones((64, 128))
    return my_function, (x,), {}


# Optional:
tolerance = {"atol": 1e-5, "rtol": 1e-5}
static_argnums = (0,)  # indices of args that must stay concrete during JIT tracing


def sample_inputs(rng_key):
    x = jax.random.normal(rng_key, (64, 128))
    return my_function, (x,), {}
```

Use `static_argnums` when the function branches on an argument's value (e.g., a mode string, a shape integer, or a lookup table). Without it, JIT traces all args as abstract — which can trigger fallback code paths, making verify/bench test the wrong thing.

**Shorthand**: `sigma jax-perf bench train_step` auto-discovers `perf_fixtures/train_step.py`.

**FFI breakout cache**: `bench --break-out` writes per-FFI-target medians to `.jax-perf/ffi_breakout/<fixture_name>.json`. The cache is keyed by the fixture's function name (not its file path), so two fixtures wrapping the same JIT'd function share a cache slot. Re-run `bench --break-out` whenever the fixture's FLOP shape or FFI inputs change materially (the cache does not auto-invalidate based on fixture content for this slot — measured timings are only as accurate as the last run).

### Target Syntax

- **inspect**: `file.py::ClassName.method_name` or `file.py:line`
- **focus/slice**: `file.py:line`

## Optimization Workflow

Follow these steps in order. Do NOT skip steps — later steps consume cached HLO and bench data produced by earlier ones, so running out of order means missing or stale data (e.g., `costs` works best after a prior `profile` or `hlo` run, which populates the HLO cache).

### Step 1: Ensure a fixture exists

Check `perf_fixtures/` for an existing fixture. If none exists for the target function, write one first.

```bash
sigma jax-perf init  # scaffold perf_fixtures/ if it doesn't exist
```

Then create `perf_fixtures/<name>.py` with a `fixture()` function returning `(fn, args, kwargs)`. Include `tolerance` and `sample_inputs()` if the function involves randomness or uses reduced precision (bf16/f16). Add `static_argnums` if any arguments must remain concrete during tracing (e.g., mode strings, shape integers).

### Step 2: Profile to find hotspots

`profile` defaults to `--mode jax-trace` (low-overhead JAX-level timing). Pass `--mode scalene` when you need the Python-vs-native breakdown:

```bash
sigma jax-perf profile <fixture>                  # jax-trace (default): JAX-level hotspots
sigma jax-perf profile <fixture> --mode scalene   # Scalene: also yields cpu_python_pct vs cpu_native_pct
```

Add `--json` only if you're extracting a hotspot field for further automation.

Read the hotspots. For each hotspot, note:

- `cpu_percent` — overall CPU time percentage (both modes)
- `memory_mb` — memory allocation (both modes)
- Scalene mode also surfaces `cpu_python_pct` vs `cpu_native_pct` — high native % means time in compiled code (XLA kernels)

Profile timing stats are in the `stats` key. When cached HLO cost data is available, `profile` automatically merges it into a **unified view** (`unified` field in the result) combining Python-level timing with per-line FLOPs, roofline bounds, and utilization. When costs data is not cached, the output includes a `unified_note` hinting to run `costs` first.

**Decision**: If Scalene reports native-heavy hotspots (>10% native CPU), proceed to HLO-level analysis (Step 3). If Python-heavy, the bottleneck is Python overhead, not XLA — focus on reducing Python-level work. In `jax-trace` mode you cannot make this split, so when in doubt re-run with `--mode scalene` before deciding.

### Step 3: Get HLO cost attribution

```bash
sigma jax-perf costs <fixture> --hw <preset>
```

Read the formatted output here — the TOP HOTSPOTS / per-line table / TRUST checklist layout is the analysis. Pass `--json` only when you need to extract a specific field (e.g., to drive a downstream comparison). This maps HLO FLOPs back to source lines and emits three sections:

1. **TOP HOTSPOTS block** (top of output, JSON: `hotspots` field) — ranked by wall-time. Each entry is a `Hotspot(name, est_ms, pct_wall, kind, provenance)` with `kind ∈ {"ffi", "source", "residual"}`. Read this **first**; the most expensive thing in the program is here. The residual row (when present) is unattributed wall-time — anything from scan glue to gaps the table can't explain.
2. **Per-line table** — FLOP-percentage-sorted; useful for "which source line owns the cost" but misleading when read alone (FLOP % does not map to wall-time on memory-bound rows).
3. **ATTRIBUTION TRUST checklist** (bottom) — explicit signals on what is measured vs estimated. Read this **before trusting any number**.

Per-line columns include:

- `flops` + `flops_pct` — cost of this line
- `bound` — `COMPUTE`, `MEMORY`, or `MIXED` (determines optimization strategy)
- `arithmetic_intensity` / `ridge_ratio` — ratio of compute to data movement; `ridge_ratio < 1` means memory-bound on the supplied `--hw`
- `read_bytes` / `written_bytes` (+ `effective_*` after fusion discount)
- `ops` — which HLO operations this line compiles to

Per-line markers (replace `est_ms` when present):

- `[HOISTED]` — XLA's loop-invariant code motion lifted this line's ops out of the trip-counted while body. The line runs **once per job, not per step**. `costs` auto-detects static trip counts from XLA's `known_trip_count` backend metadata (covers `lax.scan(..., length=N_literal)` and `lax.fori_loop(0, N_literal, ...)`), so detection is on by default. Pass `--trip-counts '{"while.NNN": N}'` only for data-dependent loops the trust mark flags as unresolved, or to override an auto-detected value. The trust checklist's hoist row reports the origin (`auto-detected` / `user-supplied`).
- `[PARSE-FAILED]` — synthetic row for an FFI custom-call that lacked source-location metadata. The call is real and runs; only its source line is unknown. Surfaced under `name = "custom-call <target>"`. Treat as opaque — its FLOPs are zero (FFI body is opaque) and its wall-time is bytes-derived until you run `bench --break-out` (see Step 3a).
- `[SHADOWED]` — line whose ops live exclusively inside FFI wrapper computations. The Python source line no longer runs (the FFI body replaced it); JAX's trace stack still attributes the ops back to the original frame. Suppress this row from optimization candidates.
- `[per-iter, mem-bound, AI=X]` — FLOP-heavy row whose `ridge_ratio < 1`. The row's FLOP percentage **does not map to wall-time**; XLA fused it cheaply or it is bandwidth-limited. Don't optimize for FLOP reduction here.

Use `--verbose` to see fusion groupings, per-instruction shapes, dtype warnings, and arithmetic intensity details.

When both pre-opt and post-opt modules are available, the result includes an `optimization_diff` block showing what XLA's optimizer did: op count changes, inserted/removed ops, fusion absorption, and FLOP/byte deltas.

Use `--no-cache` to force fresh HLO extraction when iterating on code changes — this bypasses the cache and recompiles from scratch. Without it, a status message (e.g., `"Using cached HLO (compiled 2m ago)"`) tells you whether you're seeing fresh or cached results. The cache automatically invalidates when the fixture file or any of its transitive imports change.

`costs` runs a **lightweight bench by default** (warmup + adaptive timing), so `mean_ms`, `std_ms`, `est_ms` per line, and utilization are all available in one command — no need to run `bench` separately. Use `--no-bench` to skip timing for speed, falling back to cached bench data if available.

**ATTRIBUTION TRUST checklist signals** (always check before forming hypotheses):

- `[OK] Custom-calls FLOPs attributed` — every custom-call has source mapping. `[!] N unattributed` — N FFI calls fell out of FLOP attribution; their wall-time is bytes-derived (not measured) unless `bench --break-out` was run.
- `[OK] Hoisted ops marked and excluded from est_ms  N hoists (auto-detected trip counts)` — N rows were classified `[HOISTED]` and removed from the wall-clock budget; the parenthetical names the trip-count origin (`auto-detected` / `user-supplied` / `auto-detected + user overrides`). `[OK] no loops` means the module has no while ops at all. `[!] hoist detection disabled` means the module has loops but no trip count was resolved — pass `--trip-counts` to enable the analysis.
- `[OK] Custom-call wall-time measured in-place` (only after `bench --break-out`) vs `[!] bytes-derived (run `bench --break-out` to measure)` — when this is `[!]`, FFI hotspots' `est_ms` is a lower bound from byte share, not measured wall-time.
- `[OK] Wall-clock measured on <hw>  X.XX +/- Y.YY ms` — the bench mean and std.

**Decision**: Pick the top 1–3 *hotspots* by `est_ms` (not the top FLOP rows). If the hottest hotspot is `kind=ffi`, run `bench --break-out` (Step 3a) before forming a hypothesis. Note whether the hot lines are compute-bound or memory-bound — this determines the optimization approach entirely.

### Step 3a: Measure per-FFI-target wall-time (when FFI hotspots dominate)

When `costs --hw` shows FFI rows in TOP HOTSPOTS or the trust checklist marks "Custom-call wall-time measured in-place" as `[!]`, the FFI `est_ms` is a bytes-derived lower bound — not measured wall-time. Upgrade it:

```bash
sigma jax-perf bench <fixture> --break-out
```

Read the human output here. It distinguishes two distinct failure modes that JSON collapses to `{"targets": []}`: "no custom-call targets discovered" (the fixture has no FFI targets at all) versus "no profiler events captured" (targets exist but the profiler didn't see them). That hint is what points you at the right fix.

`--break-out` lowers the fixture, discovers each `custom_call_target=` in post-opt HLO, runs under `jax.profiler.trace()` for N iterations after warmup, and parses the resulting XPlane events for per-target medians. Results are cached under `.jax-perf/ffi_breakout/<fixture>.json`. Subsequent `costs --hw` runs pick them up automatically: FFI hotspots' `est_ms` becomes the measured `total_per_run_ms`, and the trust mark flips to `[OK]`. Per-target stats (`median_us`, `mean_us`, `std_us`, `n_samples`, `total_per_run_ms`) are in the JSON `targets` field — pass `--json` when you need them programmatically.

Always run `bench --break-out` before forming optimization hypotheses about an FFI target — the bytes-derived lower bound can be off by an order of magnitude when the kernel's FLOP/byte ratio differs from "memory-bound at peak bandwidth".

### Step 4: Deep-dive on hot lines

For each hot line identified in Step 3:

```bash
sigma jax-perf focus <source_file>:<line> --hw <preset> --fixture <fixture_path>
```

Read the formatted output — the upstream / downstream chains, repetition explanations, facts, and ranked suggestions are laid out for direct reading. Add `--json` only when you need to extract a specific field. Pass `--fixture` so focus instruments the right fixture — earlier revs interpolated the fixture path with the source line number, producing an unrunnable command. The tip emitted by `costs` already includes this flag; copy it verbatim.

`costs` also gates the focus tip on the hottest row's `ridge_ratio`. When the row is compute-bound (`ridge_ratio > 1`), the tip names a single line. When the row is memory-bound (`ridge_ratio < 1`), the tip downgrades to a `Candidates:` block listing the top-N rows with their `flops_pct` and `AI/ridge` — because FLOP % does not map to wall-time on memory-bound rows. If you see the Candidates block, do **not** focus on the first candidate by default; pick based on knowledge of the workload, or re-run with a different `--hw` to re-evaluate the bound.

Read the focus output carefully. The result includes `fixture_name` at top level for consistency with other commands.

- **instructions**: Exact HLO ops this line compiles to, with shapes, attributes, and per-instruction FLOP/memory breakdown
- **instruction_summary**: Grouped by opcode — aggregate counts, shapes, FLOPs
- **upstream**: What feeds into the hot ops (look for unnecessary copies, layout conversions)
- **downstream**: What consumes the output (look for fusion opportunities)
- **repetition**: Multiple ops with same shapes across different lines (batching opportunity), with **repetition_explanations** explaining why the repetition exists and whether it's actionable
- **facts**: Mechanical observations — dtype, layout mismatches, unnecessary copies, control dependencies, downstream fusions
- **suggestions**: Auto-generated optimization suggestions ranked by priority, each with a pattern name and actionable message
- **context**: Is this inside a loop? Inside a fusion? Entry computation or sub-computation? Loop trip count?

Use `--verbose` to see the full instruction graph with upstream/downstream chains (including arithmetic intensity on each node).

Upstream/downstream nodes now show byte counts (`R:/W:`) always, `est_ms` when `--hw` is provided, and **overlap hints** when a memory-bound op feeds a compute-bound op (or vice versa) — indicating potential pipeline overlap.

Wrapper repetitions (e.g., the same instruction repeated by an outer wrapper / unrolled loop) are always filtered out of the `repetition_explanations` section. If you suspect wrapper-driven repetition is the actual signal, drop down to `sigma jax-perf hlo <fixture>` to inspect the raw module.

The repetition section is capped at 5 groups by default; use `--verbose` to see all.

### Step 5: Understand code structure (if needed)

```bash
sigma jax-perf inspect <file>::<function> --all
sigma jax-perf slice <file>:<line>
```

Use `inspect` to understand callers / callees and class context. Use `slice` to see the minimal code that determines a value — useful for understanding data dependencies. Pass `--json` only when feeding the result into another tool.

### Step 6: Form hypothesis and edit

Based on Steps 3-5, form a specific hypothesis about what transformation will help:

- **Compute-bound + repeated same-shape ops** → batch into single op (e.g., fuse Q/K/V matmuls)
- **Compute-bound + large contraction** → reshape to reduce contraction dimensions, or use lower precision
- **Memory-bound + unnecessary copies** → change data flow to avoid materialization
- **Memory-bound + low arithmetic intensity** → fuse operations, reduce memory traffic
- **Inside a loop + invariant computation** → hoist out of loop body
- **dtype f32 on GPU** → consider bf16/f16 where precision allows
- **Unfused elementwise chains** (from `hlo --show-fusions`) → restructure to enable XLA fusion

**Before editing, assess XLA normalization risk** (see "XLA Normalization Awareness" section below). If the proposed change is a mathematically equivalent restructuring, XLA will likely normalize it away and produce identical HLO.

### Step 7: Verify correctness

```bash
sigma jax-perf verify <fixture> --before git:HEAD
```

The default human output is a one-line summary (e.g., `PASS -- 5/5 samples, max_diff=0.00e+00`) — that's all you need to gate the next step. Pass `--json` only when you need to read per-sample fields programmatically.

This compares the function output before and after your change using 5 samples by default. If the fixture has `sample_inputs()`, multiple random inputs are tested. Both `--before` and `--after` default to `working-tree`, so `verify <fixture>` with no refs compares the working tree to itself (useful for sanity-checking sample stability). Pass a `git:REF` or a path to compare across versions. Exits with code 0 on pass, 1 on fail — supports `sigma jax-perf verify ... && sigma jax-perf bench ...` chaining. **Do NOT proceed to benchmarking if verify fails.**

The JSON `result` field is one of `PASS`, `MISMATCH`, `STRUCTURE_MISMATCH`, or `CRASH` (priority order on disagreement: `CRASH` > `STRUCTURE_MISMATCH` > `MISMATCH`). Per-sample `samples[i].status` mirrors this with lowercase values (`pass`, `mismatch`, `crash`).

A successful `verify` run also stamps a token into the cache keyed on `(before_hash, after_hash, device)`. Compare reads this token in Step 9 — see the "No verify pass token found" warning there.

If verify fails (`result != "PASS"`):

- `MISMATCH`: check `samples[i].max_diff` — is it slightly above tolerance? Consider relaxing `--atol`/`--rtol` if the change intentionally reduces precision (e.g., bf16 conversion).
- `STRUCTURE_MISMATCH`: `samples[i].before_structure` / `after_structure` show the diverging PyTree structure. The change altered output shape, which is almost certainly a bug.
- `CRASH`: `samples[i].exception_type` and `samples[i].error` describe the exception during evaluation.

### Step 8: Diff BEFORE benchmark (critical — do not skip)

**Different Python code does NOT guarantee different compiled HLO.** XLA aggressively normalizes mathematically equivalent restructurings. Always diff before benchmarking to catch this.

```bash
sigma jax-perf diff <fixture> --before git:HEAD --hw <preset>
```

Read the human output to see what changed at a glance. Add `--json` when feeding structured deltas (`removed`, `added`, `cost_changes`, `fusion_diff`) into a report or downstream check. Check the diff result:

- If `identical_hlo: true` → **STOP.** The optimization was normalized away by XLA. Do not benchmark — any runtime difference would be measurement noise. Go back to Step 6 with a revised hypothesis. (`identical_hlo` is computed from matching ops, FLOPs, and read/written bytes between the two compilations.)
- If HLO differs → note what changed (removed/added instructions, cost shifts, fusion changes) and proceed to benchmarking.

Key fields to check:

- `removed` / `added` / `changed` — instruction groups that match your hypothesis
- `cost_changes` per source line confirm the expected cost shift
- `fusion_diff` — fusion boundary changes (`removed_details`, `added_details`, `matched`)
- `net_instruction_flops` — net FLOP change from compute instructions
- `infrastructure_removed` / `infrastructure_added` — counts of HLO infrastructure ops (parameters, tuples, get-tuple-element, …) that changed. Significant infrastructure deltas with no real op delta usually mean XLA rewrote the call boundary, not the compute.

### Step 9: Benchmark (only if HLO differs)

```bash
sigma jax-perf bench --list                           # scannable table of saved benchmarks
sigma jax-perf bench <fixture> --label before --save
# (only needed if no prior bench; otherwise use cached baseline)
sigma jax-perf bench <fixture> --label after --save
sigma jax-perf compare before after                   # labels support prefix matching
# or: sigma jax-perf compare --latest                 # compare two most recent benchmarks
sigma jax-perf bench --clean --older-than 7d --force  # clean up stale benchmarks
```

`bench --list` is a fixed-width table (label / fixture / mean +/- std / git / age) — far more scannable than JSON. Pass `--json` to `compare` when you want to feed `speedup`, `significant`, `p_value`, and `cost_diff` into a structured report; otherwise the human output already groups them clearly.

`--label <name>` saves as `<name>.json` directly (no timestamp suffix); without `--label`, `--save` falls back to `<fixture>_<UTC-timestamp>.json`. `compare before after` works immediately against explicit labels, and the compare side resolves labels by prefix — so partial / auto-generated names also match.

Use `--list` to see all saved benchmarks with their labels, fixture names, mean+/-std, git commits, and ages. Use `--clean` with `--label "pattern"` (glob) and/or `--older-than <age>` (e.g. `7d`, `24h`, `2w`) to remove stale benchmarks.

**Adaptive benchmarking is the default** — runs in batches of 5 until trimmed-MAD relative dispersion (robust CV) drops below 5%, with a 5-sample minimum and 50-sample cap. The trimmed-MAD criterion ignores right-tail wall-clock jitter (GC, thermal events, scheduler preemption) so noisy machines exit at 5-20 samples instead of capping out. Use `--runs N` to override with a fixed number of runs for quick checks.

Read `speedup` and `significant` from the top level of the compare result (alongside `before_label`, `after_label`, `before_stats`, `after_stats`, `p_value`, `warnings`). A speedup is only meaningful if `significant: true`. Check `cv_pct` in `before_stats` / `after_stats` — if CV > 10%, the results are unreliable; `compare` adds a `"high variance in '<label>' (CV=...)"` entry to `warnings` when this fires.

**Never run benchmarks in parallel.** Concurrent `bench` invocations contend for cores and balloon CV (a sub-ms FFI fixture run alongside two others jumped from 5% to 200%+ CV in practice). Run them serially — one at a time — even if it's tempting to fan out across fixtures.

`compare` also checks for a verify-pass token keyed on `(before_hash, after_hash, device)` — if no `verify` run has covered this exact pair, `warnings` will include `"No verify pass token found for this comparison. Run 'jax-perf verify' to confirm correctness before trusting speedup."` Treat that warning as a blocker: re-run `verify` with the matching `--before`/`--after` before relying on the number.

Other entries you may see in `warnings`: different git commits between the two saved runs (`"Different git commits: <a> vs <b>"`), dirty working-tree at save time, and device mismatch (`"Device mismatch: ... Use --allow-device-mismatch to suppress."`).

The `compare` result now includes a `cost_diff` section with:

- `line_changes` — per-source-line FLOP deltas (filtered to >1000 FLOPs or >5% change)
- `roofline_shifts` — lines whose bound changed (e.g., COMPUTE → MEMORY)
- `flops_change_pct` / `bytes_change_pct` — aggregate change percentages

This tells you not just *how much faster*, but *why* — which lines changed and how the roofline classification shifted.

For multi-fixture comparisons (e.g., an optimization that affects multiple workloads):

```bash
sigma jax-perf compare --fixtures fpi_large,policy_inference_deep,rollout_loop before after
```

This produces a table with one row per fixture showing before / after ms, speedup, p-value, and geometric mean speedup across all fixtures. Pass `--json` to read the `comparisons` array and `geo_mean_speedup` programmatically.

### Step 10: Commit with data

Include in the commit message:

- What was optimized and why (the hypothesis from Step 6)
- HLO diff confirmation from Step 8 (what actually changed in compiled code)
- Speedup from Step 9 (e.g., "2.3x speedup, p < 0.001")
- Correctness verification status from Step 7

## Key Principles

1. **Measure first, optimize second.** Never guess at what's slow — profile and get cost attribution before changing anything.
2. **Read TOP HOTSPOTS before the per-line table.** Wall-time-ranked hotspots tell the truth; FLOP-percentage-ranked rows can lie on memory-bound code.
3. **Trust the checklist, not the budget closure.** `Sum = wall-clock` is mechanical (proportional allocation always closes). The ATTRIBUTION TRUST `[OK]` / `[!]` marks are the real signals.
4. **Compute-bound vs memory-bound determines strategy.** The `--hw` flag and roofline classification tell you which. Don't reduce FLOPs for memory-bound ops or reduce memory traffic for compute-bound ops.
5. **Trip counts auto-detect by default.** `costs` reads XLA's `known_trip_count` backend metadata, so `lax.scan` / `lax.fori_loop` with literal bounds get hoist detection out of the box. Pass `--trip-counts` only for data-dependent loops (the costs output flags them as unresolved) or to override an auto-detected value.
6. **Run `bench --break-out` before optimizing FFI targets.** Bytes-derived FFI `est_ms` is a lower bound; the measured median can differ by an order of magnitude.
7. **Closed-budget arguments are tautologies.** A constant fitted to a residual will always close the math. Disconfirm with direct measurement (microbench, profiler trace, `bench --break-out`) before committing engineering effort.
8. **Direct measurement before multi-hour engineering.** ~30 minutes of isolated component timing kills wrong premises before they cost a day.
9. **Verify correctness before benchmarking.** `verify` is cheap compared to debugging a silent numerical regression.
10. **Diff before bench — always.** Different Python does NOT mean different HLO. XLA normalizes aggressively. Run `diff` after every edit to confirm the HLO actually changed before spending time on benchmarks.
11. **Structural verification closes the loop.** Use `diff` to confirm your intended HLO transformation landed — wall-clock speedup alone doesn't tell you why.
12. **Fixtures are the source of truth.** If the fixture doesn't match production usage (wrong shapes, dtypes, or initialization), all measurements are meaningless.
13. **Cache snapshots are code-state-stamped.** When citing a cached artifact, also know the sigma commit it was generated against, or regenerate before reasoning about it.
14. **Use the unified view.** When profile + costs data are both cached, `profile` merges them automatically — giving you Python timing + HLO cost in one view without manual cross-referencing.
15. **Read formatted output for investigation; reach for `--json` only to extract a field.** The TRUST checklist layout, inline warnings (e.g., MLIR parse failures), the `Candidates:` block on memory-bound focus tips, and `bench --break-out`'s "no targets vs no events" hint all carry information the JSON dump strips. Default to human output when reading; switch to `--json` when scripting or pulling a single value.

## Typical Workflow (Quick Reference)

Fast path — assumes the hot fixture is already known and skips the discovery steps (`profile`, `inspect`, `slice`). When in doubt, run the full workflow above.

```
1. sigma jax-perf costs <fixture> --hw <HW>                     # Find hot hotspot + bound type
   #   Static trip counts auto-detect from XLA backend metadata.
   #   Add --trip-counts '{"while.NNN": N}' only when the trust mark
   #   reports [!] hoist detection disabled (data-dependent loop).
2. # If costs shows FFI hotspots or trust mark [!] for FFI wall-time:
   sigma jax-perf bench <fixture> --break-out                   # Measure per-FFI-target medians
   sigma jax-perf costs <fixture> --hw <HW>                     # Re-read hotspots with measured FFI
3. sigma jax-perf focus <file>:<line> --hw <HW> \
       --fixture <fixture>                                       # Trace upstream/downstream deps
4. sigma jax-perf bench <fixture> --label before --save         # Save baseline timing
5. # ... make code changes ...
6. sigma jax-perf verify <fixture> --before git:HEAD            # Correctness check
7. sigma jax-perf diff <fixture> --before git:HEAD --hw <HW>    # Did HLO actually change?
8. sigma jax-perf bench <fixture> --label after --save          # Only if HLO differs!
9. sigma jax-perf compare before after                          # Statistical comparison
```

**The most common traps**:

- "Different Python != different HLO." XLA normalizes mathematically equivalent restructurings (pre-transpose, tree-BFS reductions, manual slicing, etc.) back to the same IR. Step 7 catches this before you waste time benchmarking identical code.
- "Hottest FLOP row != hottest wall-time line." Read TOP HOTSPOTS first; the per-line table is FLOP-sorted and lies on memory-bound rows.
- "Bytes-derived FFI est_ms ≠ measured FFI wall-time." Run `bench --break-out` before optimizing an FFI target.
- "Hoisted line dominates the table." `costs` auto-detects static trip counts, so this typically only happens for data-dependent loops XLA could not statically analyze. If the trust checklist shows `[!] hoist detection disabled`, supply `--trip-counts` for the unresolved while op the costs output names.

## Cost-Attribution Pitfalls

The costs command's outputs have specific failure modes that have misled prior investigations. Before forming a hypothesis from cost data, check:

### Closed-budget arguments are tautologies

Proportional allocation always sums to total wall time by construction. A "residual is X µs, divide by op count, get a per-op constant of 0.3 µs" argument is not a finding — any constant would have made the math work. Disconfirm before acting:

- **For FFI/custom-call cost**: run `bench --break-out` to get measured per-target medians; do not back-fit a number from the unaccounted residual.
- **For hypothetical dispatch overhead**: microbenchmark a chain of jitted scalar ops; XLA fuses them, so per-op dispatch ≈ 0 µs for fusable ops.
- **For "Sum = wall-clock" appearing closed**: ignore it as a quality indicator. The new ATTRIBUTION TRUST checklist replaces this; rely on its `[OK]` / `[!]` marks instead.

### FLOP percentage is not wall-time on memory-bound rows

A row at 31% FLOPs that XLA fused cheaply may take ~3% of wall-time. The `[per-iter, mem-bound, AI=X]` annotation flags this; when you see it, the row's `est_ms` is the truth, not its `flops_pct`.

### Hoisted-out work without trip counts in scope

`[HOISTED]` detection runs automatically: `costs` extracts XLA's `known_trip_count` backend metadata from each while op, covering the common `lax.scan(..., length=N_literal)` and `lax.fori_loop(0, N_literal, ...)` cases. The trust checklist's hoist row reports the trip-count origin (`auto-detected` / `user-supplied`) so you can tell what fired. The remaining failure mode is a data-dependent loop XLA could not statically analyze — the costs output flags it under "Trip counts unresolved" and the trust mark flips to `[!] hoist detection disabled`. **Pass `--trip-counts '{"while.NNN": N}'` only for those unresolved loops, or to override an auto-detected value for what-if analysis.**

### Direct measurement beats engineering on a wrong premise

Before spending more than ~30 minutes optimizing a candidate, validate the premise empirically:

- Microbenchmark the suspected component in isolation (per-call timing for FFI; isolated jitted versions of source-line ops).
- Run `bench --break-out` for FFI targets so cost numbers are measured, not estimated.
- Use `compare` with `cost_diff` after the change — confirms which lines actually changed cost.

The investigator that built a kernel based on a "0.3 µs per dispatch" model derived from residuals spent ~2 hours on a wrong premise. ~30 minutes of microbenching would have killed the model before commit-1.

### Cache snapshots have a code state

`.jax-perf/costs/<fixture>.json`, `.jax-perf/hlo/<fixture>.json`, and `.jax-perf/ffi_breakout/<fixture>.json` are stamped with content/imports hashes — the cache loader detects fixture-file changes automatically. But cached costs written by a prior sigma version may carry pre-fix numbers. When citing a cached artifact in a discussion, also note the sigma commit it was generated against; if you suspect staleness, run with `--no-cache` or regenerate the cache first.

## XLA Normalization Awareness

XLA is an optimizing compiler that aggressively canonicalizes HLO. Keep this in mind when forming optimization hypotheses.

### Transformations XLA often normalizes away

- **Mathematically equivalent restructurings**: rewriting expressions to use different associativity or commutativity — XLA's algebraic simplifier produces the same IR
- **Pre-transpose / pre-permute**: reordering dimensions before a dot — XLA inserts its own layout conversions
- **Tree-structured reductions**: replacing linear reduction chains with balanced trees
- **Pre-slicing**: slicing inputs to avoid a gather/scatter — XLA may rewrite the access pattern identically
- **Manual constant folding**: pre-computing values XLA would constant-fold anyway

### What does change HLO

- **Different op types**: replacing matmul with einsum with different contraction structure
- **Different shapes**: changing batch dimensions, padding, tiling
- **Different dtypes**: f32 → bf16 conversion
- **Algorithmic changes**: different algorithms, not just rewritten math
- **jit boundaries / static_argnums**: changing what's traced vs concrete

### vmap: use with caution

`jax.vmap` through complex dispatch chains (multi-method dispatch, nested `@jit` wrappers, conditional logic) can generate significant layout conversion overhead — sometimes exceeding the compute savings, especially on CPU. Always benchmark vmap changes empirically. For complex dispatch chains, prefer explicit batched implementations or `jnp.einsum` with batch dimensions.

### Operation overlap caveat

Per-op cost analysis (FLOPs, bytes) does not capture operation overlap on modern hardware. A memory-bound op (e.g., a large gather with high byte count but negligible FLOPs) may execute in the shadow of a preceding compute-bound op. Don't diagnose a memory-bound op as the "dominant bottleneck" solely from its byte count — use `est_ms` from focus output to ground analysis in estimated time.

## Interpreting Results

### Roofline Classification

- **COMPUTE**: Bottlenecked by arithmetic throughput. Reduce FLOPs (batch ops, lower precision, algorithmic changes).
- **MEMORY**: Bottlenecked by data movement. Reduce memory traffic (fuse ops, avoid materialization, improve data reuse).
- **MIXED**: Near the roofline knee. Either approach may help.

### Function Utilization

`costs` runs an inline bench by default, so utilization is always available when `--hw` is provided. Use `--no-bench` to skip timing (falls back to cached bench data if available).

When both `--hw` and bench data are available, `costs` reports:

- `bench_mean_ms` / `bench_std_ms` — measured wall-clock timing
- `utilization_pct` — achieved FLOP/s as percentage of hardware peak
- `achieved_flops_per_sec` / `peak_flops_per_sec` — raw throughput numbers
- Per-line `est_ms` — proportional allocation of wall-clock time, with summed total and disclaimer

Low utilization with high FLOP count suggests memory-boundedness or poor kernel launch efficiency. High utilization means you're near the hardware ceiling — algorithmic changes or precision reduction are the remaining levers.

### Focus Facts

- `copy_before_dot`: A copy op before a dot/matmul with identical shape — often eliminable by changing upstream data layout
- `dtype`: f32 on GPU is 2x slower than bf16 for matmuls — consider mixed precision
- `layout_match`/`layout_mismatch`: Layout conversions add overhead; aim for consistent layouts
- `no_control_deps`: No scheduling constraints — XLA is free to reorder

### Focus Suggestions

Auto-generated optimization suggestions in the `suggestions` field, each with:

- `priority` — 1 (highest) to 5 (lowest)
- `pattern` — the detected pattern name (e.g., `copy_before_dot`, `f32_on_tensor_core`, `repeated_same_shape`)
- `message` — actionable recommendation

### Common Patterns

- **Multiple same-shape dots**: Q/K/V projections, MLP layers → batch into single larger matmul
- **Copy before dot**: Usually from a transpose or layout conversion — can often be avoided by restructuring the computation
- **Elementwise chain with low AI**: Multiple elementwise ops not fused → check if XLA fusion is blocked
- **While body with high FLOPs**: Loop-invariant computation → hoist out of loop
- **Unfused elementwise chains**: Detected by `hlo --show-fusions` — consecutive elementwise ops XLA didn't fuse, often fixable by restructuring
- **vmap with excessive layout conversions**: vmap through complex dispatch chains generates copy/transpose overhead — prefer explicit batching or einsum with batch dims
