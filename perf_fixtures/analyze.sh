#!/usr/bin/env bash
# =============================================================================
# analyze.sh — Full jax-perf analysis of the mini transformer project
#
# Demonstrates all 11 jax-perf commands analyzing a small transformer model
# from multiple angles: HLO structure, cost attribution, benchmarking,
# source analysis, and correctness verification.
#
# Usage:
#   cd /path/to/hlo-grammar
#   bash perf_fixtures/analyze.sh
# =============================================================================

set -euo pipefail

# Suppress noisy XLA/Eigen warnings from JAX CPU backend
export TF_CPP_MIN_LOG_LEVEL=2

FIXTURES="perf_fixtures"
TRANSFORMER="${FIXTURES}/mini_transformer.py"
ATTENTION="${FIXTURES}/attention_kernel.py"

# Colors for section headers
CYAN='\033[0;36m'
YELLOW='\033[0;33m'
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

section() { echo -e "\n${CYAN}=== $1 ===${NC}\n"; }
note() { echo -e "${YELLOW}>>> $1${NC}"; }
ok() { echo -e "${GREEN}  ✓ $1${NC}"; }
warn() { echo -e "${RED}  ⚠ $1${NC}"; }

# =============================================================================
section "1. INITIALIZE perf_fixtures/ (jax-perf init)"
# =============================================================================
note "Scaffolding perf_fixtures/ directory (idempotent)"
uv run sigma jax-perf init --dir "${FIXTURES}"

# =============================================================================
section "2. INSPECT source code structure (jax-perf inspect)"
# =============================================================================
note "Inspecting transformer_forward — callers, callees, class context"
uv run sigma jax-perf inspect "${TRANSFORMER}::transformer_forward" --all

echo ""
note "Inspecting scaled_dot_product_attention"
uv run sigma jax-perf inspect "${TRANSFORMER}::scaled_dot_product_attention" --callers --callees

# =============================================================================
section "3. SLICE backward from key computation (jax-perf slice)"
# =============================================================================
# Find the line number of the scores computation dynamically
SCORES_LINE=$(grep -n "scores = jnp.matmul(q, jnp.swapaxes" "${TRANSFORMER}" | head -1 | cut -d: -f1)
if [ -n "${SCORES_LINE}" ]; then
	note "Backward slice from scores computation (line ${SCORES_LINE})"
	uv run sigma jax-perf slice "${TRANSFORMER}:${SCORES_LINE}" --depth 3
else
	note "Skipping slice — could not find target line"
fi

echo ""
LOSS_LINE=$(grep -n "return -jnp.sum" "${TRANSFORMER}" | head -1 | cut -d: -f1)
if [ -n "${LOSS_LINE}" ]; then
	note "Backward slice from loss computation (line ${LOSS_LINE})"
	uv run sigma jax-perf slice "${TRANSFORMER}:${LOSS_LINE}" --depth 2
fi

# =============================================================================
section "4. EXTRACT HLO and analyze ops (jax-perf hlo)"
# =============================================================================
note "HLO extraction for transformer forward pass"
uv run sigma jax-perf hlo "${TRANSFORMER}" --show-fusions --show-expensive 10

echo ""
note "HLO extraction for attention kernel (simpler, cleaner HLO)"
uv run sigma jax-perf hlo "${ATTENTION}" --show-fusions --show-expensive 5

# =============================================================================
section "5. ATTRIBUTE cost to source lines (jax-perf costs)"
# =============================================================================
note "Cost attribution for transformer — DEFAULT mode (compact table)"
uv run sigma jax-perf costs "${TRANSFORMER}" --top 15

echo ""
note "Cost attribution for transformer — VERBOSE mode (fusion detail, shapes, split)"
uv run sigma jax-perf costs "${TRANSFORMER}" --top 5 --verbose

echo ""
note "Cost attribution for attention kernel with roofline (--hw M3_MAX_CPU)"
uv run sigma jax-perf costs "${ATTENTION}" --top 10 --hw M3_MAX_CPU

# =============================================================================
section "5b. DEEP ANALYSIS of hot source lines (jax-perf focus)"
# =============================================================================
# Find the hottest line from the attention kernel (the scores matmul)
note "Focus on attention scores computation (line ${SCORES_LINE}) — upstream/downstream graph, roofline, repetition"
uv run sigma jax-perf focus "${TRANSFORMER}:${SCORES_LINE}" --hw M3_MAX_CPU --upstream 2 --downstream 2

echo ""
# Focus on the linear layer (the dominant cost in the transformer)
LINEAR_LINE=$(grep -n "return jnp.dot(x, w) + b" "${TRANSFORMER}" | head -1 | cut -d: -f1)
if [ -n "${LINEAR_LINE}" ]; then
	note "Focus on linear layer (line ${LINEAR_LINE}) — where 80% of FLOPs live"
	uv run sigma jax-perf focus "${TRANSFORMER}:${LINEAR_LINE}" --hw M3_MAX_CPU --upstream 1 --downstream 1
fi

echo ""
note "Focus with --verbose (shows structural repetition too)"
uv run sigma jax-perf focus "${TRANSFORMER}:${SCORES_LINE}" --hw M3_MAX_CPU --upstream 1 --downstream 1 --verbose

echo ""
note "Focus output as JSON (for Claude Code programmatic use)"
uv run sigma jax-perf focus "${TRANSFORMER}:${SCORES_LINE}" --hw M3_MAX_CPU --json 2>/dev/null | python3 -c "
import json, sys
data = json.load(sys.stdin)
print(f'  Line {data.get(\"target_line\", \"?\")}: {data.get(\"source_text\", \"?\").strip()}')
print(f'  Bound: {data.get(\"aggregate_bound\", \"?\")}  AI: {data.get(\"aggregate_ai\", \"?\")}')
instrs = data.get('instructions', [])
print(f'  HLO ops: {len(instrs)} instructions mapped to this line')
dots = [i for i in instrs if i.get('opcode') == 'dot']
if dots:
    print(f'  Dots: {len(dots)} (shapes: {[i.get(\"shape\",{}).get(\"dims\") for i in dots]})')
suggs = data.get('suggestions', [])
if suggs:
    print(f'  Suggestions: {len(suggs)}')
    for s in suggs[:3]:
        print(f'    [{s.get(\"priority\",\"?\")}] {s.get(\"message\",\"?\")[:80]}')
rep = data.get('repetition', [])
if rep:
    print(f'  Repetition patterns: {len(rep)}')
    for r in rep[:3]:
        print(f'    {r.get(\"count\",\"?\")}x {r.get(\"opcode\",\"?\")} {r.get(\"shape_dims\",\"?\")}')
"

# =============================================================================
section "5c. SEMANTIC HLO DIFF between fixtures (jax-perf diff)"
# =============================================================================
note "Comparing HLO structure: attention kernel vs full transformer"
uv run sigma jax-perf diff --before "${ATTENTION}" --after "${TRANSFORMER}"

# =============================================================================
section "6. BENCHMARK performance (jax-perf bench)"
# =============================================================================
note "Benchmarking transformer forward pass"
BENCH1_JSON=$(uv run sigma jax-perf bench "${TRANSFORMER}" --warmup 3 --runs 20 --label transformer_fwd --save --json 2>/dev/null)
LABEL1=$(echo "${BENCH1_JSON}" | python3 -c "import json,sys; print(json.load(sys.stdin).get('label',''))")
echo "${BENCH1_JSON}" | python3 -c "
import json, sys
d = json.load(sys.stdin)
s = d.get('stats', {})
print(f'  {d.get(\"fixture_name\",\"?\")}  ({d.get(\"n_runs\",\"?\")} runs)')
print(f'  Mean: {s.get(\"mean_ms\",0):.3f} ms  Std: {s.get(\"std_ms\",0):.3f} ms  JIT: {s.get(\"jit_ms\",0):.1f} ms')
print(f'  Saved as: {d.get(\"label\",\"\")}')
"

echo ""
note "Benchmarking attention kernel"
BENCH2_JSON=$(uv run sigma jax-perf bench "${ATTENTION}" --warmup 3 --runs 20 --label attention_kernel --save --json 2>/dev/null)
LABEL2=$(echo "${BENCH2_JSON}" | python3 -c "import json,sys; print(json.load(sys.stdin).get('label',''))")
echo "${BENCH2_JSON}" | python3 -c "
import json, sys
d = json.load(sys.stdin)
s = d.get('stats', {})
print(f'  {d.get(\"fixture_name\",\"?\")}  ({d.get(\"n_runs\",\"?\")} runs)')
print(f'  Mean: {s.get(\"mean_ms\",0):.3f} ms  Std: {s.get(\"std_ms\",0):.3f} ms  JIT: {s.get(\"jit_ms\",0):.1f} ms')
print(f'  Saved as: {d.get(\"label\",\"\")}')
"

# =============================================================================
section "6b. COSTS with function utilization (bench + hw combined)"
# =============================================================================
note "Re-running costs with --hw after bench is cached — should show function utilization %"
uv run sigma jax-perf costs "${TRANSFORMER}" --top 5 --hw M3_MAX_CPU

echo ""
note "Attention kernel costs with function utilization"
uv run sigma jax-perf costs "${ATTENTION}" --top 5 --hw M3_MAX_CPU

# =============================================================================
section "7. VERIFY numerical correctness (jax-perf verify)"
# =============================================================================
note "Verifying transformer produces consistent outputs (5 samples)"
uv run sigma jax-perf verify "${TRANSFORMER}" --samples 5

echo ""
note "Verifying attention kernel (tighter tolerance)"
uv run sigma jax-perf verify "${ATTENTION}" --samples 5 --atol 1e-6 --rtol 1e-6

# =============================================================================
section "8. COMPARE benchmark runs (jax-perf compare)"
# =============================================================================
note "Comparing transformer vs attention kernel benchmarks"
if [ -n "${LABEL1}" ] && [ -n "${LABEL2}" ]; then
	uv run sigma jax-perf compare "${LABEL1}" "${LABEL2}"
else
	note "Skipping compare — bench labels not captured"
fi

# =============================================================================
section "9. PROFILE with JAX trace (jax-perf profile)"
# =============================================================================
note "Profiling transformer forward pass (jax-trace mode — limited per-line timing)"
uv run sigma jax-perf profile "${TRANSFORMER}" --mode jax-trace --top 5

# =============================================================================
section "9b. PROFILE with Scalene (per-line timing + unified view)"
# =============================================================================
# Check if Scalene is available
if uv run python -c "import scalene" 2>/dev/null; then
	note "Profiling transformer with Scalene (per-line wall-clock timing)"
	uv run sigma jax-perf profile "${TRANSFORMER}" --mode scalene --top 10

	echo ""
	note "Scalene profile as JSON (unified Python + HLO view)"
	uv run sigma jax-perf profile "${TRANSFORMER}" --mode scalene --top 5 --json 2>/dev/null | python3 -c "
import json, sys
data = json.load(sys.stdin)
unified = data.get('unified', [])
if unified:
    print(f'  Unified view: {len(unified)} lines with merged timing + HLO data')
    for line in unified[:5]:
        sig = line.get('diagnostic', '') or ''
        time = line.get('wall_time_ms')
        flops = line.get('flops', 0)
        lineno = line.get('line', line.get('line_number', '?'))
        time_str = f'{time:.2f}ms' if time else '-'
        flop_str = f'{flops/1e6:.1f}M' if flops > 1e6 else f'{flops/1e3:.0f}K' if flops > 1000 else f'{flops}'
        roofline = line.get('roofline', '')
        print(f'    L{lineno:>3} {time_str:>8} {flop_str:>8}  {roofline:<8} {sig}')
else:
    print('  No unified view (costs data may not be cached)')
    hotspots = data.get('hotspots', [])
    print(f'  Hotspots: {len(hotspots)} lines')
"
else
	warn "Scalene not installed — skipping per-line profiling"
	note "Install with: uv add scalene"
	note "Scalene enables the unified Python + HLO view with per-line wall-clock timing"
fi

# =============================================================================
section "10. JSON OUTPUT for programmatic use"
# =============================================================================
note "All commands support --json. Example: HLO summary as JSON"
uv run sigma jax-perf hlo "${ATTENTION}" --json 2>/dev/null | python3 -c "
import json, sys
data = json.load(sys.stdin)
summary = data.get('summary', {})
print(f'  Total ops:   {summary.get(\"total_ops\", \"?\")}')
print(f'  Total FLOPs: {summary.get(\"total_flops\", \"?\")}')
print(f'  Fusions:     {summary.get(\"n_fusions\", \"?\")}')
breakdown = data.get('op_breakdown', [])
if breakdown:
    print(f'  Top op:      {breakdown[0].get(\"opcode\", \"?\")} ({breakdown[0].get(\"count\", \"?\")}x)')
"

echo ""
note "Costs JSON with function utilization"
uv run sigma jax-perf costs "${ATTENTION}" --top 3 --hw M3_MAX_CPU --json 2>/dev/null | python3 -c "
import json, sys
data = json.load(sys.stdin)
util = data.get('function_utilization')
if util:
    print(f'  Function utilization: {util[\"utilization_pct\"]:.1f}% of {util[\"hw_name\"]} peak')
    print(f'  Achieved: {util[\"achieved_flops_per_sec\"]/1e9:.1f} GFLOP/s vs {util[\"peak_flops_per_sec\"]/1e9:.0f} GFLOP/s peak')
else:
    print('  No function utilization (bench label may not match fixture function name)')
files = data.get('files', [])
lines = files[0]['lines'] if files else []
print(f'  Per-line costs: {len(lines)} lines')
for l in lines[:3]:
    dtypes = l.get('dtypes', [])
    dtype_str = ','.join(dtypes) if dtypes else '?'
    rb = l.get('read_bytes', 0)
    wb = l.get('written_bytes', 0)
    rb_str = f'{rb/1e6:.1f}MB' if rb > 1e6 else f'{rb/1e3:.0f}KB'
    wb_str = f'{wb/1e6:.1f}MB' if wb > 1e6 else f'{wb/1e3:.0f}KB'
    print(f'    L{l.get(\"line\",\"?\"):>3}  {l.get(\"flops\",\"?\")}  [{dtype_str}]  R:{rb_str} W:{wb_str}')
"

echo ""
note "Bench results as JSON"
uv run sigma jax-perf bench "${ATTENTION}" --warmup 2 --runs 5 --json 2>/dev/null | python3 -c "
import json, sys
data = json.load(sys.stdin)
stats = data.get('stats', {})
print(f'  Mean:  {stats.get(\"mean_ms\", 0):.3f} ms')
print(f'  Std:   {stats.get(\"std_ms\", 0):.3f} ms')
print(f'  JIT:   {stats.get(\"jit_ms\", 0):.1f} ms')
"

# =============================================================================
section "DONE"
# =============================================================================
echo "All jax-perf commands demonstrated successfully."
echo ""
echo "Artifacts saved to .jax-perf/:"
ls -1d .jax-perf/*/ 2>/dev/null | sed 's/^/  /' || echo "  (no cached artifacts)"
