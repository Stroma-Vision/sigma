# jax-improve

Claude Code plugin for AI-native JAX performance optimization. Teaches Claude how to use `jax-perf` to profile, analyze, optimize, and verify JAX code.

## Components

### Skill: `/perf`

The main optimization workflow. Guides Claude through:

1. **Profile** — find hotspots with `sigma jax-perf profile`
2. **Cost attribution** — map HLO FLOPs to source lines with `sigma jax-perf costs --hw <preset>`
3. **Deep analysis** — structural HLO analysis with `sigma jax-perf focus`
4. **Code structure** — AST analysis with `sigma jax-perf inspect` and `sigma jax-perf slice`
5. **Edit** — apply the optimization
6. **Verify** — correctness check with `sigma jax-perf verify`
7. **Benchmark** — measure speedup with `sigma jax-perf bench` + `sigma jax-perf compare`
8. **HLO diff** — confirm the transformation landed with `sigma jax-perf diff`

### Agent: `perf-investigator`

Autonomous investigation agent dispatched by `/perf` (not user-invocable directly). Given a fixture, returns a structured diagnosis:

- Hot lines ranked by cost with roofline classification
- HLO structural analysis (copies, repetition, fusion state)
- Ranked optimization opportunities with supporting data

### Agent: `perf-validator`

Post-edit validation agent dispatched by `/perf` (not user-invocable directly). After an optimization:

- Verifies numerical correctness
- Benchmarks before/after with statistical significance
- Diffs HLO to confirm the intended transformation landed
- Returns a go/no-go verdict

## Installation

The plugin lives inside the [sigma](https://gitea.stroma.xyz/stroma/sigma) repository. Clone, then point Claude Code at the plugin directory:

```bash
git clone git@gitea.stroma.xyz:stroma/sigma.git
claude --plugin-dir sigma/jax-improve
```

Or use `/reload-plugins` if already running Claude Code.

## Prerequisites

- Claude Code with sub-agent and skill support
- `sigma` installed in the active environment so `sigma jax-perf` resolves on `PATH` (see the [sigma README](https://gitea.stroma.xyz/stroma/sigma) for install instructions)
- A `perf_fixtures/` directory with fixture files (use `sigma jax-perf init` to scaffold)

## Usage

```shell
/perf perf_fixtures/train_step.py
```

Or let Claude trigger it automatically when you ask to optimize JAX code.
