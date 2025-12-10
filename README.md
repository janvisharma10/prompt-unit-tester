<div align="center">

# prompt-unit-tester

**Test your LLM prompts like you test your code.**

Run multiple prompt variants against the same inputs, measure output variance (flicker), and catch unstable behaviour before it reaches production.

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-22c55e?style=flat)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat)](CONTRIBUTING.md)

</div>

---

## The problem

You write a prompt. It works great on your test input. You ship it. Three days later a user reports nonsense output. You tweak the prompt. Now a different input breaks. Sound familiar?

LLM outputs are non-deterministic. The same prompt can produce wildly different results across inputs, models, and time. **prompt-unit-tester** gives you a structured way to measure that instability — a *flicker score* — so you can compare prompt variants objectively and catch regressions early.

---

## How it works

1. You define a set of **prompt variants** (e.g. concise vs. detailed, v1 vs. v2)
2. You provide a list of **test inputs** (real examples from your use case)
3. The tool runs every `(prompt, input)` combination through your LLM
4. It computes a **flicker score** (0.0 = perfectly stable, 1.0 = maximally unstable) using normalised pairwise Levenshtein distance across outputs
5. You get a ranked report showing which prompt is most stable

---

## Install

```bash
pip install prompt-unit-tester
```

No external dependencies. Works with Python 3.8+.

---

## Quick start

### 1. Define your prompts

Create a `prompts.json` file:

```json
[
  {
    "id": "v1_direct",
    "template": "Summarise the following in one sentence: {input}",
    "description": "Direct one-sentence summary"
  },
  {
    "id": "v2_structured",
    "template": "Read the text below and provide a concise one-sentence summary.\n\nText: {input}\n\nSummary:",
    "description": "Structured with explicit label"
  },
  {
    "id": "v3_bullets",
    "template": "List the 3 most important points from: {input}",
    "description": "Bullet point format"
  }
]
```

### 2. Run the suite

```bash
# Using Ollama (local, free)
promptunit run --prompts prompts.json \
               --input "Python is a high-level language." \
               --input "Docker packages apps with their dependencies." \
               --adapter ollama \
               --model llama3

# Using OpenAI
OPENAI_API_KEY=sk-... promptunit run --prompts prompts.json \
               --input-file inputs.txt \
               --adapter openai \
               --model gpt-4o-mini
```

### 3. Read the report

```
  Suite: prompts
  Runs: 9  |  Errors: 0

  Prompt ID                Runs  Errors   Avg Lat  Stability
  ---------------------------------------------------------------
  v2_structured               3       0    1.243s  STABLE   (0.082)
  v1_direct                   3       0    1.187s  MODERATE (0.241)
  v3_bullets                  3       0    1.312s  UNSTABLE (0.487)

  Most stable:   v2_structured (flicker=0.082)
  Most unstable: v3_bullets    (flicker=0.487)
```

---

## CLI reference

### `promptunit run`

```
--prompts FILE          JSON file with prompt configs (required)
--input TEXT            One or more input strings
--input-file FILE       Text file with one input per line
--adapter ADAPTER       ollama | openai | echo (default: echo)
--model MODEL           Model name (default: llama3)
--url URL               Adapter base URL
--api-key KEY           API key (or set OPENAI_API_KEY)
--timeout N             Per-request timeout in seconds (default: 60)
--output FILE           Save full results to JSON
--max-flicker N         Exit 1 if any prompt exceeds this score (CI use)
--show-outputs          Print a sample output per prompt
--json                  Output results as JSON to stdout
--quiet                 Suppress progress output
```

### `promptunit check`

Check a saved results file against a threshold — useful in CI pipelines:

```bash
promptunit run --prompts prompts.json --input-file inputs.txt \
               --adapter ollama --output results.json

# In CI: fail if any prompt has flicker > 0.3
promptunit check --results results.json --max-flicker 0.3
```

### `promptunit demo`

Run a built-in demo suite with no LLM required:

```bash
promptunit demo
```

---

## Flicker score explained

The flicker score is computed as the **mean normalised pairwise Levenshtein distance** across all outputs for a given prompt:

```
flicker = mean( edit_distance(a, b) / max(len(a), len(b)) )
          for all unique pairs (a, b) in outputs
```

| Score range | Label | Meaning |
|-------------|-------|---------|
| 0.00 – 0.14 | STABLE | Outputs are very consistent |
| 0.15 – 0.39 | MODERATE | Some variation, worth monitoring |
| 0.40 – 1.00 | UNSTABLE | High variance, prompt needs work |

---

## Use as a library

```python
from promptunit import PromptSuite, run_suite
from promptunit.models import PromptConfig
from promptunit.adapters import OllamaAdapter
from promptunit.reporters.console import print_report

prompts = [
    PromptConfig("v1", "Summarise: {input}",          "Direct"),
    PromptConfig("v2", "Give a summary of: {input}",  "Indirect"),
]

suite  = PromptSuite("my_suite", prompts, inputs=["text one", "text two", "text three"])
result = run_suite(suite, OllamaAdapter(model="llama3"))

print_report(result)
print(f"Most stable: {result.most_stable.prompt_id}")
```

---

## CI integration

Add to your GitHub Actions workflow:

```yaml
- name: Run prompt stability tests
  run: |
    pip install prompt-unit-tester
    promptunit run \
      --prompts prompts.json \
      --input-file test_inputs.txt \
      --adapter openai \
      --output results.json
    promptunit check --results results.json --max-flicker 0.3
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

---

## Project structure

```
prompt-unit-tester/
├── promptunit/
│   ├── __init__.py          # Public API exports
│   ├── models.py            # PromptConfig, RunResult, PromptStats dataclasses
│   ├── adapters.py          # OllamaAdapter, OpenAIAdapter, EchoAdapter, StaticAdapter
│   ├── variance.py          # Levenshtein distance, flicker score, semantic similarity
│   ├── suite.py             # PromptSuite, SuiteResult, run_suite()
│   ├── cli.py               # CLI entry point (run, check, demo)
│   └── reporters/
│       ├── console.py       # Coloured terminal report
│       └── json_reporter.py # JSON serialisation
├── tests/
│   ├── test_variance.py
│   └── test_suite.py
├── docs/
│   └── index.html
└── pyproject.toml
```

---
