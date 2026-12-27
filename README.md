# LLM Code Evaluation Platform

Compare structured reviews of Python, Java and C++ code against six small, original tasks. Inspect false positives, missed issues and line references. Use a separate test-output track to estimate Pass@k. The application never executes submitted code.

## Try the comparison

Use Python 3.12 from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest httpx
python -m pytest -q
python evaluator.py examples/v1.json examples/v2.json
uvicorn evaluator:app --host 127.0.0.1 --port 8000
```

Open [the dashboard](http://127.0.0.1:8000), select both example JSON files and choose **Compare runs**. The API also exposes GET /tasks and POST /evaluate. Use /docs for request schemas. Docker alternative: `docker build -t review-lab .` and `docker run --rm -p 127.0.0.1:8000:8000 review-lab`.

| Synthetic fixture | Reviews | Exact label match | Micro F1 | Output Pass@1 |
|---|---:|---:|---:|---:|
| v1 | 12 | 75.0% | 76.9% | 75.0% |
| v2 | 12 | 91.7% | 93.3% | 91.7% |

These fixtures deliberately inject errors. The difference illustrates scoring behavior and provides no evidence of model or prompt superiority.

## Architecture

```mermaid
flowchart TD
 A[Task bank] --> B[Public prompts and snippets]
 B --> C[Ollama or external reviewer]
 C --> D[Structured reviews]
 D --> E[Issue and line checks]
 A --> E
 F[Externally recorded test outputs] --> G[Pass at k estimator]
 A --> G
 E --> H[Dashboard and JSON scores]
 G --> H
 D --> I[Independent human grading]
```

## Bring a local model

With an existing Ollama installation and a locally available model, replace MODEL with its name.

```bash
python review.py MODEL v1 > first.json
python review.py MODEL v2 > second.json
python evaluator.py first.json second.json
```

The adapter provides the task, code, cases and label vocabulary. It withholds per-task answers and does not request self-reported test results. Invalid model JSON stops the run. Inspect the failing response before retrying. Live inference is optional and excluded from CI.

## Evaluation contract

- Each review has a unique task/sample pair, issue labels, one-based evidence lines and a rationale. See [example](examples/v1.json). Labels are sets. Precision, recall and F1 pool issue decisions across reviews. An undefined denominator yields null. Exact match measures full label-set equality. An in-range citation does not establish a correct rationale.
- Optional outputs must come from independently observed candidate executions, in case order. For n attempts, c passing all listed cases and k draws, the estimate is 1 − C(n−c,k)/C(n,k). Average over eligible tasks only. Fewer than k attempts excludes a task. No eligible tasks yields null. A result measures only the supplied cases. The service cannot attest to the origin of the observations.
- Use matched tasks, sample counts, model versions and decoding settings. Record invalid outputs and abstentions alongside scores. Review unsupported issues and missing evidence with [the human rubric](RUBRIC.md). The public reference set is suitable for development, not hidden evaluation.
- Run locally with trusted input. There is no user authentication, sandbox or persistent submission store. Do not expose the service publicly or supply employer code.
