"""Optional local model adapter. Never send references, gold labels per task or expected outputs."""

import json
from urllib import request
from evaluator import tasks, Run

PROMPTS = {
    "v1": "Review this implementation against its specification.",
    "v2": "Trace each boundary case. Report only defects contradicted by the specification.",
}


def generate(prompt, model):
    body = json.dumps(
        dict(
            model=model,
            prompt=prompt,
            format="json",
            stream=False,
            options={"temperature": 0, "num_predict": 400},
        )
    ).encode()
    req = request.Request(
        "http://127.0.0.1:11434/api/generate",
        body,
        {"Content-Type": "application/json"},
    )
    with request.build_opener(request.ProxyHandler({})).open(
        req, timeout=120
    ) as response:
        return json.loads(json.load(response)["response"])


def run(model, version, call=generate):
    bank = tasks()
    reviews = []
    for t in bank["tasks"]:
        prompt = (
            PROMPTS[version]
            + " Return JSON with issues (array chosen from "
            + str(bank["labels"])
            + ", empty if correct), evidence (one-based source line numbers) "
            "and rationale (string). Input: " + json.dumps(t)
        )
        answer = call(prompt, model)
        reviews.append(
            dict(
                task=t["id"],
                sample="1",
                **{k: answer[k] for k in ("issues", "evidence", "rationale")},
            )
        )
    return Run(model=model, prompt_version=version, reviews=reviews)


if __name__ == "__main__":
    import sys

    print(run(sys.argv[1], sys.argv[2]).model_dump_json(indent=2))
