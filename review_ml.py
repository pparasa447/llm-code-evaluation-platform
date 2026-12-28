"""Train a review-risk classifier; never execute code or use gold answers at inference."""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42


def features(task, review):
    """Only public task fields and submitted review; exclude IDs, outputs and reference."""
    code, spec, rationale = task["code"], task["spec"], review["rationale"]
    tokenize = lambda s: set(re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", s.lower()))
    words, code_words = tokenize(rationale), tokenize(code + " " + spec)
    n = len(code.splitlines())
    evidence = review["evidence"]
    issues = review["issues"]
    f = {"language=" + task["language"]: 1., "issue_count": len(set(issues)),
         "evidence_count": len(set(evidence)), "bad_lines": sum(not 1 <= x <= n for x in evidence),
         "missing_evidence": int(bool(issues and not evidence)),
         "rationale_words": len(words), "code_lines": n,
         "lexical_overlap": len(words & code_words) / max(1, len(words))}
    for issue in set(issues):
        f["issue=" + issue] = 1.
    for word in words:
        f["rationale=" + word] = 1.
    return f


def dataset(paths):
    tasks = {t["id"]: t for t in json.loads((ROOT / "tasks.json").read_text())}
    rows = []
    for path in paths:
        run = json.loads(Path(path).read_text())
        for review in run["reviews"]:
            task = tasks[review["task"]]
            f = features(task, review)
            risk = (set(review["issues"]) != set(task["issues"]) or
                    bool(f["bad_lines"] or f["missing_evidence"]))
            rows.append(dict(task=task["id"], run=run["prompt_version"],
                             sample=review["sample"], risk=int(risk), features=f))
    return pd.DataFrame(rows)


def vectorizer():
    return make_pipeline(DictVectorizer(sparse=False), StandardScaler())


def neural_model(width):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Dropout(.15),
                         nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))


def fit_neural(x, y, epochs=60):
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = neural_model(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    X = torch.tensor(x, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
    weight = torch.tensor([max(1, int((y == 0).sum())) / max(1, int((y == 1).sum()))])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    losses = []
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X), Y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), losses


def neural_predict(model, x):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).numpy().ravel()


def metrics(y, probability):
    pred = probability >= .5
    return {"f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "average_precision": float(average_precision_score(y, probability)),
            "brier": float(brier_score_loss(y, probability)),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def train(paths, out, deep=False):
    frame = dataset(paths)
    y = frame.risk.to_numpy()
    group = frame.task.to_numpy()
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    probabilities = {"logistic": np.zeros(len(y))}
    if deep:
        probabilities["neural"] = np.zeros(len(y))
    fold_records = []
    for i, (tr, te) in enumerate(folds.split(frame, y, group)):
        assert not set(group[tr]) & set(group[te])
        if len(set(y[tr])) != 2:
            raise ValueError("Each training fold needs both classes; supply more labeled tasks")
        v = vectorizer()
        xtr = v.fit_transform(frame.features.iloc[tr].tolist())
        xte = v.transform(frame.features.iloc[te].tolist())
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)
        lr.fit(xtr, y[tr])
        probabilities["logistic"][te] = lr.predict_proba(xte)[:, 1]
        entry = {"fold": i, "train_tasks": sorted(set(group[tr])),
                 "test_tasks": sorted(set(group[te]))}
        if deep:
            net, losses = fit_neural(xtr, y[tr])
            probabilities["neural"][te] = neural_predict(net, xte)
            entry["neural_training_loss"] = losses
        fold_records.append(entry)
    out.mkdir(parents=True, exist_ok=True)
    result = {"dataset": "public task-bank reviews; synthetic inputs are not independent real reviews",
              "rows": len(frame), "tasks": frame.task.nunique(), "risk_rows": int(y.sum()),
              "folds": fold_records, "metrics": {k: metrics(y, p) for k,p in probabilities.items()}}
    for k, p in probabilities.items():
        frame[k + "_risk_score"] = p
    frame.drop(columns="features").to_csv(out / "oof_predictions.csv", index=False)
    v = vectorizer()
    x = v.fit_transform(frame.features.tolist())
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED).fit(x, y)
    joblib.dump({"version": 1, "vectorizer": v, "logistic": lr}, out / "review.joblib")
    if deep:
        import torch
        net, loss = fit_neural(x, y)
        torch.save({"width": x.shape[1], "state": net.state_dict()}, out / "review.pt")
        result["final_training_loss"] = loss
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


def predict(task, review, out, deep=False):
    # Artifact must be generated locally or otherwise trusted: joblib can execute code.
    bundle = joblib.load(out / "review.joblib")
    x = bundle["vectorizer"].transform([features(task, review)])
    score = float(bundle["logistic"].predict_proba(x)[0, 1])
    result = {"logistic_risk_score": score, "review_required": score >= .5,
              "warning": "Experimental review prioritization, not a correctness verdict"}
    if deep:
        import torch
        ckpt = torch.load(out / "review.pt", map_location="cpu", weights_only=True)
        model = neural_model(ckpt["width"])
        model.load_state_dict(ckpt["state"])
        result["neural_risk_score"] = float(neural_predict(model, x)[0])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=ROOT / "ml_artifacts")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--predict", type=Path, help="JSON with public task and review objects")
    p.add_argument("runs", nargs="*", type=Path)
    args = p.parse_args()
    if args.predict:
        item = json.loads(args.predict.read_text())
        result = predict(item["task"], item["review"], args.artifacts, args.deep)
    else:
        result = train(args.runs or [ROOT/"examples/v1.json", ROOT/"examples/v2.json"],
                       args.artifacts, args.deep)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
