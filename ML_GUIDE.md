# Learning to prioritize questionable code reviews

This is an experimental supervised classifier alongside the exact evaluator, not a substitute for ground truth or a production reward model.

## Reproduce

    pip install -r requirements-ml.txt
    python -m unittest discover -s ml_tests -v
    python review_ml.py
    pip install -r requirements-deep.txt
    python review_ml.py --deep --artifacts ml_artifacts/deep

The dataset reader uses Pandas to normalize the two existing synthetic runs (48 rows, 12 original task groups). Risk labels mean an incorrect issue set, missing required citations, or invalid line numbers. Features are available before grading: issue claims, evidence counts, public code/spec, review rationale and lexical overlap. Gold labels, reference answers and recorded execution outputs are excluded from inference.

Three stratified group folds hold out entire tasks, including both prompt versions and duplicated samples. Dictionary vocabulary and standardization are fitted separately within each fold. Logistic regression is the baseline; the PyTorch 32→16 MLP uses ReLU, dropout, AdamW, weighted binary cross entropy, backpropagation and sigmoid inference. The report contains out-of-fold class scores, precision, recall, F1, average precision, Brier score (not a calibration guarantee), confusion matrix and neural training-loss curves as data. The model trained on all rows is separately exported for inference, not used for its reported evaluation scores.

Run `python review_ml.py --predict request.json`, where JSON contains task (code, spec, language) and review (issues, evidence, rationale). Add --deep and point at the matching deep artifact directory for neural inference. Load only trusted locally generated artifacts; joblib is unsafe for untrusted files.

## Optional semantic evidence search

    pip install -r requirements-semantic.txt
    python semantic_evidence.py my_code.py --rationale "Zero input is mishandled" --model-dir /path/to/local/sentence-transformer

SentenceTransformer embeddings and cosine similarity rank original, numbered source lines against the submitted rationale. This is an advisory retrieval step; it cannot verify that an issue is real. The local model path is explicit and no automatic model download is performed.

## Limits and next steps

Only 12 public, simple tasks with scripted reviews; exact fixture metrics can be optimistic because mistakes share canned wording. Do not claim generalization to real reviews. Use diverse independently human-graded code tasks, hold out repositories and prompt families, and measure calibration and false-negative rate before operational use. No submitted code is executed. No credentials or proprietary code should be committed.
