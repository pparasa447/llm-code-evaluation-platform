"""Optional SentenceTransformer evidence retrieval over supplied source lines."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def rank_lines(code, rationale, encoder, top_k=5):
    lines = [(i, text) for i, text in enumerate(code.splitlines(), 1) if text.strip()]
    if not lines or not rationale.strip():
        return []
    if top_k < 1 or len(lines) > 1000:
        raise ValueError("Need positive top_k and at most 1000 nonempty source lines")
    query = np.asarray(encoder.encode([rationale], normalize_embeddings=True))
    docs = np.asarray(encoder.encode([text for _,text in lines], normalize_embeddings=True))
    scores = cosine_similarity(query, docs)[0]
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [{"line": lines[j][0], "text": lines[j][1], "cosine_similarity": float(scores[j])}
            for j in order]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--rationale", required=True)
    p.add_argument("--model-dir", type=Path, required=True, help="Trusted locally cached SentenceTransformer model")
    args = p.parse_args()
    from sentence_transformers import SentenceTransformer
    if not args.model_dir.is_dir():
        p.error("Supply an existing local model directory")
    encoder = SentenceTransformer(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    print(json.dumps({"candidates": rank_lines(args.source.read_text(), args.rationale, encoder),
                      "warning": "Semantic proximity is not evidence correctness"}, indent=2))
