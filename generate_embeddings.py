"""
Gita 182 Laws — Sentence-BERT Embedding Generator
===================================================
Run locally or on Google Colab.

Steps:
  1. pip install sentence-transformers numpy
  2. python generate_embeddings.py --input gita_182_laws_final_v2__1_.json
  3. Outputs: gita_embeddings.json  (ready for the HTML visualiser)
"""

import json
import argparse
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Generate SBERT embeddings for Gita laws.")
parser.add_argument(
    "--input",
    default="gita_182_laws_final_v2 (1).json",
    help="Path to the Gita JSON file (default: gita_182_laws_final_v2 (1).json)",
)
parser.add_argument(
    "--output",
    default="gita_embeddings.json",
    help="Output file path (default: gita_embeddings.json)",
)
parser.add_argument(
    "--model",
    default="all-MiniLM-L6-v2",
    help=(
        "SBERT model name (default: all-MiniLM-L6-v2). "
        "Other good choices: all-mpnet-base-v2 (slower, higher quality), "
        "paraphrase-multilingual-MiniLM-L12-v2 (multilingual)"
    ),
)
args = parser.parse_args()


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
print(f"[1/4] Loading laws from: {args.input}")
with open(args.input, "r", encoding="utf-8") as f:
    laws = json.load(f)

print(f"      Found {len(laws)} laws.")


# ---------------------------------------------------------------------------
# Build rich text representations
# ---------------------------------------------------------------------------
def build_text(law: dict) -> str:
    """
    Fuse every meaningful field into a single rich sentence for embedding.

    Strategy:
      law_name + conceptual_domain + philosophical_themes
      + condition + relation + effect
      + all verse texts concatenated
      + keywords
    """
    parts = []

    # Core identity
    parts.append(law.get("law_name", ""))
    parts.append(f"Domain: {law.get('conceptual_domain', '')}")

    themes = law.get("philosophical_themes", [])
    if themes:
        parts.append(f"Themes: {', '.join(themes)}")

    # Causal structure
    condition = law.get("condition", "")
    relation  = law.get("relation", "")
    effect    = law.get("effect", "")
    if condition:
        parts.append(f"Condition: {condition}")
    if relation:
        parts.append(f"Relation: {relation}")
    if effect:
        parts.append(f"Effect: {effect}")

    # Source verses (all texts concatenated)
    verse_texts = [
        v.get("text", "") for v in law.get("source_verses", []) if v.get("text")
    ]
    if verse_texts:
        parts.append("Verses: " + " | ".join(verse_texts))

    # Keywords
    keywords = law.get("keywords", [])
    if keywords:
        parts.append(f"Keywords: {', '.join(keywords)}")

    return " ".join(p for p in parts if p)


print("[2/4] Building rich text representations …")
texts = [build_text(law) for law in laws]

# Preview
print(f"      Sample (law 1):\n      {texts[0][:200]} …\n")


# ---------------------------------------------------------------------------
# Generate embeddings
# ---------------------------------------------------------------------------
print(f"[3/4] Loading SBERT model: {args.model}")
from sentence_transformers import SentenceTransformer  # noqa: E402 (late import for fast --help)

model = SentenceTransformer(args.model)

print("      Encoding 182 laws … (this may take ~10-30 s on CPU)")
embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,   # cosine similarity = dot product after L2-norm
)

print(f"      Embedding shape: {embeddings.shape}")  # (182, dim)


# ---------------------------------------------------------------------------
# Build output JSON
# ---------------------------------------------------------------------------
print(f"[4/4] Saving to: {args.output}")

output = []
for law, text, emb in zip(laws, texts, embeddings):
    output.append(
        {
            "law_id":            law["law_id"],
            "law_name":          law["law_name"],
            "conceptual_domain": law["conceptual_domain"],
            "philosophical_themes": law.get("philosophical_themes", []),
            "condition":         law.get("condition", ""),
            "relation":          law.get("relation", ""),
            "effect":            law.get("effect", ""),
            "keywords":          law.get("keywords", []),
            "source_verses":     [
                {"verse_id": v["verse_id"], "text": v["text"]}
                for v in law.get("source_verses", [])
            ],
            "rich_text":         text,
            "embedding":         emb.tolist(),   # list[float] — JSON-serialisable
        }
    )

with open(args.output, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print(f"\n✅  Done! '{args.output}' contains {len(output)} laws with embeddings.")
print("    Feed this file into the HTML visualiser (gita_network.html).")
