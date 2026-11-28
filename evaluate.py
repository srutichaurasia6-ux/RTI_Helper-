"""Checks whether search finds the right passage.  python evaluate.py [--offline]"""
import csv
import re
import sys

import rag


def clean(text):
    text = re.sub(r"[“”]", '"', text.lower())
    text = re.sub(r"\d*\[|\]", "", text)          # drop amendment footnote brackets
    return " ".join(text.split())


index = rag.Index(client=None if "--offline" in sys.argv else rag.get_client())
if index.warning:
    print(index.warning)
with open(rag.BASE / "eval_questions.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

hits_found = 0
for row in rows:
    results = index.search(row["question"])
    rank = next((n for n, r in enumerate(results, 1)
                 if clean(row["expected_phrase"]) in clean(r["text"])), None)
    hits_found += rank is not None
    print(f"{'PASS rank ' + str(rank) if rank else 'FAIL':12} {row['question']}")
print(f"\nSearch hit rate in top {rag.TOP_K}: {hits_found}/{len(rows)}")
