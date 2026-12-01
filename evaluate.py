"""Evaluates retrieval accuracy, MRR, and out-of-scope refusal.

Run with:
    python evaluate.py --offline
    python evaluate.py
"""
import csv
import re
import sys

import rag


def clean(text):
    """Normalize quotes, footnote brackets, and whitespace for reliable phrase checks."""
    text = re.sub(r"[“”]", '"', text.lower())
    text = re.sub(r"\d*\[|\]", "", text)
    return " ".join(text.split())


def run_evaluation(offline=True, index=None):
    """Run the benchmark on eval_questions.csv and return structured metrics."""
    if index is None:
        index = rag.Index(client=None if offline else rag.get_client())

    with open(rag.BASE / "eval_questions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    report_rows = []
    pos_total = 0
    pos_passed = 0
    neg_total = 0
    neg_passed = 0
    rr_sum = 0.0

    for row in rows:
        q = row["question"]
        should_answer = row.get("should_answer", "true").strip().lower() == "true"
        expected_phrase = clean(row.get("expected_phrase", ""))
        expected_section = row.get("expected_section", "").strip().lower()

        results, details = index.search_with_details(q)

        if should_answer:
            pos_total += 1
            rank = next(
                (
                    n
                    for n, r in enumerate(results, 1)
                    if expected_phrase in clean(r["text"])
                    and (
                        not expected_section
                        or expected_section in r.get("section", "").lower()
                    )
                ),
                None,
            )
            passed = rank is not None
            if passed:
                pos_passed += 1
                rr_sum += 1.0 / rank
            status = f"PASS (rank {rank})" if passed else "FAIL"
        else:
            neg_total += 1
            passed = len(results) == 0
            if passed:
                neg_passed += 1
            status = "PASS (rejected)" if passed else f"FAIL ({len(results)} hits)"

        report_rows.append(
            {
                "Status": status,
                "Expected": expected_section if should_answer else "reject (no-match)",
                "Confidence": details["confidence"],
                "Question": q,
            }
        )

    mrr = (rr_sum / pos_total) if pos_total else 0.0
    return {
        "warning": index.warning,
        "rows": report_rows,
        "pos_passed": pos_passed,
        "pos_total": pos_total,
        "neg_passed": neg_passed,
        "neg_total": neg_total,
        "mrr": mrr,
    }


def main():
    offline = "--offline" in sys.argv
    report = run_evaluation(offline=offline)
    if report["warning"]:
        print(f"Warning: {report['warning']}\n")
    for item in report["rows"]:
        print(f"{item['Status']:18} [{item['Confidence']:6}] {item['Question']}")
    print(
        f"\nAnswerable Hit@{rag.TOP_K}: {report['pos_passed']}/{report['pos_total']} "
        f"| MRR: {report['mrr']:.3f} "
        f"| Off-topic Refusal: {report['neg_passed']}/{report['neg_total']}"
    )


if __name__ == "__main__":
    main()
