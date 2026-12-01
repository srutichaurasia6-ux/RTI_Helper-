"""Offline & mocked unit tests for the RTI Act, 2005 chatbot (zero live API calls)."""
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate  # noqa: E402
import rag  # noqa: E402
import rti_tools  # noqa: E402


class TestPDFAndChunking(unittest.TestCase):
    def test_clean_pdf_text_fixes_broken_words_and_hyphens(self):
        raw = "11\n9. Grounds for reject ion.\nsub -\nsection (1) and applic ant not ice."
        cleaned = rag.clean_pdf_text(raw)
        self.assertFalse(cleaned.startswith("11"))
        self.assertIn("rejection", cleaned)
        self.assertIn("sub-section", cleaned)
        self.assertIn("applicant", cleaned)
        self.assertIn("notice", cleaned)

    def test_section_20_cross_page_stays_intact(self):
        chunks = rag.load_chunks()
        sec20 = [c for c in chunks if "Section 20" in c.get("section", "")]
        self.assertTrue(sec20, "Section 20 chunk should exist")
        combined = " ".join(c["text"] for c in sec20)
        self.assertIn("two hundred and fifty rupees", combined.lower())
        self.assertIn("18-19", sec20[0]["pages"])

    def test_deduplicates_identical_chunks_and_skips_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sample = "Section 7. Disposal of request.—Provide information within thirty days of receipt."
            (p / "a.txt").write_text(sample, encoding="utf-8")
            (p / "b.txt").write_text(sample, encoding="utf-8")
            (p / "bad.pdf").write_bytes(b"not a real pdf")
            chunks, warnings = rag.load_chunks_with_warnings(p)
            self.assertEqual(len(chunks), 1)
            self.assertTrue(any("bad.pdf" in w for w in warnings))


class TestRAGSafetyAndOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = rag.Index(client=None)

    def test_offline_mode_makes_zero_api_calls(self):
        self.assertIsNone(self.index.client)
        self.assertIsNone(self.index.vectors)
        text, hits, mode = rag.answer(self.index, "How many days does the officer have to reply?")
        self.assertEqual(mode, "search-only")
        self.assertTrue(len(hits) > 0)

    def test_unrelated_queries_are_rejected(self):
        for q in ("How do I bake a chocolate cake?", "xyzzyqwerty123"):
            res = rag.answer_with_details(self.index, q)
            self.assertEqual(res["answer"], rag.NOT_FOUND)
            self.assertEqual(res["hits"], [])
            self.assertEqual(res["mode"], "no-match")

    def test_pii_redaction(self):
        cleaned, types = rag.redact_pii(
            "My phone is 9876543210, email student@example.com, id 1234 5678 9012"
        )
        self.assertNotIn("9876543210", cleaned)
        self.assertNotIn("student@example.com", cleaned)
        self.assertNotIn("1234 5678 9012", cleaned)
        self.assertEqual(set(types), {"phone", "email", "12-digit ID"})

    def test_corrupted_cache_recovers_and_non_retryable_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "doc.txt").write_text(
                "Section 6. Request.—A person shall make a request with prescribed fee.",
                encoding="utf-8",
            )
            bad_cache = tmp_path / "cache.json"
            bad_cache.write_text("{broken json", encoding="utf-8")

            fake_client = MagicMock()
            with patch("rag.embed", side_effect=RuntimeError("401 Invalid API key")) as mock_embed:
                with patch("rag.time.sleep") as mock_sleep:
                    idx = rag.Index(docs_dir=tmp_path, client=fake_client, cache=bad_cache)
                    self.assertIsNone(idx.vectors)
                    self.assertIn("Meaning search is off", idx.warning)
                    mock_embed.assert_called_once()
                    mock_sleep.assert_not_called()

    def test_verify_citations_and_mocked_llm_answer(self):
        fake_client = MagicMock()
        fake_client.interactions.create.return_value = MagicMock(
            output_text="The PIO must reply within 30 days [1] and 48 hours for life or liberty [99]."
        )
        fake_index = rag.Index(client=None)
        fake_index.client = fake_client
        res = rag.answer_with_details(fake_index, "How many days does the officer have to reply?")
        self.assertEqual(res["citations"]["valid"], [1])
        self.assertEqual(res["citations"]["invalid"], [99])
        self.assertTrue(len(res["followups"]) == 3)

    def test_offline_evaluation_benchmark(self):
        report = evaluate.run_evaluation(offline=True, index=self.index)
        self.assertEqual(report["pos_passed"], report["pos_total"])
        self.assertEqual(report["neg_passed"], report["neg_total"])


class TestRTITools(unittest.TestCase):
    def test_deadlines_calculation(self):
        dl = rti_tools.calculate_rti_deadlines(date(2026, 1, 1), life_or_liberty=False)
        self.assertEqual(dl["transfer_deadline"], date(2026, 1, 6))
        self.assertEqual(dl["pio_deadline"], date(2026, 1, 31))
        self.assertEqual(dl["first_appeal_end"], date(2026, 3, 2))

    def test_letter_generators_english_and_hindi(self):
        eng = rti_tools.generate_rti_application("Education Dept", "Delhi", ["Status of scholarship"], bpl=True)
        self.assertIn("Section 6(1)", eng)
        self.assertIn("Below Poverty Line", eng)

        hin = rti_tools.generate_first_appeal("Education Dept", "Delhi", date(2026, 1, 1), "PIO", "No reply", "30 days passed", language="Hindi")
        self.assertIn("धारा 19(1)", hin)

    def test_highlight_keywords_escapes_html(self):
        out = rti_tools.highlight_keywords_html("<script>alert(1)</script> thirty days", ["thirty"])
        self.assertNotIn("<script>", out)
        self.assertIn("<mark", out)


if __name__ == "__main__":
    unittest.main()
