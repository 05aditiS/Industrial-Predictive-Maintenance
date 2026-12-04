"""
Unit Test Suite for Maintenance Intelligence (`tests.test_rag`)
--------------------------------------------------------------
Validates (without trained model files):
1. Knowledge-base parsing: front matter, section chunking, citations.
2. TF-IDF retrieval: sensor-ID matching, deterministic ordering, empty queries.
3. Sensor deviation scoring against a healthy baseline.
4. Recommendation grounding: the matching health-status policy section is always
   cited first and contradicting status sections are excluded.
5. Generators: extractive output only quotes the knowledge base; the LLM
   generator uses the injected client and falls back to extractive on failure.
"""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.assistant import POLICY_DOC_ID, MaintenanceAssistant, rul_band
from src.rag.generator import AnthropicGenerator, ExtractiveGenerator
from src.rag.knowledge_base import load_knowledge_base, parse_markdown_document
from src.rag.retriever import TfidfRetriever
from src.rag.sensor_context import SENSOR_CATALOG, compute_sensor_deviations

BASELINE = {
    "window_size": 10,
    "sensors": {
        "s_3": {"mean": 1590.0, "std": 2.0},
        "s_4": {"mean": 1405.0, "std": 3.0},
        "s_7": {"mean": 554.0, "std": 0.3},
        "s_11": {"mean": 47.3, "std": 0.1},
        "s_12": {"mean": 522.0, "std": 0.3},
    },
}


def make_result(status="Critical", rul=12.0, features=None, is_anomaly=1):
    return {
        "unit_id": 7,
        "cycle": 180,
        "predicted_rul": rul,
        "anomaly_score": 0.55,
        "is_anomaly": is_anomaly,
        "anomaly_risk": 0.8,
        "rul_risk": 0.9,
        "health_score": {"Healthy": 85.0, "Warning": 50.0, "Critical": 12.0}[status],
        "health_status": status,
        "ready": True,
        "status": "SCORED",
        "reason": None,
        "features": features or {},
    }


HPC_DEGRADED = {
    "s_3_mean_10": 1600.0,   # +5 SD (rises with degradation)
    "s_4_mean_10": 1420.0,   # +5 SD
    "s_7_mean_10": 552.5,    # -5 SD (falls with degradation)
    "s_11_mean_10": 47.8,    # +5 SD
    "s_12_mean_10": 520.5,   # -5 SD
}


class TestKnowledgeBase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.chunks = load_knowledge_base()

    def test_corpus_loads_with_unique_chunk_ids(self):
        self.assertGreaterEqual(len({c.doc_id for c in self.chunks}), 8)
        ids = [c.chunk_id for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_readme_is_not_indexed(self):
        self.assertFalse(any(Path(c.source_path).name.lower() == "readme.md" for c in self.chunks))

    def test_policy_has_one_section_per_status(self):
        sections = [c.section for c in self.chunks if c.doc_id == POLICY_DOC_ID]
        for status in ("Healthy status", "Warning status", "Critical status"):
            self.assertEqual(sum(s.startswith(status) for s in sections), 1, status)

    def test_front_matter_and_sections_parsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.md"
            path.write_text(
                "---\ndoc_id: T-1\ntitle: Test Doc\ncategory: procedure\ntags: S_11, HPC\n---\n"
                "# Test Doc\n\nIntro text.\n\n## Step one\n- do a\n\n## Step two\n1. do b\n",
                encoding="utf-8",
            )
            chunks = parse_markdown_document(path)
        self.assertEqual([c.section for c in chunks], ["Overview", "Step one", "Step two"])
        self.assertEqual(chunks[1].citation, "[T-1 §Step one]")
        self.assertEqual(chunks[0].tags, ["s_11", "hpc"])
        self.assertNotIn("# Test Doc", chunks[0].text)


class TestRetriever(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.retriever = TfidfRetriever(load_knowledge_base())

    def test_sensor_id_query_hits_sensor_docs(self):
        hits = self.retriever.search("s_11 rising", top_k=3)
        self.assertTrue(hits)
        self.assertTrue(any("s_11" in h.chunk.search_text for h in hits))

    def test_topic_queries(self):
        cases = {
            "compressor water wash fouling": "SOP-WASH-001",
            "borescope blade inspection": "SOP-BORE-001",
            "single sensor spike false alarm": "TRB-SENSOR-001",
        }
        for query, expected in cases.items():
            top = self.retriever.search(query, top_k=1)[0].chunk.doc_id
            self.assertEqual(top, expected, query)

    def test_scores_sorted_and_deterministic(self):
        a = self.retriever.search("hpc degradation inspection", top_k=5)
        b = self.retriever.search("hpc degradation inspection", top_k=5)
        self.assertEqual([h.chunk.chunk_id for h in a], [h.chunk.chunk_id for h in b])
        scores = [h.score for h in a]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.retriever.search("   "), [])


class TestSensorDeviations(unittest.TestCase):

    def test_degradation_direction(self):
        devs = {d.sensor: d for d in compute_sensor_deviations(HPC_DEGRADED, BASELINE)}
        self.assertEqual(set(devs), {"s_3", "s_4", "s_7", "s_11", "s_12"})
        self.assertTrue(all(d.degradation_consistent for d in devs.values()))
        self.assertLess(devs["s_7"].z_score, 0)
        self.assertGreater(devs["s_11"].z_score, 0)

    def test_opposite_direction_flagged(self):
        devs = compute_sensor_deviations({"s_11_mean_10": 46.8}, BASELINE)  # -5 SD, unusual
        self.assertEqual(len(devs), 1)
        self.assertFalse(devs[0].degradation_consistent)

    def test_threshold_and_missing_baseline(self):
        self.assertEqual(compute_sensor_deviations({"s_11_mean_10": 47.35}, BASELINE), [])
        self.assertEqual(compute_sensor_deviations(HPC_DEGRADED, None), [])

    def test_catalog_covers_all_sensors(self):
        self.assertEqual(set(SENSOR_CATALOG), {f"s_{i}" for i in range(1, 22)})


class TestAssistant(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.assistant = MaintenanceAssistant(generator=ExtractiveGenerator(), sensor_baseline=BASELINE)

    def test_rul_bands(self):
        self.assertTrue(rul_band(5).startswith("Imminent"))
        self.assertTrue(rul_band(45).startswith("Short"))
        self.assertTrue(rul_band(100).startswith("Medium"))
        self.assertTrue(rul_band(200).startswith("Long"))
        self.assertIsNone(rul_band(None))

    def test_critical_recommendation_cites_critical_policy_first(self):
        resp = self.assistant.recommend(make_result("Critical", 12.0, HPC_DEGRADED))
        first = resp.citations[0]
        self.assertEqual(first["doc_id"], POLICY_DOC_ID)
        self.assertTrue(first["section"].startswith("Critical status"))
        other = [c for c in resp.citations[1:] if c["doc_id"] == POLICY_DOC_ID]
        self.assertFalse(any(c["section"].startswith(("Healthy status", "Warning status")) for c in other))
        self.assertIn("SOP-HPC-001", {c["doc_id"] for c in resp.citations})
        self.assertIn("HPC degradation", resp.answer)
        self.assertEqual(len(resp.sensor_deviations), 5)

    def test_healthy_without_drift_gets_no_repair_procedures(self):
        resp = self.assistant.recommend(make_result("Healthy", 200.0, {}, is_anomaly=0))
        self.assertTrue(resp.citations[0]["section"].startswith("Healthy status"))
        self.assertFalse(any(c["doc_id"].startswith("SOP-") for c in resp.citations))

    def test_recommend_requires_scored_result(self):
        with self.assertRaises(ValueError):
            self.assistant.recommend({"status": "WARMUP"})

    def test_question_leads_retrieval(self):
        resp = self.assistant.answer_question(
            "How do I check whether a compressor wash worked?", make_result("Warning", 50.0, HPC_DEGRADED)
        )
        self.assertEqual(resp.citations[0]["doc_id"], "SOP-WASH-001")
        self.assertEqual(resp.unit_id, 7)

    def test_extractive_answer_only_quotes_corpus(self):
        resp = self.assistant.answer_question("borescope inspection sequence")
        self.assertEqual(resp.mode, "extractive")
        for c in resp.citations:
            self.assertIn(c["citation"], resp.answer)


class _FakeMessages:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("network down")

        class Block:
            text = "Inspect the HPC [SOP-HPC-001 §Inspection steps]."

        class Resp:
            content = [Block()]

        return Resp()


class _FakeClient:
    def __init__(self, fail=False):
        self.messages = _FakeMessages(fail)


class TestGenerators(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.retriever = TfidfRetriever(load_knowledge_base())

    def test_llm_generator_sends_grounded_prompt(self):
        client = _FakeClient()
        gen = AnthropicGenerator(model="test-model", client=client)
        hits = self.retriever.search("hpc inspection", top_k=2)
        out = gen.generate("What next?", hits, "Engine 7 is Critical.")
        self.assertEqual(out.mode, "llm")
        self.assertEqual(out.model, "test-model")
        sent = client.messages.calls[0]["messages"][0]["content"]
        self.assertIn("Engine 7 is Critical.", sent)
        self.assertIn(hits[0].chunk.citation, sent)

    def test_llm_generator_falls_back_on_error(self):
        gen = AnthropicGenerator(model="test-model", client=_FakeClient(fail=True))
        hits = self.retriever.search("hpc inspection", top_k=2)
        out = gen.generate("What next?", hits, None)
        self.assertEqual(out.mode, "extractive")
        self.assertIn(hits[0].chunk.citation, out.answer)


if __name__ == "__main__":
    unittest.main()
