import unittest
from src.search_engine import SemanticSearchEngine


class TestSemanticSearchEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.engine = SemanticSearchEngine()

    def test_dataset_contains_eight_workshops(self):
        self.assertEqual(len(self.engine.workshops), 8)

    def test_search_returns_results(self):
        results = self.engine.search("Python coding")
        self.assertGreater(len(results), 0)

    def test_python_search_top_result(self):
        results = self.engine.search("I want to learn Python coding")
        self.assertEqual(
            results[0]["title"],
            "Python Programming for Beginners"
        )

    def test_results_are_sorted_by_score(self):
        results = self.engine.search("Python programming")
        scores = [result["score"] for result in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_unrelated_query_is_not_displayed(self):
        results = self.engine.search(
            "How can I bake a chocolate cake?",
            threshold=0.20
        )
        displayed = [r for r in results if r["should_display"]]
        self.assertEqual(len(displayed), 0)

    def test_result_contains_required_fields(self):
        results = self.engine.search("Python programming")
        required_fields = {
            "id", "title", "category", "date",
            "score", "should_display"
        }
        self.assertTrue(required_fields.issubset(results[0].keys()))


if __name__ == "__main__":
    unittest.main()
