import unittest

from app.logic import (
    calculate_metrics,
    disagreement_rate,
    majority_consensus,
    normalized_input,
    synthetic_cases,
    validate_case,
)


class LogicTests(unittest.TestCase):
    def test_synthetic_cases_are_labelled_or_flagged_for_review(self):
        labels = ["billing", "technical", "account", "shipping"]
        cases = synthetic_cases(labels, 5)
        self.assertEqual(len(cases), 20)
        for case in cases:
            self.assertIn(case["expected_label"], [*labels, None])
            self.assertTrue(case["generation_method"].startswith("deterministic_template:"))
            self.assertTrue(case["ambiguous"] or case["expected_label"] in labels)
        self.assertTrue(any(case["expected_label"] is None for case in cases))

    def test_case_validation_checks_labels_rules_and_ambiguity(self):
        labels = ["billing", "technical"]
        rules = {"required_terms": ["order"], "min_input_length": 5}
        self.assertEqual(validate_case("Help with order", "billing", labels, rules), ("valid", None))
        self.assertEqual(validate_case("Hi", "billing", labels, rules)[0], "invalid")
        self.assertEqual(validate_case("Help with order", "other", labels, rules)[0], "invalid")
        self.assertEqual(validate_case("Help with order", None, labels, rules, ambiguous=True)[0], "needs_review")

    def test_duplicate_normalization_ignores_case_and_punctuation(self):
        self.assertEqual(normalized_input("I WAS charged, twice!"), normalized_input("i was charged twice"))

    def test_majority_vote_marks_conflicts_and_ties_for_review(self):
        success = lambda label: {"status": "success", "predicted_label": label, "abstain": False}
        winner = majority_consensus([success("billing"), success("billing"), success("technical")])
        self.assertEqual(winner["label"], "billing")
        self.assertEqual(winner["status"], "disagreement")
        tie = majority_consensus([success("billing"), success("technical")])
        self.assertIsNone(tie["label"])
        self.assertEqual(tie["status"], "disagreement")
        unanimous = majority_consensus([success("billing"), success("billing")])
        self.assertEqual(unanimous["status"], "agreed")
        single = majority_consensus([success("billing")])
        self.assertEqual(single["status"], "single_model")

    def test_disagreement_rate_uses_all_comparable_cases_as_denominator(self):
        row = lambda label: {"status": "success", "predicted_label": label, "abstain": False}
        result = disagreement_rate({
            "same": [row("billing"), row("billing")],
            "different": [row("billing"), row("technical")],
            "single": [row("billing")],
        })
        self.assertEqual(result["sample_size"], 2)
        self.assertEqual(result["value"], 0.5)

    def test_metrics_require_reviewed_ground_truth_and_minimum_sample(self):
        few = [
            {
                "status": "success",
                "predicted_label": "billing",
                "expected_label": "billing",
                "case_review_status": "approved",
                "case_source_type": "manual",
                "confidence": 0.9,
                "latency_ms": 10,
            }
            for _ in range(4)
        ]
        few.append({**few[0], "case_review_status": "needs_review", "predicted_label": "wrong"})
        metrics = calculate_metrics(few, ["billing", "technical"])
        self.assertEqual(metrics["accuracy"]["sample_size"], 4)
        self.assertEqual(metrics["accuracy"]["status"], "insufficient_data")
        self.assertIsNone(metrics["accuracy"]["value"])
        self.assertEqual(metrics["brier_score"]["status"], "insufficient_data")
        self.assertEqual(metrics["edge_case_errors"]["manual"]["sample_size"], 4)
        self.assertEqual(metrics["api_errors"], 0)
        self.assertEqual(metrics["ece"]["status"], "insufficient_data")

    def test_abstentions_count_as_incorrect_but_are_excluded_from_calibration(self):
        metrics = calculate_metrics(
            [{
                "status": "success",
                "predicted_label": None,
                "expected_label": "billing",
                "case_review_status": "approved",
                "case_source_type": "ambiguous",
                "confidence": 0.1,
                "abstain": True,
            }],
            ["billing", "technical"],
        )
        self.assertEqual(metrics["confusion_matrix"]["billing"]["abstain"], 1)
        self.assertEqual(metrics["accuracy"]["sample_size"], 1)
        self.assertEqual(metrics["brier_score"]["sample_size"], 0)


if __name__ == "__main__":
    unittest.main()
