import hashlib
import unittest
from fractions import Fraction
from itertools import product
from pathlib import Path

from src import bounds
from src.binary import FORMATS
from src.lab import compare_models, evaluate, experiments


FP16 = FORMATS["FP16"]
FP32 = FORMATS["FP32"]
VECTORS = Path(__file__).resolve().parents[1] / "evidence" / "vectors.json"


def model(input_fmt, accumulator, output_fmt, order="forward"):
    return {"input": input_fmt, "accumulator": accumulator, "output": output_fmt, "order": order}


class BoundTests(unittest.TestCase):
    def test_units_of_roundoff(self):
        for name, precision in {"BF16": 8, "FP16": 11, "FP32": 24, "FP64": 53}.items():
            self.assertEqual(bounds.unit_roundoff(FORMATS[name]), Fraction(1, 2**precision))

    def test_exact_gamma_values(self):
        self.assertEqual(bounds.gamma(0, Fraction(1, 2048)), 0)
        self.assertEqual(bounds.gamma(15, Fraction(1, 2048)), Fraction(15, 2033))
        self.assertEqual(bounds.gamma(255, Fraction(1, 256)), 255)

    def test_gamma_denominator_and_invalid_arguments(self):
        self.assertIsNone(bounds.gamma(256, Fraction(1, 256)))
        self.assertIsNone(bounds.gamma(257, Fraction(1, 256)))
        with self.assertRaises(ValueError):
            bounds.gamma(-1, Fraction(1, 256))
        with self.assertRaises(ValueError):
            bounds.gamma(1, Fraction(0))
        self.assertEqual(bounds.accumulation_bound(256, Fraction(1), FORMATS["BF16"]).reason,
                         "M_U_NOT_LESS_THAN_ONE")

    def test_addition_guard_range_nonfinite_and_zero(self):
        self.assertIsNone(bounds.addition_exclusion(Fraction(1), Fraction(-1), FP16))
        self.assertIsNone(bounds.addition_exclusion(Fraction(65504), Fraction(0), FP16))
        self.assertEqual(bounds.addition_exclusion(Fraction(65504), Fraction(1), FP16),
                         "EXACT_ADDITION_OUTSIDE_FINITE_RANGE")
        self.assertEqual(bounds.addition_exclusion(None, Fraction(1), FP16),
                         "NONFINITE_ADDITION_OPERAND")
        tiny = Fraction(1, 2**24)
        self.assertEqual(bounds.addition_exclusion(tiny, tiny, FP16), "TINY_EXACT_ADDITION")
        self.assertIsNone(bounds.addition_exclusion(Fraction(1, 2**14) - tiny, tiny, FP16))

    def test_conversion_bound_normal_gradual_subnormal_and_exclusions(self):
        self.assertEqual(bounds.conversion_bound(Fraction(1), FP16).value, Fraction(1, 2048))
        self.assertEqual(bounds.conversion_bound(Fraction(1, 2**25), FP16).value, Fraction(1, 2**25))
        self.assertEqual(bounds.conversion_bound(Fraction(0), FP16).value, 0)
        self.assertEqual(bounds.conversion_bound(Fraction(65505), FP16).reason,
                         "CONVERSION_INPUT_OUTSIDE_FINITE_RANGE")
        self.assertEqual(bounds.conversion_bound(None, FP16).reason, "NONFINITE_CONVERSION_INPUT")

    def test_composed_bound_envelope_and_zero(self):
        self.assertEqual(bounds.output_model_bound(Fraction(0), bounds.Bound(Fraction(0)), FP16).value, 0)
        self.assertEqual(bounds.output_model_bound(Fraction(1), bounds.Bound(Fraction(1)), FP16).value,
                         1 + Fraction(1, 1024))
        self.assertEqual(bounds.output_model_bound(Fraction(1, 2**30), bounds.Bound(Fraction(0)), FP16).value,
                         Fraction(1, 2**25))
        self.assertEqual(bounds.output_model_bound(Fraction(65504), bounds.Bound(Fraction(1)), FP16).reason,
                         "ACCUMULATOR_ENVELOPE_OUTSIDE_OUTPUT_FINITE_RANGE")

    def test_verifier_accepts_interior_and_boundary(self):
        limit = bounds.Bound(Fraction(1, 8))
        for observed, ratio in ((Fraction(17, 16), Fraction(1, 2)), (Fraction(7, 8), Fraction(1))):
            result = bounds.verify_error(Fraction(1), observed, limit)
            self.assertEqual(result["status"], "WITHIN_BOUND")
            self.assertEqual(result["error_to_bound"], ratio)

    def test_verifier_rejects_mutated_candidate(self):
        limit = bounds.accumulation_bound(2, Fraction(2), FP32)
        result = bounds.verify_error(Fraction(1), Fraction(1001, 1000), limit)
        self.assertEqual(result["status"], "OUTSIDE_BOUND")
        self.assertGreater(result["error_to_bound"], 1)

    def test_undefined_relative_or_ratio_and_nonfinite_result(self):
        self.assertIsNone(bounds.verify_error(Fraction(0), Fraction(1), bounds.Bound(Fraction(1)))["relative_error"])
        self.assertIsNone(bounds.verify_error(Fraction(1), Fraction(2), bounds.Bound(Fraction(0)))["error_to_bound"])
        self.assertEqual(bounds.verify_error(Fraction(1), Fraction(2), bounds.Bound(Fraction(0)))["status"],
                         "OUTSIDE_BOUND")
        self.assertEqual(bounds.verify_error(Fraction(0), None, bounds.Bound(Fraction(1)))["status"],
                         "UNDEFINED_ERROR")
        self.assertEqual(bounds.verify_error(Fraction(1), Fraction(100), bounds.Bound(None, "TEST"))["status"],
                         "INAPPLICABLE")


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vector_bytes = VECTORS.read_bytes()
        cls.evidence = experiments(cls.vector_bytes)
        cls.cases = {case["id"]: case for case in cls.evidence["cases"]}

    def test_fixture_provenance_and_digest(self):
        self.assertEqual(self.evidence["provenance"]["kind"], "SYNTHETIC")
        self.assertEqual(self.evidence["vectors_sha256"], hashlib.sha256(self.vector_bytes).hexdigest())

    def test_all_precision_combinations_with_both_orders(self):
        for input_fmt, acc_fmt, output_fmt in product(FORMATS, repeat=3):
            for order in ("forward", "reverse"):
                configuration = model(input_fmt, acc_fmt, output_fmt, order)
                with self.subTest(configuration=configuration):
                    result = evaluate(["1/10", "7/12", "-1/4"], configuration)
                    for prefix in result["prefixes"]:
                        errors = prefix["errors"]
                        stages = ["input_quantization", "operand_conversion", "accumulation", "output_conversion"]
                        self.assertEqual(sum(errors[stage]["signed_error"] for stage in stages),
                                         errors["total"]["signed_error"])
                        self.assertTrue(all(metric["status"] == "WITHIN_BOUND" for metric in errors.values()))

    def test_order_and_accumulator_width_observably_differ(self):
        case = self.cases["tie_and_cancellation"]
        for name, expected in (("fp16", 0), ("fp16_reverse", Fraction(1, 2048)),
                               ("fp16_wide", Fraction(1, 2048)), ("fp16_wide_reverse", Fraction(1, 2048))):
            prefix = case["models"][name]["prefixes"][-1]
            self.assertEqual(prefix["additions"], 2)
            self.assertEqual(prefix["errors"]["total"]["observed"], expected)
        self.assertEqual([row["verdict"]["status"] for row in case["comparisons"]],
                         ["OUTSIDE_BOUND", "WITHIN_BOUND"])

    def test_comparison_rejects_different_input_words_or_orders(self):
        inputs = ["1", "2"]
        narrow = evaluate(inputs, model("FP16", "FP16", "FP16"))
        wide_other = evaluate(["2", "1"], model("FP16", "FP32", "FP16"))
        wide_reverse = evaluate(inputs, model("FP16", "FP32", "FP16", "reverse"))
        with self.assertRaisesRegex(ValueError, "quantized inputs"):
            compare_models(narrow, wide_other)
        with self.assertRaisesRegex(ValueError, "formats and order"):
            compare_models(narrow, wide_reverse)

    def test_input_accumulator_and_output_errors_are_separate(self):
        prefix = self.cases["input_quantization_and_operand_conversion"]["models"]["fp32_narrow_acc"]["prefixes"][-1]
        errors = prefix["errors"]
        self.assertNotEqual(errors["input_quantization"]["signed_error"], 0)
        self.assertNotEqual(errors["operand_conversion"]["signed_error"], 0)
        self.assertEqual(errors["output_conversion"]["signed_error"], 0)
        prefix = evaluate(["1", "1/2048"], model("FP32", "FP32", "FP16"))["prefixes"][-1]
        self.assertEqual(prefix["errors"]["accumulation"]["signed_error"], 0)
        self.assertEqual(prefix["errors"]["output_conversion"]["signed_error"], Fraction(-1, 2048))

    def test_subnormal_addition_bound_is_excluded_but_value_is_exact(self):
        prefix = self.cases["subnormal_additions"]["models"]["fp16"]["prefixes"][2]
        self.assertEqual(prefix["accumulator_kind"], "subnormal")
        self.assertEqual(prefix["errors"]["accumulation"]["signed_error"], 0)
        self.assertEqual(prefix["errors"]["accumulation"]["inapplicable_reason"], "TINY_EXACT_ADDITION")

    def test_gamma_guard_does_not_disable_simulation(self):
        prefix = evaluate(["1"] * 257, model("BF16", "BF16", "BF16"))["prefixes"][-1]
        self.assertEqual(prefix["errors"]["accumulation"]["inapplicable_reason"], "M_U_NOT_LESS_THAN_ONE")
        self.assertEqual(prefix["errors"]["accumulation"]["observed"], 256)
        self.assertEqual(prefix["errors"]["accumulation"]["signed_error"], -1)

    def test_input_overflow_nonfinite_suffix_and_finite_raw_reference(self):
        prefixes = self.cases["bf16_and_fp32_input_overflow"]["models"]["bf16"]["prefixes"]
        self.assertEqual(prefixes[1]["term"]["input_kind"], "infinity")
        self.assertEqual(prefixes[2]["accumulator_kind"], "nan")
        self.assertEqual(prefixes[-1]["errors"]["total"]["reference"], 1)
        self.assertIsNone(prefixes[-1]["errors"]["total"]["observed"])

    def test_output_overflow_does_not_change_next_accumulation(self):
        prefixes = self.cases["accumulator_and_output_overflow"]["models"]["fp16_wide"]["prefixes"]
        self.assertEqual(prefixes[2]["accumulator_kind"], "normal")
        self.assertEqual(prefixes[2]["output_kind"], "infinity")
        self.assertEqual(prefixes[2]["errors"]["accumulation"]["status"], "WITHIN_BOUND")
        self.assertEqual(prefixes[2]["errors"]["output_conversion"]["status"], "INAPPLICABLE")
        self.assertEqual(prefixes[3]["errors"]["total"]["observed"], 16)

    def test_overflowing_accumulator_excludes_future_prefix_bounds(self):
        prefixes = self.cases["accumulator_and_output_overflow"]["models"]["fp16"]["prefixes"]
        self.assertEqual(prefixes[2]["accumulator_kind"], "infinity")
        self.assertEqual(prefixes[3]["accumulator_kind"], "infinity")
        self.assertEqual(prefixes[3]["errors"]["accumulation"]["inapplicable_reason"],
                         "EXACT_ADDITION_OUTSIDE_FINITE_RANGE")

    def test_empty_and_signed_zero_prefix_words(self):
        for name in ("fp16", "bf16", "fp32", "fp64"):
            prefixes = self.cases["signed_zeros"]["models"][name]["prefixes"]
            fmt = FORMATS[name.upper()]
            self.assertEqual([p["output_bits"] for p in prefixes],
                             [fmt.hex_word(word) for word in [0, fmt.sign_mask, fmt.sign_mask, 0]])
            empty = self.cases["empty_sum"]["models"][name]["prefixes"]
            self.assertEqual(len(empty), 1)
            self.assertEqual(empty[0]["errors"]["total"]["observed"], 0)
            self.assertEqual(empty[0]["additions"], 0)
        singleton = evaluate([" -0 "], model("FP16", "FP32", "FP64"))["prefixes"][-1]
        self.assertEqual(singleton["output_bits"], "0x8000000000000000")

    def test_fixture_has_no_bound_violations_within_declared_model(self):
        for case in self.cases.values():
            for name, result in case["models"].items():
                for prefix in result["prefixes"]:
                    for metric in prefix["errors"].values():
                        self.assertIn(metric["status"], ("WITHIN_BOUND", "INAPPLICABLE"),
                                      (case["id"], name, prefix["size"], metric))
