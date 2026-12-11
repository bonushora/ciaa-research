"""Run deterministic accumulation experiments and print canonical JSON."""

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from . import bounds
from .binary import FORMATS, add, convert, round_fraction
from .oracle import decode_finite, exact_prefix_sums


def decode(word, fmt):
    return decode_finite(word, fmt.exponent_bits, fmt.fraction_bits)


def quantize(token, reference, fmt):
    if reference is not None:
        return round_fraction(reference, fmt, negative_zero=token.startswith("-"))
    return {"inf": fmt.infinity, "-inf": fmt.sign_mask | fmt.infinity, "nan": fmt.nan}[token]


def evaluate(inputs, model):
    input_fmt, acc_fmt, output_fmt = (
        FORMATS[model[key]] for key in ("input", "accumulator", "output")
    )
    order = range(len(inputs))
    if model["order"] == "reverse":
        order = reversed(order)
    elif model["order"] != "forward":
        raise ValueError("order must be forward or reverse")

    records = []
    for index in order:
        token = inputs[index].strip()
        source = None if token in ("inf", "-inf", "nan") else Fraction(token)
        input_word = quantize(token, source, input_fmt)
        operand_word = convert(input_word, input_fmt, acc_fmt)
        records.append((index, source, input_word, operand_word))

    exact_inputs = [decode(row[2], input_fmt) for row in records]
    exact_operands = [decode(row[3], acc_fmt) for row in records]
    sources = exact_prefix_sums(row[1] for row in records)
    quantized = exact_prefix_sums(exact_inputs)
    operands = exact_prefix_sums(exact_operands)
    absolute_operands = exact_prefix_sums(
        None if operand is None else abs(operand) for operand in exact_operands
    )

    acc_word = 0
    last_acc_exact = Fraction(0)
    exclusion = None
    input_limit = cast_limit = bounds.Bound(Fraction(0))
    prefixes = []
    for size, (raw, inp, operand_sum, sum_abs) in enumerate(
        zip(sources, quantized, operands, absolute_operands)
    ):
        term = None
        step_exclusion = None
        if size:
            index, source, input_word, operand_word = records[size - 1]
            input_value = exact_inputs[size - 1]
            operand_value = exact_operands[size - 1]
            input_limit = bounds.add_bounds(input_limit, bounds.conversion_bound(source, input_fmt))
            cast_limit = bounds.add_bounds(cast_limit, bounds.conversion_bound(input_value, acc_fmt))
            if size == 1:
                acc_word = operand_word
            else:
                step_exclusion = bounds.addition_exclusion(last_acc_exact, operand_value, acc_fmt)
                exclusion = exclusion or step_exclusion
                acc_word = add(acc_word, operand_word, acc_fmt)
            term = {
                "source_index": index,
                "input_bits": input_fmt.hex_word(input_word),
                "input_kind": input_fmt.kind(input_word),
                "input_exact": input_value,
                "operand_bits": acc_fmt.hex_word(operand_word),
                "operand_kind": acc_fmt.kind(operand_word),
                "operand_exact": operand_value,
            }

        acc_exact = decode(acc_word, acc_fmt)
        last_acc_exact = acc_exact
        output_word = convert(acc_word, acc_fmt, output_fmt)
        output_exact = decode(output_word, output_fmt)
        additions = max(0, size - 1)
        acc_limit = bounds.accumulation_bound(additions, sum_abs, acc_fmt, exclusion)
        model_limit = bounds.output_model_bound(operand_sum, acc_limit, output_fmt)
        input_error = bounds.verify_error(raw, inp, input_limit)
        cast_error = bounds.verify_error(inp, operand_sum, cast_limit)
        model_at_input_limit = bounds.extend_bound(model_limit, cast_error["signed_error"])
        total_limit = bounds.extend_bound(model_at_input_limit, input_error["signed_error"])
        prefixes.append({
            "size": size,
            "additions": additions,
            "term": term,
            "accumulator_bits": acc_fmt.hex_word(acc_word),
            "accumulator_kind": acc_fmt.kind(acc_word),
            "output_bits": output_fmt.hex_word(output_word),
            "output_kind": output_fmt.kind(output_word),
            "sum_abs_operands": sum_abs,
            "addition_exclusion": step_exclusion,
            "errors": {
                "input_quantization": input_error,
                "operand_conversion": cast_error,
                "accumulation": bounds.verify_error(operand_sum, acc_exact, acc_limit),
                "output_conversion": bounds.verify_error(
                    acc_exact, output_exact, bounds.conversion_bound(acc_exact, output_fmt)
                ),
                "output_vs_exact_operands": bounds.verify_error(operand_sum, output_exact, model_limit),
                "output_vs_exact_input": bounds.verify_error(inp, output_exact, model_at_input_limit),
                "total": bounds.verify_error(raw, output_exact, total_limit),
            },
        })
    return {"model": model, "prefixes": prefixes}


def compare_models(first, second):
    """Test the first model's final output against the second model's envelope."""
    for key in ("input", "output", "order"):
        if first["model"][key] != second["model"][key]:
            raise ValueError("comparison requires matching input/output formats and order")
    first_words = [row["term"]["input_bits"] for row in first["prefixes"][1:]]
    second_words = [row["term"]["input_bits"] for row in second["prefixes"][1:]]
    if first_words != second_words:
        raise ValueError("comparison requires identical ordered quantized inputs")
    observed = first["prefixes"][-1]["errors"]["output_vs_exact_input"]
    target = second["prefixes"][-1]["errors"]["output_vs_exact_input"]
    bound = bounds.Bound(target["bound"], target["inapplicable_reason"])
    return bounds.verify_error(target["reference"], observed["observed"], bound)


def experiments(vector_bytes):
    data = json.loads(vector_bytes)
    cases = []
    for case in data["cases"]:
        models = {
            name: evaluate(case["inputs"], data["models"][name])
            for name in case["models"]
        }
        comparisons = [
            {"observed_model": first, "bound_model": second,
             "verdict": compare_models(models[first], models[second])}
            for first, second in case.get("comparisons", [])
        ]
        cases.append({"id": case["id"], "inputs": case["inputs"],
                      "models": models, "comparisons": comparisons})
    return {
        "schema_version": "1.0",
        "vectors_sha256": hashlib.sha256(vector_bytes).hexdigest(),
        "provenance": data["provenance"],
        "rounding": "nearest_ties_to_even",
        "initialization": "first operand, or positive zero for the empty prefix",
        "fractions": "reduced numerator/denominator strings or integers as strings",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path, help="JSON fixture with decimal or rational source strings")
    args = parser.parse_args()
    print(json.dumps(experiments(args.vectors.read_bytes()), default=str, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
