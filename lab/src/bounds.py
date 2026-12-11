"""Exact bounds and their domain checks for sequential round-to-nearest sums."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Bound:
    value: Fraction | None
    reason: str | None = None


def unit_roundoff(fmt):
    return Fraction(1, 2 ** (fmt.fraction_bits + 1))


def min_normal(fmt):
    return Fraction(2) ** fmt.emin


def half_min_subnormal(fmt):
    return Fraction(2) ** (fmt.emin - fmt.fraction_bits - 1)


def max_finite(fmt):
    return (2 - Fraction(1, 2 ** fmt.fraction_bits)) * Fraction(2) ** fmt.emax


def gamma(additions, u):
    if additions < 0 or u <= 0:
        raise ValueError("gamma requires nonnegative additions and positive unit roundoff")
    mu = additions * u
    return mu / (1 - mu) if mu < 1 else None


def addition_exclusion(left, right, fmt):
    if left is None or right is None:
        return "NONFINITE_ADDITION_OPERAND"
    magnitude = abs(left + right)
    if magnitude > max_finite(fmt):
        return "EXACT_ADDITION_OUTSIDE_FINITE_RANGE"
    if 0 < magnitude < min_normal(fmt):
        return "TINY_EXACT_ADDITION"
    return None


def accumulation_bound(additions, sum_abs, fmt, exclusion=None):
    if sum_abs is None:
        return Bound(None, "NONFINITE_ACCUMULATOR_INPUT")
    if exclusion:
        return Bound(None, exclusion)
    factor = gamma(additions, unit_roundoff(fmt))
    if factor is None:
        return Bound(None, "M_U_NOT_LESS_THAN_ONE")
    return Bound(factor * sum_abs)


def conversion_bound(reference, fmt):
    if reference is None:
        return Bound(None, "NONFINITE_CONVERSION_INPUT")
    magnitude = abs(reference)
    if magnitude > max_finite(fmt):
        return Bound(None, "CONVERSION_INPUT_OUTSIDE_FINITE_RANGE")
    if not magnitude:
        return Bound(Fraction(0))
    if magnitude < min_normal(fmt):
        return Bound(half_min_subnormal(fmt))
    return Bound(unit_roundoff(fmt) * magnitude)


def output_model_bound(reference, accumulation, fmt):
    """Bound output error against the exact sum of accumulator operands."""
    if accumulation.value is None:
        return accumulation
    envelope = abs(reference) + accumulation.value
    if envelope > max_finite(fmt):
        return Bound(None, "ACCUMULATOR_ENVELOPE_OUTSIDE_OUTPUT_FINITE_RANGE")
    if not envelope:
        return Bound(Fraction(0))
    conversion = max(unit_roundoff(fmt) * envelope, half_min_subnormal(fmt))
    return Bound(accumulation.value + conversion)


def extend_bound(bound, observed_offset):
    """Transfer a bound to a different exact reference by triangle inequality."""
    if bound.value is None:
        return bound
    if observed_offset is None:
        return Bound(None, "UNDEFINED_REFERENCE_OFFSET")
    return Bound(bound.value + abs(observed_offset))


def add_bounds(left, right):
    if left.value is None:
        return left
    if right.value is None:
        return right
    return Bound(left.value + right.value)


def verify_error(reference, observed, bound):
    delta = None if reference is None or observed is None else observed - reference
    absolute = None if delta is None else abs(delta)
    relative = None if delta is None or not reference else absolute / abs(reference)
    ratio = None if delta is None or not bound.value else absolute / bound.value
    if bound.value is None:
        status = "INAPPLICABLE"
    elif absolute is None:
        status = "UNDEFINED_ERROR"
    else:
        status = "WITHIN_BOUND" if absolute <= bound.value else "OUTSIDE_BOUND"
    return {
        "reference": reference, "observed": observed, "signed_error": delta,
        "absolute_error": absolute, "relative_error": relative, "bound": bound.value,
        "error_to_bound": ratio, "status": status, "inapplicable_reason": bound.reason,
    }
