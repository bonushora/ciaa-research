"""Exact reference calculations. This module has no simulator dependency."""

from fractions import Fraction


def exact_sum(values):
    return sum(values, Fraction(0))


def exact_prefix_sums(values):
    """Include the empty prefix. A nonfinite term makes its suffix undefined."""
    total = Fraction(0)
    yield total
    for value in values:
        total = None if total is None or value is None else total + value
        yield total


def decode_finite(word, exponent_bits, fraction_bits):
    """Decode a binary interchange word as a rational, or None if nonfinite."""
    sign_place = 2 ** (exponent_bits + fraction_bits)
    if not 0 <= word < 2 * sign_place:
        raise ValueError("word does not fit the binary format")
    sign, magnitude = divmod(word, sign_place)
    place = 2 ** fraction_bits
    exponent, mantissa = divmod(magnitude, place)
    if exponent == 2 ** exponent_bits - 1:
        return None
    bias = 2 ** (exponent_bits - 1) - 1
    if exponent == 0:
        value = Fraction(mantissa, place) * Fraction(2) ** (1 - bias)
    else:
        value = (1 + Fraction(mantissa, place)) * Fraction(2) ** (exponent - bias)
    return -value if sign else value
