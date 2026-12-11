"""Integer-based binary floating-point rounding, conversion and addition."""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class BinaryFormat:
    exponent_bits: int
    fraction_bits: int

    @property
    def bias(self):
        return (1 << (self.exponent_bits - 1)) - 1

    @property
    def emin(self):
        return 1 - self.bias

    @property
    def emax(self):
        return self.bias

    @property
    def sign_mask(self):
        return 1 << (self.exponent_bits + self.fraction_bits)

    @property
    def infinity(self):
        return self.sign_mask - (1 << self.fraction_bits)

    @property
    def nan(self):
        return self.infinity | (1 << (self.fraction_bits - 1))

    def kind(self, word):
        magnitude = word & (self.sign_mask - 1)
        if magnitude == 0:
            return "zero"
        if magnitude < (1 << self.fraction_bits):
            return "subnormal"
        if magnitude < self.infinity:
            return "normal"
        return "infinity" if magnitude == self.infinity else "nan"

    def hex_word(self, word):
        digits = (self.exponent_bits + self.fraction_bits + 4) // 4
        return f"0x{word:0{digits}x}"

    def finite_parts(self, word):
        """Return a signed integer coefficient and a power-of-two exponent."""
        magnitude = word & (self.sign_mask - 1)
        exponent, coefficient = divmod(magnitude, 1 << self.fraction_bits)
        if exponent:
            coefficient |= 1 << self.fraction_bits
        power = max(1, exponent) - self.bias - self.fraction_bits
        return (-coefficient if word & self.sign_mask else coefficient), power


FORMATS = {
    "FP16": BinaryFormat(5, 10),
    "BF16": BinaryFormat(8, 7),
    "FP32": BinaryFormat(8, 23),
    "FP64": BinaryFormat(11, 52),
}


def _round_ratio(numerator, denominator, fmt, *, negative_zero=False):
    if not numerator:
        return fmt.sign_mask if negative_zero else 0
    sign = fmt.sign_mask if numerator < 0 else 0
    numerator = abs(numerator)

    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        below_power = numerator < (denominator << exponent)
    else:
        below_power = (numerator << -exponent) < denominator
    exponent -= below_power
    if exponent > fmt.emax:
        return sign | fmt.infinity

    normal_bit = 1 << fmt.fraction_bits
    exponent = max(exponent, fmt.emin)
    shift = fmt.fraction_bits - exponent
    if shift >= 0:
        numerator <<= shift
    else:
        denominator <<= -shift
    mantissa, remainder = divmod(numerator, denominator)
    twice_remainder = 2 * remainder
    if twice_remainder > denominator or (twice_remainder == denominator and mantissa & 1):
        mantissa += 1
    if mantissa < normal_bit:
        return sign | mantissa
    if mantissa == 2 * normal_bit:
        mantissa = normal_bit
        exponent += 1
    if exponent > fmt.emax:
        return sign | fmt.infinity
    return sign | ((exponent + fmt.bias) << fmt.fraction_bits) | (mantissa - normal_bit)


def round_fraction(value: Fraction, fmt: BinaryFormat, *, negative_zero=False):
    return _round_ratio(value.numerator, value.denominator, fmt, negative_zero=negative_zero)


def _round_dyadic(coefficient, power, fmt, *, negative_zero=False):
    if power >= 0:
        return _round_ratio(coefficient << power, 1, fmt, negative_zero=negative_zero)
    return _round_ratio(coefficient, 1 << -power, fmt, negative_zero=negative_zero)


def convert(word, source, destination):
    kind = source.kind(word)
    if kind == "nan":
        return destination.nan
    negative = bool(word & source.sign_mask)
    if kind == "infinity":
        return destination.infinity | (destination.sign_mask if negative else 0)
    coefficient, power = source.finite_parts(word)
    return _round_dyadic(coefficient, power, destination, negative_zero=negative)


def add(left, right, fmt):
    left_kind, right_kind = fmt.kind(left), fmt.kind(right)
    if "nan" in (left_kind, right_kind):
        return fmt.nan
    if left_kind == right_kind == "infinity":
        return left if left == right else fmt.nan
    if left_kind == "infinity":
        return left
    if right_kind == "infinity":
        return right

    left_coefficient, left_power = fmt.finite_parts(left)
    right_coefficient, right_power = fmt.finite_parts(right)
    power = min(left_power, right_power)
    coefficient = ((left_coefficient << (left_power - power))
                   + (right_coefficient << (right_power - power)))
    return _round_dyadic(coefficient, power, fmt,
                         negative_zero=left == right == fmt.sign_mask)
