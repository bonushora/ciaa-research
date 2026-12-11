import random
import struct
import unittest
from fractions import Fraction

from src.binary import FORMATS, add, convert, round_fraction
from src.oracle import decode_finite, exact_prefix_sums, exact_sum


LAYOUTS = {
    "FP16": (5, 10, 0x3C00, 0x7C00, 0x7E00),
    "BF16": (8, 7, 0x3F80, 0x7F80, 0x7FC0),
    "FP32": (8, 23, 0x3F800000, 0x7F800000, 0x7FC00000),
    "FP64": (11, 52, 0x3FF0000000000000, 0x7FF0000000000000, 0x7FF8000000000000),
}


def power_of_two(exponent):
    return Fraction(2) ** exponent


def nearest_by_search(value, layout):
    """Independent nearest-neighbor search on exact representable values."""
    exponent_bits, fraction_bits, _, infinity, _ = layout
    sign = (1 << (exponent_bits + fraction_bits)) if value < 0 else 0
    value = abs(value)

    left, right = 0, infinity - 1
    while left < right:
        middle = (left + right + 1) // 2
        if decode_finite(middle, exponent_bits, fraction_bits) <= value:
            left = middle
        else:
            right = middle - 1
    lower = decode_finite(left, exponent_bits, fraction_bits)
    upper_word = left + 1
    if upper_word == infinity:
        upper = power_of_two(1 << (exponent_bits - 1))
    else:
        upper = decode_finite(upper_word, exponent_bits, fraction_bits)
    lower_distance = value - lower
    upper_distance = upper - value
    if lower_distance < upper_distance or (lower_distance == upper_distance and left % 2 == 0):
        return sign | left
    return sign | upper_word


class ExactReferenceTests(unittest.TestCase):
    def test_exact_sum_known_fraction(self):
        terms = [Fraction(1, 3), Fraction(1, 6), Fraction(-1, 7)]
        self.assertEqual(exact_sum(terms), Fraction(5, 14))
        self.assertEqual(exact_sum([]), Fraction(0))

    def test_exact_prefixes_and_cancellation(self):
        terms = [Fraction(10**100), Fraction(1, 3), Fraction(-10**100)]
        self.assertEqual(list(exact_prefix_sums(terms)),
                         [0, 10**100, 10**100 + Fraction(1, 3), Fraction(1, 3)])

    def test_nonfinite_reference_suffix_is_undefined(self):
        self.assertEqual(list(exact_prefix_sums([Fraction(2), None, Fraction(3)])),
                         [0, 2, None, None])

    def test_binary16_known_reference_words(self):
        words = {
            0x0000: 0, 0x8000: 0, 0x0001: Fraction(1, 16777216),
            0x03FF: Fraction(1023, 16777216), 0x0400: Fraction(1, 16384),
            0xBC00: -1, 0x3555: Fraction(1365, 4096), 0x7BFF: 65504,
            0x7C00: None, 0xFC00: None, 0x7E00: None,
        }
        for word, expected in words.items():
            with self.subTest(word=hex(word)):
                self.assertEqual(decode_finite(word, 5, 10), expected)

    def test_known_words_other_formats(self):
        self.assertEqual(decode_finite(0x3F81, 8, 7), Fraction(129, 128))
        self.assertEqual(decode_finite(0x00800000, 8, 23), power_of_two(-126))
        self.assertEqual(decode_finite(0x3F800001, 8, 23), 1 + power_of_two(-23))
        self.assertEqual(decode_finite(0x0000000000000001, 11, 52), power_of_two(-1074))
        self.assertEqual(decode_finite(0xBFF0000000000001, 11, 52), -1 - power_of_two(-52))

    def test_rejects_words_outside_format(self):
        for word in (-1, 1 << 16):
            with self.assertRaises(ValueError):
                decode_finite(word, 5, 10)


class BinaryTests(unittest.TestCase):
    def test_layout_and_hex_words(self):
        for name, (e, f, one, infinity, nan) in LAYOUTS.items():
            fmt = FORMATS[name]
            with self.subTest(name=name):
                self.assertEqual((fmt.exponent_bits, fmt.fraction_bits), (e, f))
                self.assertEqual(round_fraction(Fraction(1), fmt), one)
                self.assertEqual((fmt.infinity, fmt.nan), (infinity, nan))
                self.assertEqual(len(fmt.hex_word(one)), 2 + (1 + e + f) // 4)

    def test_midpoints_even_lower_and_even_upper(self):
        for name, (_, f, one, _, _) in LAYOUTS.items():
            fmt = FORMATS[name]
            unit = power_of_two(-f - 1)
            with self.subTest(name=name):
                self.assertEqual(round_fraction(1 + unit, fmt), one)
                self.assertEqual(round_fraction(1 + 3 * unit, fmt), one + 2)
                self.assertEqual(round_fraction(-1 - unit, fmt), fmt.sign_mask | one)
                self.assertEqual(round_fraction(1 + unit + power_of_two(-120), fmt), one + 1)

    def test_subnormal_ties_and_normal_boundary(self):
        for name, (e, f, _, _, _) in LAYOUTS.items():
            fmt = FORMATS[name]
            spacing = power_of_two(2 - (1 << (e - 1)) - f)
            with self.subTest(name=name):
                self.assertEqual(round_fraction(spacing / 2, fmt), 0)
                self.assertEqual(round_fraction(-spacing / 2, fmt), fmt.sign_mask)
                self.assertEqual(round_fraction(3 * spacing / 2, fmt), 2)
                self.assertEqual(round_fraction(spacing, fmt), 1)
                self.assertEqual(round_fraction(((1 << f) - Fraction(1, 2)) * spacing, fmt), 1 << f)
                self.assertEqual(add(1, 1, fmt), 2)
                self.assertEqual(add(1 << f, fmt.sign_mask | 1, fmt), (1 << f) - 1)

    def test_overflow_midpoint_and_sides(self):
        for name, (e, f, _, infinity, _) in LAYOUTS.items():
            fmt = FORMATS[name]
            emax = (1 << (e - 1)) - 1
            last = decode_finite(infinity - 1, e, f)
            spacing = power_of_two(emax - f)
            with self.subTest(name=name):
                self.assertEqual(round_fraction(last + spacing / 4, fmt), infinity - 1)
                self.assertEqual(round_fraction(last + spacing / 2, fmt), infinity)
                self.assertEqual(round_fraction(-last - spacing / 2, fmt), fmt.sign_mask | infinity)
                self.assertEqual(add(infinity - 1, infinity - 1, fmt), infinity)

    def test_signed_zero_and_exact_cancellation(self):
        for name, (_, _, one, _, _) in LAYOUTS.items():
            fmt = FORMATS[name]
            negative_zero = fmt.sign_mask
            with self.subTest(name=name):
                self.assertEqual(add(negative_zero, negative_zero, fmt), negative_zero)
                self.assertEqual(add(0, negative_zero, fmt), 0)
                self.assertEqual(add(one, fmt.sign_mask | one, fmt), 0)
                self.assertEqual(round_fraction(Fraction(0), fmt, negative_zero=True), negative_zero)

    def test_nonfinite_addition_and_conversion(self):
        for name, (_, _, one, infinity, nan) in LAYOUTS.items():
            fmt = FORMATS[name]
            negative_inf = fmt.sign_mask | infinity
            with self.subTest(name=name):
                self.assertEqual(add(infinity, negative_inf, fmt), nan)
                self.assertEqual(add(infinity, infinity, fmt), infinity)
                self.assertEqual(add(negative_inf, negative_inf, fmt), negative_inf)
                self.assertEqual(add(one, negative_inf, fmt), negative_inf)
                self.assertEqual(add(nan, one, fmt), nan)
                self.assertEqual(convert(fmt.sign_mask | nan | 1, fmt, FORMATS["FP16"]), 0x7E00)
                self.assertEqual(convert(negative_inf, fmt, FORMATS["BF16"]), 0xFF80)
                self.assertEqual(convert(fmt.sign_mask, fmt, FORMATS["FP64"]), 0x8000000000000000)

    def test_exhaustive_finite_fp16_and_bf16_words(self):
        for name in ("FP16", "BF16"):
            fmt = FORMATS[name]
            e, f, _, infinity, _ = LAYOUTS[name]
            for magnitude in range(infinity):
                for sign in (0, 0x8000):
                    word = sign | magnitude
                    value = decode_finite(word, e, f)
                    self.assertEqual(round_fraction(value, fmt, negative_zero=bool(sign)), word, hex(word))
                    self.assertEqual(convert(word, fmt, fmt), word, hex(word))

    def test_exact_nearest_neighbor_rounding_all_formats(self):
        rng = random.Random(101)
        for name, layout in LAYOUTS.items():
            e, f, _, _, _ = layout
            for _ in range(128):
                exponent = rng.randrange(-(1 << (e - 1)) - f - 8, (1 << (e - 1)) + 8)
                value = Fraction(rng.randrange(-9999, 10000), rng.randrange(1, 10000)) * power_of_two(exponent)
                self.assertEqual(round_fraction(value, FORMATS[name]), nearest_by_search(value, layout),
                                 (name, value))

    def test_exact_nearest_neighbor_addition_all_formats(self):
        rng = random.Random(102)
        for name, layout in LAYOUTS.items():
            e, f, _, infinity, _ = layout
            fmt = FORMATS[name]
            for _ in range(128):
                a = rng.randrange(1, infinity) | rng.choice((0, fmt.sign_mask))
                b = rng.randrange(1, infinity) | rng.choice((0, fmt.sign_mask))
                value = decode_finite(a, e, f) + decode_finite(b, e, f)
                self.assertEqual(add(a, b, fmt), nearest_by_search(value, layout), (name, a, b))

    def test_native_struct_exact_binary64_sources(self):
        rng = random.Random(103)
        for name, format_code, lower_exp, upper_exp in (("FP16", "e", -28, 16), ("FP32", "f", -155, 129)):
            for _ in range(128):
                exponent = rng.randrange(lower_exp, upper_exp)
                native = float(rng.randrange(-8191, 8192)) * 2.0 ** (exponent - 13)
                try:
                    packed = struct.pack(">" + format_code, native)
                    expected = int.from_bytes(packed, "big")
                except OverflowError:
                    fmt = FORMATS[name]
                    expected = fmt.infinity | (fmt.sign_mask if native < 0 else 0)
                self.assertEqual(round_fraction(Fraction.from_float(native), FORMATS[name]), expected)

    def test_native_binary64_addition(self):
        rng = random.Random(104)
        for _ in range(128):
            a, b = [rng.randrange(1, 0x7FF0000000000000) | rng.choice((0, 1 << 63))
                    for _ in range(2)]
            a_native, b_native = [struct.unpack(">d", word.to_bytes(8, "big"))[0] for word in (a, b)]
            expected = int.from_bytes(struct.pack(">d", a_native + b_native), "big")
            self.assertEqual(add(a, b, FORMATS["FP64"]), expected, (a, b))
