"""Tests for the minimal CBOR codec."""

from __future__ import annotations

import math
import unittest

from mocap_blender import cbor


class RoundTrip(unittest.TestCase):
    def test_every_supported_type(self):
        values = [
            0,
            1,
            23,
            24,
            255,
            256,
            65535,
            65536,
            4294967295,
            4294967296,
            18446744073709551615,
            -1,
            -24,
            -256,
            -65537,
            -18446744073709551616,
            0.0,
            -0.0,
            1.5,
            -4.1,
            1e300,
            True,
            False,
            None,
            b"",
            b"\x01\x02\x03",
            "",
            "hello",
            "ü水\U0001f600",
            [],
            [1, 2, 3],
            {},
            {"a": 1, "b": [2, 3]},
        ]
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(cbor.loads(cbor.dumps(value)), value)

    def test_nested_maps_and_arrays(self):
        value = {
            "Welcome": {
                "protocol": [0, 2],
                "server": "mocap-daemon 0.1.0",
                "capabilities": ["frames", "poses"],
                "nested": [{"a": [{"b": None}]}, {}, [[], [1]]],
            }
        }
        self.assertEqual(cbor.loads(cbor.dumps(value)), value)

    def test_tuples_encode_as_arrays(self):
        self.assertEqual(cbor.loads(cbor.dumps((1, 2))), [1, 2])

    def test_float_round_trips_through_64_bit(self):
        for value in (0.1, 1.0 / 3.0, -2.5e-17, 1e300):
            self.assertEqual(cbor.loads(cbor.dumps(value)), value)
        # Floats are always written as 64-bit (0xfb), never shortened.
        self.assertEqual(cbor.dumps(1.5)[0], 0xFB)

    def test_nan_and_infinity(self):
        self.assertTrue(math.isnan(cbor.loads(cbor.dumps(float("nan")))))
        self.assertEqual(cbor.loads(cbor.dumps(math.inf)), math.inf)
        self.assertEqual(cbor.loads(cbor.dumps(-math.inf)), -math.inf)


class Canonical(unittest.TestCase):
    """Encoder output against RFC 8949 Appendix A, for the types we encode."""

    VECTORS = [
        (0, "00"),
        (1, "01"),
        (10, "0a"),
        (23, "17"),
        (24, "1818"),
        (25, "1819"),
        (100, "1864"),
        (1000, "1903e8"),
        (1000000, "1a000f4240"),
        (1000000000000, "1b000000e8d4a51000"),
        (18446744073709551615, "1bffffffffffffffff"),
        (-1, "20"),
        (-10, "29"),
        (-100, "3863"),
        (-1000, "3903e7"),
        (-18446744073709551616, "3bffffffffffffffff"),
        (False, "f4"),
        (True, "f5"),
        (None, "f6"),
        (b"", "40"),
        (b"\x01\x02\x03\x04", "4401020304"),
        ("", "60"),
        ("a", "6161"),
        ("IETF", "6449455446"),
        ('"\\', "62225c"),
        ("ü", "62c3bc"),
        ("水", "63e6b0b4"),
        ([], "80"),
        ([1, 2, 3], "83010203"),
        ([1, [2, 3], [4, 5]], "8301820203820405"),
        (list(range(1, 26)), "98190102030405060708090a0b0c0d0e0f101112131415161718181819"),
        ({}, "a0"),
        ({1: 2, 3: 4}, "a201020304"),
        ({"a": 1, "b": [2, 3]}, "a26161016162820203"),
        (["a", {"b": "c"}], "826161a161626163"),
    ]

    def test_appendix_a_encodings(self):
        for value, expected in self.VECTORS:
            with self.subTest(value=value):
                self.assertEqual(cbor.dumps(value).hex(), expected)

    def test_appendix_a_decodings(self):
        for value, encoded in self.VECTORS:
            with self.subTest(encoded=encoded):
                self.assertEqual(cbor.loads(bytes.fromhex(encoded)), value)

    def test_decodes_shortened_floats_the_daemon_may_send(self):
        """We always write 0xfb, but ciborium may write f16/f32, so decoding covers all three."""
        for encoded, expected in [
            ("f90000", 0.0),
            ("f93c00", 1.0),
            ("f93e00", 1.5),
            ("f97bff", 65504.0),
            ("f90001", 5.960464477539063e-08),  # smallest subnormal half
            ("f90400", 6.103515625e-05),  # smallest normal half
            ("fa47c35000", 100000.0),
            ("fb3ff199999999999a", 1.1),
            ("fb7e37e43c8800759c", 1e300),
        ]:
            with self.subTest(encoded=encoded):
                self.assertEqual(cbor.loads(bytes.fromhex(encoded)), expected)
        self.assertEqual(cbor.loads(bytes.fromhex("f9c400")), -4.0)
        self.assertTrue(math.isinf(cbor.loads(bytes.fromhex("f97c00"))))
        self.assertTrue(math.isnan(cbor.loads(bytes.fromhex("f97e00"))))


class Truncated(unittest.TestCase):
    def test_empty_input(self):
        with self.assertRaises(cbor.CborError):
            cbor.loads(b"")

    def test_truncated_head_argument(self):
        for encoded in ("18", "19", "1901", "1a0000", "1b00000000000000"):
            with self.subTest(encoded=encoded):
                with self.assertRaises(cbor.CborError):
                    cbor.loads(bytes.fromhex(encoded))

    def test_truncated_string_payload(self):
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("64494554"))  # 4-byte text, 3 bytes present
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("44010203"))  # 4-byte bytes, 3 bytes present

    def test_truncated_container(self):
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("830102"))  # 3-element array, 2 present
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("a20102"))  # 2-entry map, 1 pair present

    def test_every_prefix_of_a_real_message_raises(self):
        """No prefix of a valid item may decode to garbage or hang."""
        full = cbor.dumps({"Welcome": {"protocol": [0, 2], "server": "d", "capabilities": []}})
        for cut in range(1, len(full)):
            with self.subTest(cut=cut):
                with self.assertRaises(cbor.CborError):
                    cbor.loads(full[:cut])

    def test_absurd_declared_length_does_not_allocate(self):
        # An array claiming 2**32 elements in a 5-byte buffer is rejected immediately.
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("9affffffff"))
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("baffffffff"))
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("5affffffff"))

    def test_trailing_bytes_rejected_but_available_via_tail(self):
        data = cbor.dumps(1) + b"\xff\xff"
        with self.assertRaises(cbor.CborError):
            cbor.loads(data)
        value, tail = cbor.loads_with_tail(data)
        self.assertEqual((value, tail), (1, b"\xff\xff"))


class Unsupported(unittest.TestCase):
    def test_tags_rejected(self):
        # 0xc0: tag 0 (date/time string) wrapping a text string.
        with self.assertRaisesRegex(cbor.CborError, "tag"):
            cbor.loads(bytes.fromhex("c074323031332d30332d32315432303a30343a30305a"))

    def test_indefinite_lengths_rejected(self):
        for encoded in (
            "5f42010243030405ff",
            "7f657374726561646d696e67ff",
            "9fff",
            "bf61610161629f0203ffff",
        ):
            with self.subTest(encoded=encoded):
                with self.assertRaisesRegex(cbor.CborError, "indefinite"):
                    cbor.loads(bytes.fromhex(encoded))

    def test_undefined_and_other_simple_values_rejected(self):
        with self.assertRaisesRegex(cbor.CborError, "undefined"):
            cbor.loads(bytes.fromhex("f7"))
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("f0"))  # simple(16)
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("f8ff"))  # simple(255)

    def test_reserved_additional_information_rejected(self):
        for encoded in ("1c", "1d", "1e", "3c"):
            with self.subTest(encoded=encoded):
                with self.assertRaises(cbor.CborError):
                    cbor.loads(bytes.fromhex(encoded))

    def test_break_outside_an_indefinite_item_rejected(self):
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("ff"))

    def test_bignums_rejected(self):
        with self.assertRaises(cbor.CborError):
            cbor.dumps(2**64)
        with self.assertRaises(cbor.CborError):
            cbor.dumps(-(2**64) - 1)

    def test_unencodable_python_values(self):
        for value in (object(), {1, 2}, complex(1, 2), lambda: None):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises(cbor.CborError):
                    cbor.dumps(value)

    def test_unsupported_map_keys(self):
        with self.assertRaises(cbor.CborError):
            cbor.dumps({(1, 2): 3})
        with self.assertRaises(cbor.CborError):
            cbor.loads(bytes.fromhex("a18101 01".replace(" ", "")))  # array as a key

    def test_invalid_utf8_rejected(self):
        with self.assertRaisesRegex(cbor.CborError, "UTF-8"):
            cbor.loads(bytes.fromhex("62ffff"))

    def test_deep_nesting_rejected(self):
        deep = b"\x81" * 200 + b"\x00"
        with self.assertRaisesRegex(cbor.CborError, "nesting"):
            cbor.loads(deep)
        value = 0
        for _ in range(200):
            value = [value]
        with self.assertRaisesRegex(cbor.CborError, "nesting"):
            cbor.dumps(value)


if __name__ == "__main__":
    unittest.main()
