"""Tests for the length-prefixed framing."""

from __future__ import annotations

import unittest

from mocap_blender import cbor, protocol, wire


class Framing(unittest.TestCase):
    def test_prefix_is_four_byte_little_endian(self):
        framed = wire.encode_message(1)
        body = cbor.dumps(1)
        self.assertEqual(framed, len(body).to_bytes(4, "little") + body)

    def test_round_trip(self):
        message = protocol.hello("mocap-blender")
        self.assertEqual(wire.decode_message(wire.encode_message(message)), message)

    def test_reads_back_in_order(self):
        stream = wire.encode_message(1) + wire.encode_message("two")
        reader = wire.FrameReader()
        reader.feed(stream)
        bodies = [wire.decode_body(b) for b in reader.frames()]
        self.assertEqual(bodies, [1, "two"])
        reader.finish()  # clean end of stream

    def test_empty_body_is_a_valid_frame(self):
        reader = wire.FrameReader()
        reader.feed((0).to_bytes(4, "little"))
        self.assertEqual(reader.next_frame(), b"")


class SplitAcrossChunks(unittest.TestCase):
    """The bug every socket client has: a frame arriving in several `recv` pieces."""

    def test_byte_at_a_time(self):
        message = protocol.request(7, protocol.Commands.load_take("/takes/a.take"))
        stream = wire.encode_message(message)
        reader = wire.FrameReader()
        out = []
        for index in range(len(stream)):
            reader.feed(stream[index : index + 1])
            out.extend(reader.frames())
            if index < len(stream) - 1:
                self.assertEqual(out, [], "a frame came out before all its bytes arrived")
        self.assertEqual([wire.decode_body(b) for b in out], [message])

    def test_prefix_split_from_body(self):
        stream = wire.encode_message("abc")
        reader = wire.FrameReader()
        for cut in (1, 2, 3, 4, 5):
            reader = wire.FrameReader()
            reader.feed(stream[:cut])
            self.assertIsNone(reader.next_frame())
            reader.feed(stream[cut:])
            self.assertEqual(wire.decode_body(reader.next_frame()), "abc")

    def test_several_messages_in_one_chunk_and_a_partial_tail(self):
        a = wire.encode_message({"a": 1})
        b = wire.encode_message({"b": 2})
        reader = wire.FrameReader()
        reader.feed(a + b[:3])
        self.assertEqual([wire.decode_body(x) for x in reader.frames()], [{"a": 1}])
        reader.feed(b[3:])
        self.assertEqual([wire.decode_body(x) for x in reader.frames()], [{"b": 2}])

    def test_chunk_boundaries_at_every_position(self):
        stream = wire.encode_message([1, 2, 3]) + wire.encode_message("x")
        for cut in range(len(stream) + 1):
            reader = wire.FrameReader()
            reader.feed(stream[:cut])
            got = [wire.decode_body(b) for b in reader.frames()]
            reader.feed(stream[cut:])
            got.extend(wire.decode_body(b) for b in reader.frames())
            self.assertEqual(got, [[1, 2, 3], "x"], f"cut at {cut}")


class Rejection(unittest.TestCase):
    def test_truncated_frame_raises_on_finish(self):
        stream = wire.encode_message("hello")[:-1]
        reader = wire.FrameReader()
        reader.feed(stream)
        self.assertIsNone(reader.next_frame())
        with self.assertRaisesRegex(wire.WireError, "mid-message"):
            reader.finish()

    def test_truncated_prefix_raises_on_finish(self):
        reader = wire.FrameReader()
        reader.feed(b"\x02\x00")
        self.assertIsNone(reader.next_frame())
        with self.assertRaisesRegex(wire.WireError, "mid-message"):
            reader.finish()

    def test_decode_message_rejects_a_truncated_frame(self):
        with self.assertRaises(wire.WireError):
            wire.decode_message(wire.encode_message("hello")[:-1])

    def test_decode_message_rejects_two_frames(self):
        with self.assertRaises(wire.WireError):
            wire.decode_message(wire.encode_message(1) + wire.encode_message(2))

    def test_oversized_length_is_rejected_without_allocating(self):
        reader = wire.FrameReader()
        reader.feed((0xFFFFFFFF).to_bytes(4, "little"))
        with self.assertRaisesRegex(wire.WireError, "exceeds"):
            reader.next_frame()

    def test_limit_matches_the_rust_constant(self):
        self.assertEqual(wire.MAX_MESSAGE_BYTES, 64 * 1024 * 1024)
        reader = wire.FrameReader()
        reader.feed((wire.MAX_MESSAGE_BYTES + 1).to_bytes(4, "little"))
        with self.assertRaises(wire.WireError):
            reader.next_frame()

    def test_encoding_an_oversized_body_is_refused(self):
        with self.assertRaisesRegex(wire.WireError, "exceeds"):
            wire.frame(b"\x00" * (wire.MAX_MESSAGE_BYTES + 1))

    def test_undecodable_body_raises_wire_error(self):
        framed = (2).to_bytes(4, "little") + b"\xff\xff"
        reader = wire.FrameReader()
        reader.feed(framed)
        with self.assertRaises(wire.WireError):
            wire.decode_body(reader.next_frame())

    def test_unencodable_message_raises_wire_error(self):
        with self.assertRaises(wire.WireError):
            wire.encode_message(object())


if __name__ == "__main__":
    unittest.main()
