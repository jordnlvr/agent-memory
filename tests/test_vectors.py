import math
import struct
import unittest

from agent_memory.vectors import cosine_similarity, hash_embed, pack_vector, unpack_vector


class VectorTests(unittest.TestCase):
    def test_hash_embedding_is_deterministic_case_insensitive_and_normalized(self):
        vector = hash_embed("SQLite WAL mode")
        self.assertEqual(len(vector), 128)
        self.assertEqual(vector, hash_embed("SQLITE wal MODE"))
        self.assertAlmostEqual(math.hypot(*vector), 1.0)
        self.assertTrue(any(component < 0 for component in vector))
        self.assertTrue(any(component > 0 for component in vector))

    def test_empty_and_whitespace_have_zero_vectors(self):
        for text in ("", " \t\n"):
            with self.subTest(text=text):
                self.assertEqual(hash_embed(text, dims=16), [0.0] * 16)
        with self.assertRaises(ValueError):
            hash_embed("word", dims=0)

    def test_character_trigrams_preserve_typo_similarity_and_punctuation(self):
        self.assertNotEqual(hash_embed("C++"), hash_embed("C"))
        original = hash_embed("kubernetes")
        self.assertGreater(
            cosine_similarity(original, hash_embed("kubernets")),
            cosine_similarity(original, hash_embed("watermelon")),
        )

    def test_cosine_similarity_handles_magnitude_and_zero(self):
        self.assertAlmostEqual(cosine_similarity([3.0, 4.0], [6.0, 8.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([3.0, 4.0], [-6.0, -8.0]), -1.0)
        self.assertEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(cosine_similarity([1.0, 0.0], [0.0, 0.0]), 0.0)
        self.assertEqual(cosine_similarity([], []), 0.0)
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_pack_and_unpack_little_endian_float32(self):
        values = [1.0, -2.5, 0.125]
        blob = b"\x00\x00\x80\x3f\x00\x00\x20\xc0\x00\x00\x00\x3e"
        self.assertEqual(pack_vector(values), blob)
        self.assertEqual(unpack_vector(blob), values)
        self.assertEqual(pack_vector([]), b"")
        self.assertEqual(unpack_vector(b""), [])
        with self.assertRaises(struct.error):
            unpack_vector(b"\x00")
