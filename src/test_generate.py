
import unittest

import torch
import torch.nn as nn

from generate import generate_text


class DummyModel(nn.Module):
    """A small deterministic model for testing text generation."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(
            (x.size(0), 3),
            device=x.device,
        )

        # Always predict the character with index 2.
        logits[:, 2] = 10.0

        return logits


class GenerateTextTests(unittest.TestCase):
    def setUp(self):
        self.model = DummyModel()

        self.char_to_idx = {
            "a": 0,
            "b": 1,
            "c": 2,
        }

        self.idx_to_char = {
            0: "a",
            1: "b",
            2: "c",
        }

    def test_generated_text_has_expected_length(self):
        result = generate_text(
            model=self.model,
            seed="ab",
            num_chars=5,
            sequence_length=2,
            char_to_idx=self.char_to_idx,
            idx_to_char=self.idx_to_char,
        )

        self.assertEqual(len(result), 7)

    def test_seed_is_preserved(self):
        result = generate_text(
            model=self.model,
            seed="ab",
            num_chars=3,
            sequence_length=2,
            char_to_idx=self.char_to_idx,
            idx_to_char=self.idx_to_char,
        )

        self.assertTrue(result.startswith("ab"))

    def test_generated_characters_belong_to_vocabulary(self):
        result = generate_text(
            model=self.model,
            seed="ab",
            num_chars=5,
            sequence_length=2,
            char_to_idx=self.char_to_idx,
            idx_to_char=self.idx_to_char,
        )

        self.assertTrue(
            all(character in self.char_to_idx for character in result)
        )

    def test_zero_generated_characters(self):
        result = generate_text(
            model=self.model,
            seed="ab",
            num_chars=0,
            sequence_length=2,
            char_to_idx=self.char_to_idx,
            idx_to_char=self.idx_to_char,
        )

        self.assertEqual(result, "ab")

    def test_invalid_seed_length_raises_error(self):
        with self.assertRaises(ValueError):
            generate_text(
                model=self.model,
                seed="abc",
                num_chars=5,
                sequence_length=2,
                char_to_idx=self.char_to_idx,
                idx_to_char=self.idx_to_char,
            )

    def test_unknown_seed_character_raises_error(self):
        with self.assertRaises(ValueError):
            generate_text(
                model=self.model,
                seed="ax",
                num_chars=5,
                sequence_length=2,
                char_to_idx=self.char_to_idx,
                idx_to_char=self.idx_to_char,
            )

    def test_negative_num_chars_raises_error(self):
        with self.assertRaises(ValueError):
            generate_text(
                model=self.model,
                seed="ab",
                num_chars=-1,
                sequence_length=2,
                char_to_idx=self.char_to_idx,
                idx_to_char=self.idx_to_char,
            )

    def test_zero_temperature_raises_error(self):
        with self.assertRaises(ValueError):
            generate_text(
                model=self.model,
                seed="ab",
                num_chars=5,
                sequence_length=2,
                char_to_idx=self.char_to_idx,
                idx_to_char=self.idx_to_char,
                temperature=0,
            )


if __name__ == "__main__":
    unittest.main()
