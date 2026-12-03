import unittest

from utils.validators import (
    get_input_warnings,
    non_english_character_ratio,
)


class InputValidatorTests(unittest.TestCase):
    def test_empty_input_returns_a_friendly_warning(self):
        warnings = get_input_warnings(" \t ")

        self.assertEqual(len(warnings), 1)
        self.assertIn("paste an email message", warnings[0])

    def test_short_message_warns_but_does_not_block(self):
        warnings = get_input_warnings("hello world")

        self.assertEqual(len(warnings), 1)
        self.assertIn("very short", warnings[0])

    def test_non_english_character_ratio_warns(self):
        text = "éèêëàá 123"

        self.assertEqual(non_english_character_ratio(text), 1.0)
        self.assertTrue(
            any("non-English" in warning for warning in get_input_warnings(text))
        )


if __name__ == "__main__":
    unittest.main()
