"""Friendly input checks for the email scanner."""


MIN_EMAIL_CHARACTERS = 15
NON_ENGLISH_CHARACTER_RATIO_THRESHOLD = 0.3


def non_english_character_ratio(text: str) -> float:
    """Return the share of alphabetic characters outside the basic Latin set."""
    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0
    non_english_letters = sum(not character.isascii() for character in letters)
    return non_english_letters / len(letters)


def get_input_warnings(email_text: object) -> list[str]:
    """Return user-facing warnings without preventing short-message scans."""
    if not isinstance(email_text, str) or not email_text.strip():
        return ["Please paste an email message before scanning."]

    warnings = []
    if len(email_text.strip()) < MIN_EMAIL_CHARACTERS:
        warnings.append(
            "This message is very short. Add more of the email for a more "
            "reliable result."
        )

    if (
        non_english_character_ratio(email_text)
        >= NON_ENGLISH_CHARACTER_RATIO_THRESHOLD
    ):
        warnings.append(
            "This message contains many non-English characters. Results may "
            "be less reliable for non-English text."
        )
    return warnings
