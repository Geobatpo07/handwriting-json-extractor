"""
Text post-processing and normalization
"""
import re
from typing import Optional
from datetime import datetime
import unicodedata


class TextPostProcessor:
    """
    Clean and normalize extracted text
    """

    def __init__(self, language: str = "fr"):
        """
        Initialize post-processor

        Args:
            language: Language code for language-specific processing
        """
        self.language = language

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text

        Args:
            text: Raw text

        Returns:
            Cleaned text
        """
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Normalize unicode
        text = unicodedata.normalize("NFKC", text)

        # Remove control characters
        text = "".join(char for char in text if unicodedata.category(char)[0] != "C")

        return text

    def normalize_date(self, text: str) -> Optional[str]:
        """
        Normalize date to ISO format

        Args:
            text: Date string in various formats

        Returns:
            ISO format date (YYYY-MM-DD) or None
        """
        # Common date patterns
        patterns = [
            # DD/MM/YYYY
            (
                r"(\d{2})/(\d{2})/(\d{4})",
                lambda m: f"{m.group(3)}-{m.group(2)}-{m.group(1)}",
            ),
            # DD-MM-YYYY
            (
                r"(\d{2})-(\d{2})-(\d{4})",
                lambda m: f"{m.group(3)}-{m.group(2)}-{m.group(1)}",
            ),
            # DD/MM/YY
            (
                r"(\d{2})/(\d{2})/(\d{2})",
                lambda m: f"20{m.group(3)}-{m.group(2)}-{m.group(1)}",
            ),
            # YYYY-MM-DD (already ISO)
            (r"(\d{4})-(\d{2})-(\d{2})", lambda m: m.group(0)),
        ]

        for pattern, formatter in patterns:
            match = re.search(pattern, text)
            if match:
                try:
                    date_str = formatter(match)
                    # Validate date
                    datetime.strptime(date_str, "%Y-%m-%d")
                    return date_str
                except ValueError:
                    continue

        return None

    def capitalize_name(self, text: str) -> str:
        """
        Capitalize names properly

        Args:
            text: Name string

        Returns:
            Properly capitalized name
        """
        # Handle common patterns
        words = text.split()
        capitalized = []

        for word in words:
            # Handle hyphenated names
            if "-" in word:
                parts = word.split("-")
                word = "-".join(p.capitalize() for p in parts)
            else:
                word = word.capitalize()

            capitalized.append(word)

        return " ".join(capitalized)

    def format_address(self, text: str) -> str:
        """
        Format address

        Args:
            text: Address string

        Returns:
            Formatted address
        """
        # Clean text
        text = self.clean_text(text)

        # Capitalize street names
        text = self.capitalize_name(text)

        return text

    def spell_check(self, text: str, context: str = "") -> str:
        """
        Lightweight spell checking

        Args:
            text: Text to check
            context: Context for better suggestions

        Returns:
            Corrected text
        """
        # Placeholder for spell checking
        # In production, use libraries like:
        # - pyspellchecker
        # - language_tool_python
        # - Custom domain-specific dictionary

        return text
