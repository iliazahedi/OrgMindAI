import re
import unicodedata

# ---------------------------------------------------------------------------
# Search normalization (index + query side) — NOT used for display text.
# ---------------------------------------------------------------------------

_TRANSLATION = str.maketrans({
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
    "ۀ": "ه",
    "ة": "ه",
    "ھ": "ه",   # heh doachashmee: glyph variant that some Persian PDFs use for «ه»
    "ؤ": "و",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
    "ـ": "",
    # Persian (۰-۹) and Arabic-Indic (٠-٩) digits -> ASCII digits
    **{chr(0x06F0 + i): str(i) for i in range(10)},
    **{chr(0x0660 + i): str(i) for i in range(10)},
})

_BIDI_CONTROLS = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_PRESENTATION_FORMS = re.compile(r"[\ufb50-\ufdff\ufe70-\ufeff]")
_BAD_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]")


def normalize_persian(text: str) -> str:
    """Normalize common Arabic/Persian variants for retrieval, not display."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text)).translate(_TRANSLATION)
    # Remove Arabic diacritics while preserving Persian characters and ZWNJ.
    text = re.sub(r"[\u064B-\u065F\u0670]", "", text)
    text = _BIDI_CONTROLS.sub(" ", text)
    text = re.sub(r"[\t\r\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Display repair — applied once to text coming out of PDFs/OCR.
# ---------------------------------------------------------------------------

def repair_extracted_text(text: str) -> str:
    """Clean raw PDF/OCR output while keeping it human-readable.

    * Arabic presentation forms (ﻧ ﺷ ﺳ ...) -> base letters
    * heh doachashmee (ھ) -> ه
    * invisible bidi marks and control characters removed
    * line endings unified
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _PRESENTATION_FORMS.sub(
        lambda m: unicodedata.normalize("NFKC", m.group(0)), text
    )
    text = text.replace("ھ", "ه")
    text = _BIDI_CONTROLS.sub("", text)
    text = _BAD_CONTROLS.sub("", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
