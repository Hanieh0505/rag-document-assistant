"""Small text helpers shared by retrieval, answer writing and evaluation."""
import re

# Words that carry no search meaning in a question.
STOP_WORDS = frozenset("""
a about after again all also am an and any are as at be because been before being but by can cannot could
did do does doing done for from get gets getting give given go goes got had has have having he her here him his how
i if in into is it its just let long made make many may me much must my no not now of off often on once
one only or our out over own please quickly same she should so some soon such take takes tell than that
the their them then there these they this those to too under until up us use used uses using very want was
we were what when where which while who whom whose why will with would you your happens happen
offer offers offered provide provides need needs fix help tell show see know find possible allowed exactly currently
actually ever still already really maybe hi hello thanks thank question someone something anything everything
""".split())

# An identifier contains a digit and may contain separators: QH-429, FIN-207, AES-256, 99.95%.
IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z]{2,}-\d[\w-]*\b")
NUMBER_PATTERN = re.compile(r"\d+(?:[.,:]\d+)*")
WORD_PATTERN = re.compile(r"[a-z0-9]+(?:[.,:'-][a-z0-9]+)*")


def stem(word: str) -> str:
    """Remove common English endings so 'refunds', 'refunded' and 'refund' match."""
    if any(character.isdigit() for character in word):
        return word
    word = word.removesuffix("'s")
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for ending in ("ing", "ed"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "ls":
                word = word[:-1]
            break
    else:
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            word = word[:-1]
    return word.removesuffix("e") if len(word) > 3 else word


def words(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.lower().replace("\u2019", "'"))


def important_terms(text: str) -> set[str]:
    """Stemmed words of a text without stop words."""
    terms = set()
    for word in words(text):
        parts = [word] if any(c.isdigit() for c in word) else re.split(r"[-:.,]", word)
        terms.update(stem(part) for part in parts if len(part) > 1 and part not in STOP_WORDS)
    return terms


def identifiers(text: str) -> set[str]:
    return {match.upper() for match in IDENTIFIER_PATTERN.findall(text)}


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(A-Z0-9])", " ".join(text.split()))
    return [part.strip() for part in parts if part.strip()]


def word_count(text: str) -> int:
    return len(text.split())
