"""
parser/composition_parser.py
-----------------------------
Parses natural-language object queries into structured dictionaries
containing the main object, optional attributes, actions, and related
objects.  Uses spaCy for lightweight dependency parsing.

Example
-------
>>> parser = CompositionParser()
>>> parser.parse("person holding a bottle")
{'object': 'person', 'attributes': [], 'action': 'holding', 'target': 'bottle'}
"""

from __future__ import annotations
import re
from typing import Optional
from loguru import logger

try:
    import spacy

    _NLP = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
except OSError:
    _NLP = None
    _SPACY_AVAILABLE = False
    logger.warning(
        "spaCy model 'en_core_web_sm' not found. "
        "Run: python -m spacy download en_core_web_sm\n"
        "Falling back to regex-based parser."
    )


# ---------------------------------------------------------------------------
# Helper: simple attribute words
# ---------------------------------------------------------------------------
_COLOR_WORDS = {
    "red", "blue", "green", "yellow", "black", "white", "orange", "purple",
    "pink", "gray", "grey", "brown", "silver", "gold", "dark", "light",
}

_SIZE_WORDS = {"big", "small", "large", "tiny", "huge", "tall", "short"}

_STATE_WORDS = {
    "broken", "damaged", "open", "closed", "empty", "full", "wet", "dry",
    "burning", "moving", "parked", "running", "standing", "sitting",
}

_ATTRIBUTE_WORDS = _COLOR_WORDS | _SIZE_WORDS | _STATE_WORDS


class CompositionParser:
    """
    Converts a free-text object description into a structured dict.

    Returned schema
    ---------------
    {
        "object":     str,             # main noun / subject
        "attributes": list[str],       # modifying adjectives / states
        "action":     Optional[str],   # verb (e.g. "holding", "wearing")
        "target":     Optional[str],   # object of the action
        "raw":        str              # original query
    }
    """

    def parse(self, query: str) -> dict:
        query = query.strip()
        if _SPACY_AVAILABLE and _NLP is not None:
            return self._parse_spacy(query)
        return self._parse_regex(query)

    # ------------------------------------------------------------------
    # spaCy-based parsing (preferred)
    # ------------------------------------------------------------------
    def _parse_spacy(self, query: str) -> dict:
        doc = _NLP(query)

        main_object: Optional[str] = None
        attributes: list[str] = []
        action: Optional[str] = None
        target: Optional[str] = None

        # Find root verb or root noun
        for token in doc:
            if token.dep_ == "ROOT":
                if token.pos_ == "VERB":
                    action = token.lemma_
                    # subject of the verb is our main object
                    for child in token.children:
                        if child.dep_ in ("nsubj", "nsubjpass"):
                            main_object = child.text
                            # collect adjectives modifying the subject
                            for grandchild in child.children:
                                if grandchild.pos_ in ("ADJ", "NOUN") and grandchild.dep_ in ("amod", "compound"):
                                    attributes.append(grandchild.text)
                        elif child.dep_ in ("dobj", "obj", "pobj"):
                            target = child.text
                else:
                    # ROOT is a noun → simple attribute noun phrase
                    main_object = token.text
                    for child in token.children:
                        if child.pos_ == "ADJ" or child.text.lower() in _ATTRIBUTE_WORDS:
                            attributes.append(child.text)
                break

        # Fallback: first noun in the sentence
        if main_object is None:
            for token in doc:
                if token.pos_ == "NOUN":
                    main_object = token.text
                    break

        if main_object is None:
            main_object = query  # last resort

        return {
            "object": main_object,
            "attributes": [a.lower() for a in attributes],
            "action": action,
            "target": target,
            "raw": query,
        }

    # ------------------------------------------------------------------
    # Regex fallback (no spaCy)
    # ------------------------------------------------------------------
    _ACTION_VERBS = re.compile(
        r"\b(holding|wearing|carrying|using|riding|driving|eating|"
        r"drinking|sitting|standing|walking|running|lying|holding|"
        r"on|with|near)\b",
        re.I,
    )

    def _parse_regex(self, query: str) -> dict:
        words = query.lower().split()

        attributes: list[str] = []
        action: Optional[str] = None
        target: Optional[str] = None

        # Strip leading articles
        if words and words[0] in ("a", "an", "the"):
            words = words[1:]

        # Collect leading attribute words
        while words and words[0] in _ATTRIBUTE_WORDS:
            attributes.append(words.pop(0))

        main_object = words[0] if words else query
        remaining = words[1:]

        # Look for action + target pattern
        if remaining:
            match = self._ACTION_VERBS.match(remaining[0])
            if match:
                action = remaining[0]
                target_words = [
                    w for w in remaining[1:]
                    if w not in ("a", "an", "the")
                ]
                target = target_words[0] if target_words else None

        return {
            "object": main_object,
            "attributes": attributes,
            "action": action,
            "target": target,
            "raw": query,
        }

    def build_clip_prompts(self, parsed: dict) -> list[str]:
        """
        Generate a list of CLIP text prompts from a parsed query,
        ordered from most to least specific.

        Examples
        --------
        "person holding bottle" →
          ["person holding bottle", "person", "bottle"]
        """
        prompts: list[str] = [parsed["raw"]]

        obj = parsed["object"]
        attrs = " ".join(parsed["attributes"])

        if attrs:
            prompts.append(f"{attrs} {obj}")

        prompts.append(obj)

        if parsed.get("target"):
            prompts.append(parsed["target"])

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for p in prompts:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return unique
