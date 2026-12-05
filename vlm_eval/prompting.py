"""The prompt, the JSON answer schema, and the answer parser.

The schema lists the class codes as an enum. Ollama uses it for constrained
decoding, so the model can only answer with a valid class code. The parser
still accepts free text, in case a server ignores the schema.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .classes import ClassCatalog

CONFIDENCE_LEVELS = ("high", "low")
INVALID = "invalid"

SYSTEM_PROMPT = (
    "You are a wildlife biologist who identifies animals in trail-camera photos "
    "from Wisconsin, USA. Reply only with JSON."
)

SEARCH_RULES = (
    "- Look at the full image, also the edges, the ground and behind plants.\n"
    "- Animals in these photos are often small, far away, blurred, partly hidden, "
    "or at the edge of the frame. At night you can see only a shape or bright eyes.\n"
    "- Night photos are infrared and grayscale, so you cannot use colour at night.\n"
    "- If you see more than one species, choose the main animal."
)


def original_frame_prompt(catalog: ClassCatalog) -> str:
    """The prompt of the first run (vlm_zero_shot.ipynb). Do not change it."""
    options = "\n".join(f"- {code}: {catalog.display_name(code)}" for code in catalog.codes)
    return (
        "Classify this trail-camera photo. Choose exactly one code from this list:\n"
        f"{options}\n\n"
        "Rules:\n"
        "- Night photos are infrared and grayscale. Bright eyes can show the animal.\n"
        "- The animal can be small, far away, blurred, or only partly in the frame.\n"
        "- If you see more than one species, choose the main animal.\n"
        "- Choose blank only if you see no animal.\n\n"
        'Reply as JSON: {"label": "<code>", "confidence": "high" or "low"}'
    )


def build_prompt(catalog: ClassCatalog, intro: str, blank_rule: str, extra_rules: str = "",
                 exclude: tuple[str, ...] = (), field_marks: bool = False) -> str:
    def option(code: str) -> str:
        text = f"- {code}: {catalog.display_name(code)}"
        marks = catalog.field_marks(code)
        return f"{text}. {marks[:1].upper()}{marks[1:]}" if field_marks and marks else text
    options = "\n".join(option(code) for code in catalog.codes if code not in exclude)
    rules = SEARCH_RULES + (f"\n{extra_rules}" if extra_rules else "") + f"\n{blank_rule}"
    return (
        f"{intro}\n\nChoose exactly one code from this list:\n{options}\n\n"
        f"Rules:\n{rules}\n\n"
        'Reply as JSON: {"label": "<code>", "confidence": "high" or "low"}'
    )


def frame_prompt(catalog: ClassCatalog, field_marks: bool = False,
                 exclude: tuple[str, ...] = ()) -> str:
    extra = ("- Compare the animal with the features in the list. At night, use the shape, "
             "the size, the tail and the ears, not the colour.") if field_marks else ""
    return build_prompt(
        catalog,
        intro="Classify this trail-camera photo.",
        blank_rule="- Choose blank only if you looked carefully and see no animal.",
        extra_rules=extra, exclude=exclude, field_marks=field_marks,
    )


def capture_prompt(catalog: ClassCatalog, n_frames: int, has_zoom: bool) -> str:
    intro = (f"Images 1 to {n_frames} are photos from one trail-camera trigger, taken about "
             "one second apart. The animal can move between the photos, and it can be "
             "visible in only one of them. Classify the animal of this trigger.")
    extra = ""
    if has_zoom:
        intro += (f" Image {n_frames + 1} is an enlarged part of one photo: the area that "
                  "changed most between the photos.")
        extra = ("- The enlarged image often shows the animal larger. But it can also show "
                 "only moving plants, a shadow or a change in light.")
    return build_prompt(
        catalog, intro=intro, extra_rules=extra,
        blank_rule="- Choose blank only if you looked carefully and no photo shows an animal.",
    )


def detector_prompt(catalog: ClassCatalog, n_crops: int, has_context: bool,
                    allow_blank: bool, field_marks: bool = False,
                    exclude: tuple[str, ...] = ()) -> str:
    """Species prompt for the MegaDetector pipeline (an animal box was found).

    exclude: codes that are not in the answer list; blank is handled by allow_blank.
    """
    first_crop = 2 if has_context else 1
    crops = (f"Image {first_crop} is" if n_crops == 1
             else f"Images {first_crop} to {first_crop + n_crops - 1} are")
    intro = "An animal detector found an animal in a trail-camera trigger. "
    if has_context:
        intro += "Image 1 is the full photo; the red box marks the animal. "
    intro += (f"{crops} enlarged crops of the detected animal. Crops can come from different "
              "photos of the same trigger, about one second apart. Identify the species.")
    extra = ("- The crops are enlarged, so they can be blurred. Use the shape, the size "
             "compared with plants and trees, the ears, the tail and the legs.")
    if allow_blank:
        blank_rule = ("- The detector can be wrong. Choose blank only if the crops clearly show "
                      "no animal (for example a log, a rock, leaves or a shadow).")
    else:
        blank_rule = "- There is an animal. Choose the most likely species, even if you are not sure."
        exclude = tuple(exclude) + ("blank",)
    if field_marks:
        extra += ("\n- Compare the animal with the features in the list. At night, use the "
                  "shape, the size, the tail and the ears, not the colour.")
    return build_prompt(catalog, intro=intro, blank_rule=blank_rule, extra_rules=extra,
                        exclude=exclude, field_marks=field_marks)


def response_schema(catalog: ClassCatalog, exclude: tuple[str, ...] = ()) -> dict:
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": [c for c in catalog.codes if c not in exclude]},
            "confidence": {"type": "string", "enum": list(CONFIDENCE_LEVELS)},
        },
        "required": ["label", "confidence"],
    }


@dataclass(frozen=True)
class ParsedAnswer:
    label: str          # a class code, or "invalid"
    confidence: str     # "high", "low" or ""


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_answer(text: str, catalog: ClassCatalog) -> ParsedAnswer:
    text = _THINK.sub("", text or "").strip()
    parsed = _parse_json(text, catalog)
    return parsed if parsed is not None else _parse_free_text(text, catalog)


def _parse_json(text: str, catalog: ClassCatalog) -> ParsedAnswer | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    label = _match_code(str(obj.get("label", "")), catalog)
    conf = str(obj.get("confidence", "")).lower()
    return ParsedAnswer(label or INVALID, conf if conf in CONFIDENCE_LEVELS else "")


def _parse_free_text(text: str, catalog: ClassCatalog) -> ParsedAnswer:
    # Longest codes first, so FOXGRAY is not matched as a shorter code.
    for code in sorted(catalog.codes, key=len, reverse=True):
        if re.search(rf"\b{re.escape(code)}\b", text, re.IGNORECASE):
            return ParsedAnswer(code, "")
    return ParsedAnswer(INVALID, "")


def _match_code(value: str, catalog: ClassCatalog) -> str | None:
    by_lower = {c.lower(): c for c in catalog.codes}
    return by_lower.get(value.strip().lower())
