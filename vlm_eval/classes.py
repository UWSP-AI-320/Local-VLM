"""The class list, loaded from configs/classes.json (a copy of the CNN project's file)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Readable names for the prompt. The codes are the dataset folder names.
DISPLAY_NAMES = {
    "DEER": "White-tailed deer",
    "SQUIRRELSANDCHIPMUNKS": "Squirrel or chipmunk",
    "RACCOON": "Raccoon",
    "TURKEY": "Wild turkey",
    "COTTONTAIL": "Eastern cottontail rabbit",
    "COYOTE": "Coyote",
    "ELK": "Elk",
    "blank": "No animal visible (empty photo)",
    "BEAR": "American black bear",
    "SNOWSHOEHARE": "Snowshoe hare",
    "FOXRED": "Red fox",
    "OPOSSUM": "Virginia opossum",
    "PORCUPINE": "North American porcupine",
    "FOXGRAY": "Gray fox",
    "BOBCAT": "Bobcat",
}


# Short identification features for the species prompts. They describe each class
# and the classes it is easily confused with. HINTS_VERSION goes into the output
# file names: change it when you change this text, so that a new run does not
# resume (mix with) a run that used the old text.
HINTS_VERSION = 2
FIELD_MARKS = {
    "DEER": "brown or gray-brown, slender legs, white belly and white underside of the tail; "
            "males can have antlers. Smaller and thinner than an elk. At night close to the "
            "camera, the infrared flash can make the body almost white, and often only the "
            "body, the legs or a raised white tail is visible.",
    "SQUIRRELSANDCHIPMUNKS": "very small (smaller than a rabbit), long bushy tail, often held "
                             "up; often on the ground close to the camera or on a tree.",
    "RACCOON": "gray, black mask over the eyes, bushy tail with dark rings, hunched walk. At "
               "night: a round, low, dark body, bright eyes in a dark mask, dark rings on the tail.",
    "TURKEY": "large dark bird, long neck, small bare head, long legs; often in groups.",
    "COTTONTAIL": "small rabbit, brown-gray in all seasons, white fluffy underside of a short tail, "
                  "shorter ears and smaller hind feet than a hare.",
    "COYOTE": "dog-like, gray-brown, long legs, larger than a fox, bushy tail with a black tip "
              "held low.",
    "ELK": "very large and heavy, light-brown body, dark-brown neck and mane, pale rump patch; "
           "males have large antlers. Wisconsin elk often wear a radio collar.",
    "blank": "no animal visible.",
    "BEAR": "large and heavy, all black, brown muzzle, round ears, no visible tail.",
    "SNOWSHOEHARE": "larger than a cottontail, very large hind feet; white in winter, brown in "
                    "summer with white feet. Choose it only if you see long ears and the shape "
                    "of a hare.",
    "FOXRED": "orange-red coat, black legs, white tip on a bushy tail, white chest.",
    "OPOSSUM": "gray body, white pointed face, small dark ears, long hairless rat-like tail.",
    "PORCUPINE": "round, low, dark body covered with long spines (quills); small head, short "
                 "legs, slow; looks like a spiky ball. Not a cat and not a bear.",
    "FOXGRAY": "grizzled gray back, reddish-brown sides and neck, black stripe along the top of "
               "the tail to a black tip; shorter legs than a red fox; smaller than a coyote.",
    "BOBCAT": "medium-size cat with long legs, a very short (bobbed) tail, a spotted or streaked "
              "tan coat and a round face. Choose it only if you see a cat face or a cat body "
              "with a short tail.",
}


@dataclass(frozen=True)
class ClassCatalog:
    codes: tuple[str, ...]
    common: frozenset[str]
    uncommon: frozenset[str]

    @classmethod
    def from_json(cls, path: Path) -> "ClassCatalog":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tuple(data["classes"]), frozenset(data["common"]), frozenset(data["uncommon"]))

    def display_name(self, code: str) -> str:
        return DISPLAY_NAMES.get(code, code)

    def field_marks(self, code: str) -> str:
        return FIELD_MARKS.get(code, "")

    def index_of(self, code: str) -> int:
        """Class index; any non-class answer (invalid, error) gets len(codes)."""
        return self.codes.index(code) if code in self.codes else len(self.codes)

    def encode(self, labels) -> np.ndarray:
        """Class indices of a pandas Series of codes (see index_of)."""
        return labels.map(self.index_of).to_numpy()

    def ids(self, codes) -> list[int]:
        return [self.codes.index(c) for c in codes if c in self.codes]
