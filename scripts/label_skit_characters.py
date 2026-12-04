#!/usr/bin/env python3
"""Stamp each character's name onto its design sheet.

The free image model used by imagee-human cannot write readable text, so the
cap name from config/skit.json's cap_rule usually comes out as scribbles.
This adds a clean name tag (white capitals on the cap colour) at the bottom
of each character sheet, so the sheet still says who the character is.

Usage:
    python scripts/label_skit_characters.py --niche config/niches/men_psychology.json \
        --dir assets/skit/men_psychology/characters [--files the_kid.png the_wife.png]
"""
import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
COLOURS = {
    "navy": (31, 45, 84), "light pink": (232, 150, 170), "pink": (220, 110, 150),
    "orange": (230, 120, 30), "grey": (110, 110, 110), "white": (60, 60, 60),
    "red": (200, 40, 40), "light blue": (70, 140, 210), "blue": (40, 90, 180),
    "black": (25, 25, 25), "green": (40, 130, 70), "yellow": (210, 170, 20),
}


def cap_colour(look: str) -> tuple[int, int, int]:
    m = re.search(r"(?:a |an )?(?:small |bright )?([a-z ]+?) baseball cap", look.lower())
    words = m.group(1).strip() if m else ""
    for name in sorted(COLOURS, key=len, reverse=True):
        if words.endswith(name):
            return COLOURS[name]
    return COLOURS["black"]


def stamp(path: Path, label: str, colour) -> None:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    size = max(24, w // 14)
    font = ImageFont.truetype(FONT, size)
    text = label.upper()
    tw, th = draw.textbbox((0, 0), text, font=font)[2:]
    pad = size // 2
    box = (w // 2 - tw // 2 - pad, h - th - 3 * pad, w // 2 + tw // 2 + pad, h - pad)
    draw.rounded_rectangle(box, radius=pad, fill=colour, outline=(0, 0, 0), width=max(3, size // 12))
    draw.text((w // 2, (box[1] + box[3]) // 2), text, font=font, fill="white", anchor="mm")
    img.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--niche", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--files", nargs="*", help="only these file names (default: all cast)")
    args = ap.parse_args()

    cast = json.loads(Path(args.niche).read_text(encoding="utf-8"))["skit"]["cast"]
    for cid, member in cast.items():
        path = Path(args.dir) / f"{cid}.png"
        if args.files is not None and path.name not in args.files:
            continue
        if path.exists():
            stamp(path, member.get("label", cid), cap_colour(member.get("look", "")))
            print(f"labelled {path}")


if __name__ == "__main__":
    main()
