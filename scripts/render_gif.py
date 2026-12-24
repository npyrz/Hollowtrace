"""Draw docs/images/claude-run.gif: the recorded Claude Code run, then what the check says to it.

Needs Pillow, which nothing else here uses: python -m pip install pillow

  python scripts/render_gif.py [--font a-monospaced-font.ttf]

The words come from the recording and from a real run of the check. Only the timing is made up.
render_docs.py --check fails when they changed and the GIF did not.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator

from drawing import _INK, _PLAIN, _STYLE
from PIL import Image, ImageDraw, ImageFont
from release import ROOT
from render_docs import GIF, fingerprint, story

FONTS = ("CascadiaMono.ttf", "DejaVuSansMono.ttf", "Menlo.ttc", "consola.ttf")
SIZE, LEADING, MARGIN = 18, 26, 24
BACKGROUND = "#0d1117"


def frames(parts: list[str]) -> Iterator[tuple[str, int]]:
    """What the terminal shows, and for how many milliseconds."""
    setup, question, answer, command, output, ending = parts
    shown = f"{setup}\n\n"
    yield shown, 1600
    for text, prompt, pause in ((question, "> ", 1100), (command, "$ ", 500)):
        for end in range(0, len(text), 3):
            yield f"{shown}{prompt}{text[:end]}█", 60
        shown += f"{prompt}{text}\n"
        yield shown, pause
        if text is question:
            shown += f"\n{answer}\n\n"
            yield shown, 3000
    shown += f"\n{output}\n"
    yield shown, 4500
    yield f"{shown}\n{ending}", 6000


def load(names: tuple[str, ...]) -> ImageFont.FreeTypeFont:
    for name in names:
        try:
            return ImageFont.truetype(name, SIZE)
        except OSError:
            continue
    sys.exit("No monospaced font found. Name one with --font")


def draw(text: str, size: tuple[int, int], font: ImageFont.FreeTypeFont) -> Image.Image:
    image = Image.new("RGB", size, BACKGROUND)
    pen = ImageDraw.Draw(image)
    advance = font.getlength("m")
    for row, line in enumerate(text.splitlines()):
        x, y, styles = float(MARGIN), MARGIN + row * LEADING, set[str]()
        for place, piece in enumerate(_STYLE.split(line)):
            if place % 2:
                styles = set() if piece == "0" else styles | {piece}
                continue
            ink = next((color for code, color in _INK.items() if code in styles), _PLAIN)
            for character in piece:
                if character == "✗":  # drawn, because many fonts lack it
                    box = (x + 1, y + 6, x + advance - 1, y + 6 + advance)
                    pen.line(box, ink, 2)
                    pen.line((box[0], box[3], box[2], box[1]), ink, 2)
                else:
                    pen.text((x, y), character, ink, font, stroke_width=0.4 if "1" in styles else 0)
                x += advance
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", help="a file with a monospaced font")
    chosen = parser.parse_args().font
    font = load((chosen,) if chosen else FONTS)

    parts = story()
    steps = list(frames(parts))
    lines = _STYLE.sub("", steps[-1][0]).splitlines()
    width = round(max(map(len, lines)) * font.getlength("m")) + 2 * MARGIN
    size = (width, len(lines) * LEADING + 2 * MARGIN)
    images = [draw(text, size, font) for text, _ in steps]
    # One palette for all frames, from the last one, which has every color.
    palette = images[-1].quantize(200, dither=Image.Dither.NONE)
    flat = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    flat[0].save(
        GIF,
        save_all=True,
        append_images=flat[1:],
        duration=[time for _, time in steps],
        loop=0,
        comment=fingerprint(parts),
    )
    seconds = sum(time for _, time in steps) / 1000
    print(f"wrote {GIF.relative_to(ROOT).as_posix()}: {size[0]}x{size[1]}, {seconds:.0f} s")


if __name__ == "__main__":
    main()
