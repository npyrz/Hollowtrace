"""The images in the README, drawn as plain SVG from data that the caller measured."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

SANS = "system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"


@dataclass(frozen=True)
class Theme:
    """Colors for one of GitHub's two backgrounds. Text never uses a mark's color."""

    name: str
    surface: str
    text: str
    muted: str
    line: str
    quiet: str  # marks that are context
    mark: str
    bad: str


THEMES = (
    Theme("light", "#ffffff", "#191919", "#666666", "#d9d9d9", "#c6cbd1", "#257de0", "#dc3c3d"),
    Theme("dark", "#0d1117", "#efefef", "#9c9c9c", "#30363d", "#484f58", "#338ced", "#e5484d"),
)


@dataclass
class Canvas:
    width: int
    title: str
    parts: list[str] = field(default_factory=list)

    def rect(self, x: float, y: float, w: float, h: float, fill: str, radius: float = 0) -> None:
        size = f'width="{w:g}" height="{h:g}" rx="{radius:g}"'
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" {size} fill="{fill}"/>')

    def line(self, x1: float, x2: float, y: float, color: str, width: float) -> None:
        self.parts.append(
            f'<line x1="{x1:g}" x2="{x2:g}" y1="{y:g}" y2="{y:g}" stroke="{color}" '
            f'stroke-width="{width:g}"/>'
        )

    def dot(self, x: float, y: float, fill: str, ring: str) -> None:
        self.parts.append(
            f'<circle cx="{x:g}" cy="{y:g}" r="6" fill="{fill}" stroke="{ring}" stroke-width="2"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        words: str,
        color: str,
        size: float = 13,
        *,
        bold: bool = False,
        anchor: str = "start",
    ) -> None:
        weight = ' font-weight="600"' if bold else ""
        at = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{color}"{weight}{at}>'
            f"{escape(words)}</text>"
        )

    def svg(self, height: float, font: str = SANS) -> str:
        return self._document(0, self.width, height, font, "")

    def card(self, height: float, theme: Theme, padding: int = 22) -> str:
        """The drawing on its own background, so it stays readable on any page."""
        width, tall = self.width + 2 * padding, height + 2 * padding
        frame = (
            f'<rect x="{0.5 - padding:g}" y="{0.5 - padding:g}" width="{width - 1:g}" '
            f'height="{tall - 1:g}" rx="8" fill="{theme.surface}" stroke="{theme.line}"/>\n  '
        )
        return self._document(-padding, width, tall, SANS, frame)

    def _document(self, start: int, width: float, height: float, font: str, frame: str) -> str:
        body = "\n  ".join(self.parts)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="{start} {start} {width:g} {height:g}" '
            f'width="{width:g}" height="{height:g}" role="img" font-family="{font}">\n'
            f"  <title>{escape(self.title)}</title>\n  {frame}{body}\n</svg>\n"
        )


# Stat tiles ------------------------------------------------------------------------------------


def tiles(numbers: Sequence[tuple[str, str]], theme: Theme, title: str) -> str:
    """A row of headline numbers, each over one line that says what it counts."""
    canvas = Canvas(880, title)
    step = canvas.width / len(numbers)
    for place, (value, label) in enumerate(numbers):
        x = place * step + (16 if place else 0)
        if place:
            canvas.rect(place * step, 14, 1, 72, theme.line)
        canvas.text(x, 50, value, theme.text, 34, bold=True)
        canvas.text(x, 78, label, theme.muted, 13)
    return canvas.card(92, theme)


# Lost records ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """One hundred records and which of them were lost, counted from 1."""

    source: str
    cause: str
    lost: Collection[int]
    what: str
    outcome: str


def lost_records(grids: Sequence[Grid], theme: Theme, title: str) -> str:
    """One square per record, in the order the tool returned them."""
    canvas = Canvas(880, title)
    cell, gap, columns = 15, 3, 10
    step = canvas.width / len(grids)
    canvas.rect(0, 5, 12, 12, theme.quiet, 2)
    canvas.text(18, 16, "In the model request", theme.muted)
    canvas.rect(160, 5, 12, 12, theme.bad, 2)
    canvas.text(178, 16, "Lost on the way", theme.muted)
    for place, grid in enumerate(grids):
        x = place * step
        canvas.text(x, 54, grid.source, theme.text, 14, bold=True)
        canvas.text(x, 73, grid.cause, theme.muted)
        for record in range(1, 101):
            row, column = divmod(record - 1, columns)
            color = theme.bad if record in grid.lost else theme.quiet
            canvas.rect(x + column * (cell + gap), 88 + row * (cell + gap), cell, cell, color, 2)
        canvas.text(x, 292, f"{len(grid.lost)} of 100 {grid.what} lost", theme.text, 14, bold=True)
        canvas.text(x, 311, grid.outcome, theme.muted)
    return canvas.card(316, theme)


# Memory timeline -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Track:
    """What a query found after each event."""

    name: str
    note: str
    found: Sequence[bool]


def memory_timeline(
    events: Sequence[str], tracks: Sequence[Track], theme: Theme, title: str
) -> str:
    """One row per memory, one column per event. A gap in the line is a verified absence."""
    canvas = Canvas(880, title)
    left, top, row = 214, 108, 66
    step = (canvas.width - left - 40) / (len(events) - 1)
    for x, fill, ring, name in (
        (8, theme.mark, theme.mark, "Retrievable"),
        (112, theme.surface, theme.muted, "Absent"),
        (188, theme.bad, theme.bad, "Came back after deletion"),
    ):
        canvas.dot(x, 11, fill, ring)
        canvas.text(x + 13, 16, name, theme.muted)
    for place, event in enumerate(events):
        x = left + place * step
        canvas.rect(x - 0.5, top - 22, 1, row * len(tracks) - 4, theme.line)
        for number, words in enumerate(_wrapped(event, 14)):
            canvas.text(x, 46 + number * 14, words, theme.muted, 11.5, anchor="middle")
    for number, track in enumerate(tracks):
        y = top + number * row
        canvas.text(0, y - 2, track.name, theme.text, 14, bold=True)
        canvas.text(0, y + 16, track.note, theme.muted, 12.5)
        for place, (before, now) in enumerate(zip(track.found, track.found[1:], strict=False)):
            if before and now:
                start = left + place * step
                canvas.line(start, start + step, y, theme.mark, 2)
        for place, now in enumerate(track.found):
            back = now and not all(track.found[:place])
            fill = theme.bad if back else theme.mark if now else theme.surface
            ring = theme.surface if now else theme.muted
            canvas.dot(left + place * step, y, fill, ring)
            if back:
                canvas.text(left + place * step + 12, y + 4.5, "came back", theme.text, bold=True)
    return canvas.card(top + row * len(tracks) - 26, theme)


def _wrapped(words: str, width: int) -> list[str]:
    lines = [""]
    for word in words.split():
        if lines[-1] and len(lines[-1]) + 1 + len(word) > width:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


# Terminal --------------------------------------------------------------------------------------

_INK: Mapping[str, str] = {"31": "#ff7b72", "32": "#56d364", "33": "#e3b341", "2": "#8b949e"}
_PLAIN = "#e6edf3"
_STYLE = re.compile(r"\x1b\[(\d+)m")


def terminal(command: str, output: str) -> str:
    """Terminal output with its own colors. Every character keeps its column in any font."""
    advance, leading, left, top = 7.8, 19.0, 20, 62
    lines = output.splitlines()
    columns = max(len(_STYLE.sub("", line)) for line in lines)
    canvas = Canvas(round(columns * advance + 2 * left), f"Output of {command}")
    height = top + len(lines) * leading + 6
    canvas.rect(0, 0, canvas.width, height, "#30363d", 10)
    canvas.rect(1, 1, canvas.width - 2, height - 2, "#0d1117", 9)
    _run(canvas, left, 30, "$ ", _INK["2"], False, advance)
    _run(canvas, left + 2 * advance, 30, command, _PLAIN, True, advance)
    for number, line in enumerate(lines):
        column, styles = 0, set[str]()
        for place, piece in enumerate(_STYLE.split(line)):
            if place % 2:
                styles = set() if piece == "0" else styles | {piece}
                continue
            ink = next((color for code, color in _INK.items() if code in styles), _PLAIN)
            x, y = left + column * advance, top + number * leading
            _run(canvas, x, y, piece, ink, "1" in styles, advance)
            column += len(piece)
    return canvas.svg(height, MONO)


def _run(
    canvas: Canvas, x: float, y: float, words: str, ink: str, bold: bool, advance: float
) -> None:
    for start, piece in _pieces(words):
        at = x + start * advance
        if piece.startswith("█"):  # drawn, because fonts leave gaps between blocks
            canvas.rect(at, y - 10.5, len(piece) * advance, 12, ink, 2)
            continue
        weight = ' font-weight="700"' if bold else ""
        canvas.parts.append(
            f'<text x="{at:.1f}" y="{y:g}" font-size="13" fill="{ink}"{weight} '
            f'textLength="{len(piece) * advance:.1f}" xml:space="preserve">{escape(piece)}</text>'
        )


def _pieces(words: str) -> Iterable[tuple[int, str]]:
    """Split at symbols and wide gaps, so that nothing after them can shift."""
    for match in re.finditer(r"█+|[^\x00-\x7f–·]|(?:(?!  )[\x00-\x7f–·])+", words):
        piece = match.group()
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            yield match.start() + lead, piece.strip()
