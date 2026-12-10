"""Dependency-light demo GIF renderer: runs the real CLI, then animates the captured output
(typed command + scrolling output) with Pillow. Fallback when vhs/agg are not installed."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "demo.gif"
COLS, ROWS = 100, 34
FONT_SIZE = 15
BG, FG, PROMPT, ACCENT, OK, WARN = (24, 24, 37), (205, 214, 244), (137, 180, 250), (203, 166, 247), (166, 227, 161), (249, 226, 175)

COMMANDS = [
    'lcc ask "Our UP shop employees can only work 8 hours a day and overtime is capped at 50 hours a quarter, right?" --trace --fault-rate 1.0',
    'lcc ask "An employee earning Rs 19,000 per month: is ESIC applicable and what are the contributions?"',
    "lcc extract data/samples/up_se_amendment_2025_summary.txt",
]


def font() -> ImageFont.FreeTypeFont:
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/System/Library/Fonts/Menlo.ttc",
              "/Library/Fonts/Courier New.ttf", "C:/Windows/Fonts/consola.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, FONT_SIZE)
    return ImageFont.load_default()


def capture(cmd: str) -> list[str]:
    env = {**os.environ, "COLUMNS": str(COLS), "TERM": "dumb", "NO_COLOR": "1"}
    out = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, env=env).stdout
    lines = out.splitlines()
    if cmd.startswith("lcc extract"):  # keep the diff table, not the full JSON
        lines = lines[: next((i for i, l in enumerate(lines) if l.startswith("{")), len(lines))]
    return [l[:COLS] for l in lines]


def colour(line: str):
    if line.startswith("$ "):
        return PROMPT
    if "SUPPORTED" in line or "Verification" in line:
        return OK
    if "superseded" in line.lower() or "UNSUPPORTED=1" in line or "Verifier loop" in line:
        return WARN
    if line.strip().startswith(("###", "Central law", "State law", "Caveats", "Deterministic", "What changed")):
        return ACCENT
    return FG


def render(screen: list[str], f, cw: int, lh: int) -> Image.Image:
    img = Image.new("RGB", (cw * COLS + 30, lh * ROWS + 40), BG)
    d = ImageDraw.Draw(img)
    for x, c in ((14, (243, 139, 168)), (34, (249, 226, 175)), (54, (166, 227, 161))):
        d.ellipse([x, 10, x + 12, 22], fill=c)
    for i, line in enumerate(screen[-ROWS:]):
        d.text((15, 32 + i * lh), line, font=f, fill=colour(line))
    return img


def main() -> None:
    f = font()
    cw = int(f.getlength("M")) or 9
    lh = FONT_SIZE + 4
    frames, durations, screen = [], [], []
    subprocess.run([sys.executable, "-m", "lcc.cli", "ingest"], cwd=ROOT, capture_output=True)
    for cmd in COMMANDS:
        out = capture(cmd)
        shown = f"$ {cmd}"
        wrapped = [shown[i:i + COLS] for i in range(0, len(shown), COLS)]
        for k in range(0, len(shown) + 1, 6):  # typing
            part = shown[:k]
            frames.append(render(screen + [part[i:i + COLS] for i in range(0, max(1, len(part)), COLS)], f, cw, lh))
            durations.append(40)
        screen += wrapped
        for i in range(0, len(out), 3):  # scroll output
            screen += out[i:i + 3]
            frames.append(render(screen, f, cw, lh))
            durations.append(90)
        durations[-1] = 2600
        screen += [""]
    OUT.parent.mkdir(exist_ok=True)
    frames = [fr.convert("P", palette=Image.Palette.ADAPTIVE, colors=32) for fr in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {OUT} ({len(frames)} frames, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
