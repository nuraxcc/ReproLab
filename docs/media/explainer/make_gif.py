"""Builds docs/media/how-it-works.gif from frames written by capture.mjs (needs Pillow)."""

import sys
from pathlib import Path

from PIL import Image, ImageChops

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
fps = int(sys.argv[3]) if len(sys.argv) > 3 else 12
step = round(1000 / fps)
paths = sorted(src.glob("f*.png"))
frames: list[Image.Image] = []
durations: list[int] = []
prev = None
for path in paths:
    img = Image.open(path).convert("RGB")
    if prev is not None and ImageChops.difference(img, prev).getbbox() is None:
        durations[-1] += step  # одинаковые кадры склеиваем, чтобы GIF был меньше
        continue
    frames.append(img)
    durations.append(step)
    prev = img
durations[-1] += 2500  # финальный кадр держим дольше

# одна общая палитра по нескольким ключевым кадрам, чтобы цвета не «прыгали»
keys = [frames[int(i * (len(frames) - 1) / 5)] for i in range(6)]
sheet = Image.new("RGB", (keys[0].width, keys[0].height * len(keys)))
for i, k in enumerate(keys):
    sheet.paste(k, (0, i * k.height))
palette = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
quant = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
quant[0].save(
    dst, save_all=True, append_images=quant[1:], duration=durations, loop=0, optimize=True
)
kb = round(dst.stat().st_size / 1024)
print(f"{len(frames)} frames, {kb} KB, {sum(durations) / 1000:.1f} s")
