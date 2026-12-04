#!/usr/bin/env python3
"""Quality upscaler for pictures (Real-ESRGAN via spandrel, CPU, no API key).

Default model is RealESRGAN_x4plus_anime_6B, tuned for flat cartoon art: it keeps
outlines crisp and flattens the blotchy texture small diffusion models leave. Use
--model photo (RealESRGAN_x4plus) for real photos. The image is upscaled 4x in tiles
(bounded memory), then resized to the target with LANCZOS, which supersamples it.

Library use:   from upscale_quality import load, upscale_to
CLI:           python scripts/upscale_quality.py in.png [more.png ...] --size 1080x1920 [--model photo]
               (overwrites in place unless --out-dir is given)
"""
import argparse
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

RELEASES = "https://github.com/xinntao/Real-ESRGAN/releases/download"
MODELS = {
    "cartoon": f"{RELEASES}/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "photo": f"{RELEASES}/v0.1.0/RealESRGAN_x4plus.pth",
}
CACHE = Path(os.path.expanduser("~/.cache/upscaler"))
TILE, PAD = 256, 16


def load(kind: str = "cartoon"):
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    url = MODELS[kind]
    path = CACHE / url.rsplit("/", 1)[1]
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {path.name}")
        urllib.request.urlretrieve(url, path)
    model = ModelLoader().load_from_file(str(path))
    assert isinstance(model, ImageModelDescriptor)
    torch.set_num_threads(os.cpu_count() or 4)
    return model.eval()


def _upscale4(model, image: Image.Image) -> Image.Image:
    """Run the model over overlapping tiles so large inputs fit in memory."""
    import torch

    s = model.scale
    x = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = x.shape
    out = np.zeros((h * s, w * s, 3), dtype=np.float32)
    with torch.no_grad():
        for y0 in range(0, h, TILE):
            for x0 in range(0, w, TILE):
                y1, x1 = min(y0 + TILE, h), min(x0 + TILE, w)
                py0, px0 = max(y0 - PAD, 0), max(x0 - PAD, 0)
                py1, px1 = min(y1 + PAD, h), min(x1 + PAD, w)
                t = torch.from_numpy(x[py0:py1, px0:px1]).permute(2, 0, 1).unsqueeze(0)
                r = model(t).clamp(0, 1)[0].permute(1, 2, 0).numpy()
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[y0 * s:y1 * s, x0 * s:x1 * s] = r[oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s]
    return Image.fromarray((out * 255.0).round().astype(np.uint8))


def upscale_to(model, image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Upscale 4x (repeating while still smaller than the target), crop to the target's
    aspect ratio, resize to exactly `size`, and apply a light unsharp mask."""
    tw, th = size
    img = image.convert("RGB")
    while img.width < tw or img.height < th:
        img = _upscale4(model, img)
    w, h = img.size
    if w * th > h * tw:
        nw = round(h * tw / th)
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    elif w * th < h * tw:
        nh = round(w * th / tw)
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    img = img.resize(size, Image.LANCZOS)
    return img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=60, threshold=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--model", choices=sorted(MODELS), default="cartoon")
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x"))

    model = load(args.model)
    for f in args.images:
        src = Path(f)
        dst = Path(args.out_dir) / src.name if args.out_dir else src
        dst.parent.mkdir(parents=True, exist_ok=True)
        upscale_to(model, Image.open(src), size).save(dst)
        print(f"upscaled {dst}")


if __name__ == "__main__":
    main()
