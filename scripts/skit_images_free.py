#!/usr/bin/env python3
"""Make missing skit character/location pictures with imagee-human's free model.

Uses the SDXS-512 one-step model and upscaler helpers from imagee-human's
generate.py (CPU, no API key). Prompts put the subject FIRST and stay short:
the model's text encoder only reads ~77 tokens, and a long style preamble
pushed the subject out and produced face collages.

Writes the same paths generate_keyframes.py loads:
    assets/skit/<niche>/characters/<id>.png   one character, full body, plain background
    assets/skit/<niche>/locations/<id>.png    empty background, no people

Usage (from the Auto-Video-Flows root, imagee-human cloned next to it):
    python scripts/skit_images_free.py --imagee ../imagee-human [--regenerate] [--dry-run]
"""
import argparse
import json
import os
import re
import zlib
import sys
from pathlib import Path

SIZE = (1080, 1920)
CHAR_TAIL = ("one person only, full body standing, front view, centered, "
             "plain white background, flat 2D cartoon, thick black outlines, flat colors")
LOC_TAIL = ("empty, no people, no text, flat 2D cartoon background illustration, "
            "thick black outlines, flat colors, soft natural light")


def short(text: str, words: int) -> str:
    return " ".join(re.sub(r"\s+", " ", text).split(" ")[:words]).rstrip(",.")


def jobs(root: Path, regenerate: bool):
    for cfg in sorted((root / "config/niches").glob("*.json")):
        skit = json.loads(cfg.read_text(encoding="utf-8")).get("skit") or {}
        out = root / "assets/skit" / cfg.stem
        for cid, m in (skit.get("cast") or {}).items():
            look = m.get("look", cid.replace("_", " ")) if isinstance(m, dict) else str(m)
            yield out / "characters" / f"{cid}.png", f"{short(look, 45)}, {CHAR_TAIL}", "char"
        for lid, desc in (skit.get("locations") or {}).items():
            desc = desc.get("description", lid) if isinstance(desc, dict) else str(desc)
            yield out / "locations" / f"{lid}.png", f"{short(desc, 40)}, {LOC_TAIL}", "loc"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagee", required=True, help="path to an imagee-human checkout")
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    root = Path.cwd()
    # Pictures this script made; --regenerate only remakes these, never hand-made/OpenAI ones.
    ledger = root / "assets/skit/free_model_images.txt"
    ours = set(ledger.read_text().split()) if ledger.exists() else set()
    todo = [j for j in jobs(root, args.regenerate)
            if not j[0].exists() or (args.regenerate and str(j[0].relative_to(root)) in ours)]
    if args.dry_run or not todo:
        for p, prompt, _ in todo:
            print(f"{p.relative_to(root)}\n  {prompt}")
        print(f"{len(todo)} to make")
        return

    sys.path.insert(0, str(Path(args.imagee).resolve()))
    import torch
    from diffusers import StableDiffusionPipeline
    from generate import MODEL, plan_size
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from upscale_quality import load as load_upscaler, upscale_to

    torch.set_num_threads(os.cpu_count() or 4)
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    width, height, _ = plan_size(SIZE)
    upscaler = load_upscaler("cartoon")  # Real-ESRGAN anime 4x, then supersampled down

    made = []
    for i, (path, prompt, kind) in enumerate(todo):
        # Seed per file name, so remaking one picture never changes the others.
        seed = args.seed + zlib.crc32(str(path.relative_to(root)).encode()) % 100000
        gen = torch.Generator("cpu").manual_seed(seed)
        img = pipe(prompt, num_inference_steps=1, guidance_scale=0,
                   width=width, height=height, generator=gen).images[0]
        img = upscale_to(upscaler, img, SIZE)
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
        made.append(str(path.relative_to(root)))
        print(f"saved {path.relative_to(root)}")
    Path("build").mkdir(exist_ok=True)
    ledger.write_text("\n".join(sorted(ours | set(made))) + "\n", encoding="utf-8")
    Path("build/skit_images_made.txt").write_text("\n".join(made) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
