"""Parallel preparation of full CASIA-HWDB 1.0/1.1/1.2 datasets into GlyphStore v1 format."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import struct

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageFont

from .image import normalize_image, render_character


def _iter_gnt_lenient(path: Path):
    """Like glyphprep.gnt.iter_gnt, but yields (char, None) for 0x0 empty records (size=10)."""
    with path.open("rb") as stream:
        file_size = path.stat().st_size
        while stream.tell() < file_size:
            offset = stream.tell()
            header = stream.read(10)
            if len(header) != 10:
                raise ValueError(f"{path}:{offset}: truncated GNT header")
            size, label, width, height = struct.unpack("<I2sHH", header)
            if size != 10 + width * height or size > file_size - offset:
                raise ValueError(f"{path}:{offset}: invalid GNT dimensions/record size")
            try:
                character = label.decode("gbk").rstrip("\x00")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{offset}: invalid GBK label {label.hex()}") from exc
            if width == 0 or height == 0:
                yield character, None
                continue
            bitmap = stream.read(width * height)
            yield character, Image.frombytes("L", (width, height), bitmap)


def _process_one_gnt(
    task: tuple[int, Path, str],
    out_dir: Path,
    image_size: int,
    margin: int,
    min_characters: int,
    supported: frozenset[int],
):
    file_number, path, source_tag = task
    images, chars, seen = [], [], set()
    skipped = {"non_cjk": 0, "missing_font": 0, "blank": 0, "duplicate_character": 0, "small_writer": 0}
    for character, image in _iter_gnt_lenient(path):
        if image is None:
            skipped["blank"] += 1
            continue
        if len(character) != 1 or not 0x4E00 <= ord(character) <= 0x9FFF:
            skipped["non_cjk"] += 1
            continue
        if ord(character) not in supported:
            skipped["missing_font"] += 1
            continue
        if character in seen:
            skipped["duplicate_character"] += 1
            continue
        try:
            normalized = normalize_image(image, image_size, margin)
        except ValueError:
            skipped["blank"] += 1
            continue
        seen.add(character)
        images.append(normalized)
        chars.append(character)

    if len(images) < min_characters:
        skipped["small_writer"] += 1
        return None, skipped

    relative = f"writers/{file_number:05d}.npy"
    output_file = out_dir / relative
    arr = np.stack(images)
    np.save(output_file, arr)
    sha = hashlib.sha256(output_file.read_bytes()).hexdigest()
    return {
        "id": path.stem,
        "file": relative,
        "chars": chars,
        "sha256": sha,
        "source": source_tag,
    }, skipped


def prepare(args):
    if args.image_size < 4 or not 0 <= args.margin < args.image_size / 2:
        raise ValueError("invalid image-size or margin")
    if args.min_characters < 2:
        raise ValueError("min-characters must be at least 2")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("output must be a new or empty directory; refusing to overwrite")

    all_files: list[tuple[Path, str]] = []
    for root in args.gnt_dirs:
        found = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".gnt")
        for p in found:
            tag = p.parent.name if p.parent != root else root.name
            all_files.append((p, tag))

    if len(all_files) < 2:
        raise ValueError("need at least two GNT files")
    stems = [p.stem for p, _ in all_files]
    if len(set(stems)) != len(stems):
        seen_stems = set()
        dups = sorted({s for s in stems if s in seen_stems or seen_stems.add(s)})
        raise ValueError(f"duplicate GNT stems found ({len(dups)}): {dups[:10]}")

    with TTFont(str(args.font), fontNumber=args.font_index) as metadata:
        supported = frozenset(metadata.getBestCmap() or {})

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "writers").mkdir()

    tasks = [(i, p, tag) for i, (p, tag) in enumerate(all_files)]
    worker_fn = partial(
        _process_one_gnt,
        out_dir=args.output,
        image_size=args.image_size,
        margin=args.margin,
        min_characters=args.min_characters,
        supported=supported,
    )

    total_skipped = {"non_cjk": 0, "missing_font": 0, "blank": 0,
                     "duplicate_character": 0, "small_writer": 0}
    raw_writers = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, (entry, sk) in enumerate(pool.map(worker_fn, tasks, chunksize=4), start=1):
            for k, v in sk.items():
                total_skipped[k] += v
            if entry is not None:
                raw_writers.append(entry)
            if idx % 100 == 0 or idx == len(tasks):
                print(f"processed {idx}/{len(tasks)} GNT files ({len(raw_writers)} valid writers)", flush=True)

    if len(raw_writers) < 2:
        raise ValueError("fewer than two usable writers")

    # Build global character vocabulary & render standards.npy once.
    characters: list[str] = []
    char_to_index: dict[str, int] = {}
    for entry in raw_writers:
        labels = []
        for ch in entry.pop("chars"):
            if ch not in char_to_index:
                char_to_index[ch] = len(characters)
                characters.append(ch)
            labels.append(char_to_index[ch])
        entry["labels"] = labels

    font = ImageFont.truetype(str(args.font), args.image_size * 4, index=args.font_index)
    standards = []
    for ch in characters:
        try:
            standards.append(render_character(ch, font, args.image_size, args.margin))
        except ValueError as exc:
            raise RuntimeError(f"failed to render standard glyph for {ch!r}") from exc
    np.save(args.output / "standards.npy", np.stack(standards))

    # Split preserving existing val/train writers when --keep-val-from is provided.
    by_id = {w["id"]: w for w in raw_writers}
    keep_val_ids: list[str] = []
    old_train_ids: set[str] = set()
    if args.keep_val_from is not None:
        old_manifest = json.loads(args.keep_val_from.read_text(encoding="utf-8"))
        for ow in old_manifest["writers"]:
            if ow["split"] == "val":
                keep_val_ids.append(ow["id"])
            else:
                old_train_ids.add(ow["id"])
        missing = [wid for wid in keep_val_ids if wid not in by_id]
        if missing:
            raise ValueError(f"preserved val writers missing from GNT dirs: {missing}")

    new_ids = sorted(wid for wid in by_id if wid not in set(keep_val_ids) and wid not in old_train_ids)
    random.Random(args.seed).shuffle(new_ids)
    need_extra = max(0, args.val_total - len(keep_val_ids))
    if need_extra > len(new_ids):
        raise ValueError(f"need {need_extra} new val writers, only {len(new_ids)} new writers available")
    extra_val_ids = sorted(new_ids[:need_extra])
    val_set = set(keep_val_ids) | set(extra_val_ids)

    ordered_writers = []
    for wid in keep_val_ids:
        w = by_id[wid]
        w["split"] = "val"
        ordered_writers.append(w)
    for wid in extra_val_ids:
        w = by_id[wid]
        w["split"] = "val"
        ordered_writers.append(w)
    for wid in sorted(wid for wid in by_id if wid not in val_set):
        w = by_id[wid]
        w["split"] = "train"
        ordered_writers.append(w)

    manifest = {
        "version": 1,
        "image_size": args.image_size,
        "margin": args.margin,
        "normalization": "white=+1, black=-1; tight crop, aspect-fit, centered",
        "font_name": args.font.name,
        "font_index": args.font_index,
        "font_sha256": hashlib.sha256(args.font.read_bytes()).hexdigest(),
        "standards_sha256": hashlib.sha256((args.output / "standards.npy").read_bytes()).hexdigest(),
        "seed": args.seed,
        "characters": characters,
        "writers": ordered_writers,
        "skipped": total_skipped,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    total_images = sum(len(w["labels"]) for w in ordered_writers)
    print(
        f"Prepared {sum(w['split'] == 'train' for w in ordered_writers)} train / "
        f"{sum(w['split'] == 'val' for w in ordered_writers)} val writers; "
        f"{len(characters)} characters; {total_images} images. Skipped: {total_skipped}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gnt-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--keep-val-from", type=Path, default=None)
    parser.add_argument("--val-total", type=int, default=50)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--font-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--margin", type=int, default=4)
    parser.add_argument("--min-characters", type=int, default=5)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
