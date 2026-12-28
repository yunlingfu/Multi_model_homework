"""Extract, index, classify and archive local files."""

import os
import re
import sys
from pathlib import Path, PureWindowsPath

from pypdf import PdfReader
from pypdf.errors import PdfReadError


PDFS = {".pdf"}
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
TOPICS = {
    "cv": "Computer vision: image recognition, object detection, image segmentation, visual representation learning",
    "nlp": "Natural language processing: language generation, text-only language models, text retrieval, question answering",
    "rl": "Reinforcement learning: reward, value function, policy learning and control",
    "multimodal": "Vision-language learning: image-text alignment, natural language supervision for vision, contrastive pretraining, visual question answering",
    "generation": "Generative models: diffusion, flow matching, image synthesis and video synthesis",
    "robotics": "Embodied intelligence: robot manipulation, navigation, vision-language-action models",
}


def discover(root, extensions):
    if not root.is_dir():
        raise ValueError(f"Directory not found: {root}")
    return sorted(path for path in root.rglob("*")
                  if path.suffix.lower() in extensions and not path.is_symlink() and path.is_file())


def fingerprint(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def paper_parts(path):
    parts = []
    with path.open("rb") as stream:
        reader = PdfReader(stream)
        if reader.is_encrypted:
            raise ValueError("password-protected PDF")
        for page_num, page in enumerate(reader.pages, 1):
            text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
            if not text:
                continue
            start = 0
            while start < len(text):
                end = min(start + 1100, len(text))
                if end < len(text):
                    boundary = text.rfind(" ", start + 850, end)
                    if boundary != -1:
                        end = boundary
                parts.append((page_num, text[start:end].strip()))
                if end == len(text):
                    break
                start = end - 160
    if not parts:
        raise ValueError("no extractable text (scanned PDFs require OCR first)")
    return parts


def paper_data(index, models, path, stamp):
    current = index.current("paper", path, models.text_id, stamp)
    if current:
        return index.get(current[0])
    parts = paper_parts(path)
    return parts, models.papers([text for _, text in parts])


def index_papers(index, models, root):
    added = skipped = failed = 0
    paths = discover(root, PDFS)
    for position, path in enumerate(paths, 1):
        try:
            stamp = fingerprint(path)
            if index.current("paper", path, models.text_id, stamp):
                skipped += 1
                continue
            if sys.stderr.isatty():
                print(f"[{position}/{len(paths)}] Indexing {path.name}", file=sys.stderr)
            parts, vectors = paper_data(index, models, path, stamp)
            with index.db:
                if fingerprint(path) != stamp:
                    raise ValueError("file changed during indexing; retry")
                index.save("paper", path, models.text_id, stamp, parts, vectors)
            added += 1
        except (OSError, ValueError, PdfReadError) as exc:
            print(f"Skipped {path.name}: {exc}")
            failed += 1
    index.prune("paper", root)
    return added, skipped, failed


def index_images(index, models, root):
    added = skipped = failed = 0
    files = discover(root, IMAGES)
    for start in range(0, len(files), 16):
        batch = []
        for path in files[start:start + 16]:
            try:
                stamp = fingerprint(path)
                if index.current("image", path, models.clip_id, stamp):
                    skipped += 1
                    continue
                batch.append((path, stamp, models.read_image(path)))
            except (OSError, ValueError) as exc:
                print(f"Skipped {path.name}: {exc}")
                failed += 1
        if not batch:
            continue
        vectors = models.images([image for _, _, image in batch])
        with index.db:
            for (path, stamp, _), vector in zip(batch, vectors):
                try:
                    if fingerprint(path) != stamp:
                        raise ValueError("file changed during indexing; retry")
                except (OSError, ValueError) as exc:
                    print(f"Skipped {path.name}: {exc}")
                    failed += 1
                    continue
                index.save("image", path, models.clip_id, stamp, [(None, "")], [vector])
                added += 1
    index.prune("image", root)
    return added, skipped, failed


def parse_topics(value):
    topics = {}
    seen = set()
    for item in value.split(","):
        name, _, description = item.partition("=")
        name = name.strip()
        key = name.casefold()
        if (not name or name in {".", ".."} or name.endswith(".") or key in seen
                or any(c in name for c in '/\\:*?"<>|') or any(ord(c) < 32 for c in name)
                or PureWindowsPath(name).is_reserved()):
            raise ValueError(f"Invalid or duplicate topic name: {name!r}")
        seen.add(key)
        topics[name] = description.strip() or TOPICS.get(key, name)
    return topics


def move_unique(source, directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / source.name
    suffix = 2
    while True:
        try:
            os.link(source, target)
            break
        except FileExistsError:
            target = directory / f"{source.stem} ({suffix}){source.suffix}"
            suffix += 1
    try:
        source.unlink()
    except OSError:
        target.unlink()
        raise
    return target


def organize(index, models, paths, root, topics, dry_run):
    topic_vectors = models.papers(list(topics.values()), query=True)
    names = list(topics)
    failed = 0
    for source in paths:
        try:
            stamp = fingerprint(source)
            parts, vectors = paper_data(index, models, source, stamp)
            # The title and abstract usually occupy the first two passages.
            scores = (vectors[:2] @ topic_vectors.T).mean(axis=0)
            selected = int(scores.argmax())
            directory = root / names[selected]
            if directory.is_symlink():
                raise ValueError(f"topic directory is a symbolic link: {directory}")
            target = directory / source.name
            if not dry_run:
                target = source
                try:
                    with index.db:
                        index.db.execute("BEGIN IMMEDIATE")
                        if fingerprint(source) != stamp:
                            raise ValueError("file changed during classification; retry")
                        if source.parent != directory:
                            target = move_unique(source, directory)
                        index.save("paper", target, models.text_id, stamp, parts, vectors)
                        if target != source:
                            index.delete("paper", source)
                except Exception:
                    if target != source:
                        os.link(target, source)
                        target.unlink()
                    raise
            prefix = "Would archive" if dry_run else "Archived"
            print(f"{prefix} {source.name} -> {target.relative_to(root)}  ({scores[selected]:.3f})")
        except (OSError, ValueError, PdfReadError) as exc:
            print(f"Skipped {source.name}: {exc}")
            failed += 1
    return failed
