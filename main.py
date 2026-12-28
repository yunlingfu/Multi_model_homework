"""Command-line entry point for the local paper and image library."""

import argparse
import os
import re
import sqlite3
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(os.environ.get("MM_DB", ".multimodal/index.sqlite3")))
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("index_papers", "index_images"):
        commands.add_parser(name).add_argument("directory", type=Path)
    for name in ("add_paper", "organize_papers"):
        cmd = commands.add_parser(name)
        cmd.add_argument("path", type=Path)
        cmd.add_argument("--topics", required=True, help='e.g. "CV,NLP,RL" or "NLP=language models,CV=image detection"')
        cmd.add_argument("--dry-run", action="store_true", help="classify without moving or indexing files")
    for name in ("search_paper", "search_image"):
        cmd = commands.add_parser(name)
        cmd.add_argument("query")
        cmd.add_argument("--top-k", type=int, default=5)
        cmd.add_argument("--files-only", action="store_true")
    args = parser.parse_args()
    if hasattr(args, "query") and (not args.query.strip() or args.top_k < 1):
        parser.error("search requires a non-empty query and a positive --top-k")
    return args


def run(args):
    from library import PDFS, discover, index_images, index_papers, organize, parse_topics
    from models import Models
    from storage import Index

    models = Models()
    with Index(args.db) as index:
        if args.command in {"index_papers", "index_images"}:
            index_files = index_papers if args.command == "index_papers" else index_images
            added, cached, failed = index_files(index, models, args.directory.expanduser().resolve())
            print(f"Indexed: {added} | cached: {cached} | failed: {failed}")
            return int(failed > 0)

        if args.command in {"add_paper", "organize_papers"}:
            path = args.path.expanduser().absolute()
            if args.command == "add_paper":
                if path.is_symlink() or not path.is_file() or path.suffix.lower() not in PDFS:
                    raise ValueError(f"Expected a regular PDF file: {path}")
                path = path.resolve()
                root, paths = path.parent, [path]
            else:
                root = path.resolve()
                paths = discover(root, PDFS)
            topics = parse_topics(args.topics)
            failed = organize(index, models, paths, root, topics, args.dry_run) if paths else 0
            print(f"Processed: {len(paths) - failed} | failed: {failed}")
            return int(failed > 0)

        is_paper = args.command == "search_paper"
        kind, model = ("paper", models.text_id) if is_paper else ("image", models.clip_id)
        if not index.has_model(kind, model):
            command = "index_papers" if is_paper else "index_images"
            raise ValueError(f"No {kind} index for the configured model. Run {command} first.")
        query = models.papers([args.query], query=True)[0] if is_paper else models.image_query(args.query)
        hits = index.search(kind, model, query, args.top_k)
        for rank, (score, path, page, excerpt) in enumerate(hits, 1):
            if args.files_only:
                print(path)
            else:
                location = f" | page {page}" if is_paper else ""
                print(f"{rank}. [{score:.3f}{location}] {path}")
                if excerpt:
                    excerpt = re.sub(r"<latexit\b[^>]*>.*?(?:</latexit>|$)", "", excerpt, flags=re.IGNORECASE)
                    excerpt = "".join(char for char in excerpt if char.isprintable()).strip()
                    if excerpt:
                        print(f"   {excerpt[:210]}{'…' if len(excerpt) > 210 else ''}")
        if not hits and not args.files_only:
            print("No indexed files are currently accessible.")
        return 0


def main():
    args = parse_args()
    try:
        return run(args)
    except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
