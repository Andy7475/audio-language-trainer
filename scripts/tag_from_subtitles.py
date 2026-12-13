"""Tag existing phrases from subtitle (.srt) files and sync the tag into Anki.

Command-line version of notebooks 11 (subtitles) and 13 (tag + Anki sync):

1. Read one .srt file, or every .srt file in a folder, and clean the lines
   (CC info removed, duplicates dropped).
2. Find the minimum set of existing Firestore phrases whose target-language
   translation covers the subtitle vocabulary, and add --tag to them.
3. Sync that tag into the live Anki collection (a backup is taken first).
   Anki Desktop must be closed.
4. Print the vocab that no existing phrase covers, and optionally save it
   as JSON with -o/--output (same shape as a vocab_dict, ready for
   generate_phrases_from_vocab_dict).

Examples:
    python scripts/tag_from_subtitles.py data/subtitles/xmas2026 \
        --target_language sv-SE --tag tv_series::xmas2026 -o data/xmas2026_missing.json
    python scripts/tag_from_subtitles.py data/subtitles/xmas2026/0.srt \
        --target_language sv-SE --tag tv_series::xmas2026 --dry_run
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from anki_sync import sync_tag_to_anki  # noqa: E402
from connections.anki_collection import (  # noqa: E402
    close_anki_collection,
    get_anki_collection,
)
from models import get_language  # noqa: E402
from phrases.search import add_tags_from_text  # noqa: E402
from subtitles import process_subtitles, read_subtitles  # noqa: E402


def find_srt_files(input_path: Path) -> List[Path]:
    """Return the .srt files at *input_path* (a single file or a folder).

    Args:
        input_path: Path to an .srt file or a folder containing .srt files.

    Returns:
        Sorted list of .srt file paths.

    Raises:
        FileNotFoundError: If the path does not exist or holds no .srt files.
    """
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(input_path.glob("*.srt"))
        if files:
            return files
        raise FileNotFoundError(f"No .srt files found in folder: {input_path}")
    raise FileNotFoundError(f"Path not found: {input_path}")


def extract_unique_lines(srt_files: List[Path], language_code: str) -> List[str]:
    """Read and clean subtitle files, returning unique lines in order.

    Args:
        srt_files: Subtitle files to read.
        language_code: Language code passed to process_subtitles.

    Returns:
        Unique cleaned subtitle lines across all files.
    """
    unique_lines: List[str] = []
    seen = set()
    for srt_file in srt_files:
        try:
            subs = read_subtitles(str(srt_file))
        except (OSError, UnicodeDecodeError) as e:
            print(f"Skipping {srt_file.name}: could not read ({e})")
            continue
        print(f"{srt_file.name}: {len(subs)} entries")
        for line in process_subtitles(subs, language_code=language_code):
            if line not in seen:
                seen.add(line)
                unique_lines.append(line)
    return unique_lines


def sync_to_anki(
    tag: str, source_language: str, target_language: str, dry_run: bool
) -> None:
    """Sync a Firestore tag into the live Anki collection.

    Takes an Anki backup before writing unless *dry_run* is True.

    Args:
        tag: Firestore tag to sync.
        source_language: BCP-47 source language tag.
        target_language: BCP-47 target language tag.
        dry_run: If True, report changes without writing.
    """
    col = get_anki_collection()
    try:
        if not dry_run:
            backup_folder = str(
                Path(os.environ["ANKI_COLLECTION_PATH"]).parent / "backups"
            )
            os.makedirs(backup_folder, exist_ok=True)
            col.create_backup(
                backup_folder=backup_folder, force=True, wait_for_completion=True
            )
        report = sync_tag_to_anki(
            col, tag, source_language, target_language, dry_run=dry_run
        )
        print(report.summary())
        for result in report.results:
            print(" ", result)
    finally:
        close_anki_collection()


def save_vocab_dict(vocab_dict: Dict[str, List[str]], output_path: Path) -> None:
    """Save a vocab_dict as UTF-8 JSON (non-ASCII characters kept readable).

    Args:
        vocab_dict: Dict with 'verbs' and 'vocab' lists.
        output_path: Destination file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(vocab_dict, f, indent=2, ensure_ascii=False)
    print(f"Saved missing vocab dict to {output_path}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Tag the minimum covering phrases for subtitle files and sync the tag to Anki."
    )
    parser.add_argument("input", type=Path, help="An .srt file or a folder of .srt files")
    parser.add_argument(
        "--target_language", default="sv-SE", help="BCP-47 tag of the subtitles, e.g. sv-SE"
    )
    parser.add_argument("--tag", required=True, help="Tag to add, e.g. tv_series::xmas2026")
    parser.add_argument(
        "--source_language", default="en-GB", help="BCP-47 source language (default en-GB)"
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="Save the missing vocab dict as JSON here"
    )
    parser.add_argument(
        "--min_occurrences",
        type=int,
        default=3,
        help="Minimum times a word must appear to count (default 3)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Write nothing to Firestore or Anki; only report what would happen",
    )
    parser.add_argument(
        "--skip_anki", action="store_true", help="Tag Firestore only; do not sync to Anki"
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Run the subtitle -> Firestore tag -> Anki sync pipeline."""
    args = parse_args(argv)
    target = get_language(args.target_language)
    source = get_language(args.source_language)

    try:
        srt_files = find_srt_files(args.input)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1

    print(f"Reading {len(srt_files)} subtitle file(s)")
    lines = extract_unique_lines(srt_files, target.language)
    if not lines:
        print("Error: no subtitle text found.")
        return 1
    print(f"{len(lines)} unique lines\n")

    _, missing = add_tags_from_text(
        text=" ".join(lines),
        target_language=target,
        tags=args.tag,
        source_language=source,
        min_occurrences=args.min_occurrences,
        dry_run=args.dry_run,
    )

    if not args.skip_anki:
        print("\nSyncing tag to Anki" + (" (dry run)" if args.dry_run else ""))
        if args.dry_run:
            print("Note: in a dry run Firestore was not tagged, so Anki sees only tags already there.")
        sync_to_anki(args.tag, source.to_tag(), target.to_tag(), args.dry_run)

    print("\nMissing vocab dict:")
    print(json.dumps(missing, indent=2, ensure_ascii=False))
    if args.output:
        save_vocab_dict(missing, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
