"""Generate a dialogue story from a phrase collection/deck and publish it.

The story is written in English by the LLM, saved locally as JSON, then
translated, voiced and published for the given language pair. The story
index pages are rebuilt afterwards so the new story is listed.

Examples:
    python scripts/generate_story.py VERBS Pack01
    python scripts/generate_story.py VERBS Pack02 --target fr-FR --level beginner
    python scripts/generate_story.py VERBS Pack01 --title "Mum's Birthday"
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from llm_tools.story_generation import generate_story
from models import get_language
from phrases.search import get_phrases_by_collection
from phrases.utils import generate_phrase_hash
from storage import sanitize_path_component
from story import Story, _story_exists
from story_index import update_indexes
from utils import save_json

STORIES_DIR = SRC_DIR.parent / "data" / "stories"
MAX_TITLE_SUFFIX = 20


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Generate a story from a phrase collection/deck and publish it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("collection", help="Phrase collection, e.g. VERBS")
    parser.add_argument("deck", help="Deck within the collection, e.g. Pack01")
    parser.add_argument("--source", default="en-GB", help="Source language tag")
    parser.add_argument("--target", default="sv-SE", help="Target language tag")
    parser.add_argument("--level", default="intermediate", help="Learner level")
    parser.add_argument("--length", default="45 seconds", help="Length per story part")
    parser.add_argument(
        "--title", default=None, help="Use this title instead of the generated one"
    )
    return parser.parse_args(argv)


def unique_title(title: str) -> str:
    """Return a title not already used by a story in Firestore.

    Appends " (2)", " (3)", ... if the title is taken.

    Args:
        title: Preferred story title.

    Returns:
        The first available title.

    Raises:
        RuntimeError: If no free title is found within MAX_TITLE_SUFFIX attempts.
    """
    candidate = title
    for n in range(2, MAX_TITLE_SUFFIX + 2):
        if not _story_exists(generate_phrase_hash(candidate)):
            return candidate
        candidate = f"{title} ({n})"
    raise RuntimeError(f"Could not find an unused title based on '{title}'")


def main(argv: Optional[List[str]] = None) -> int:
    """Generate, save and publish a story.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Process exit code.
    """
    args = parse_args(argv)

    # Fail fast on bad input before spending an LLM call.
    try:
        source = get_language(args.source)
        target = get_language(args.target)
    except ValueError as e:
        print(f"Invalid language tag: {e}", file=sys.stderr)
        return 2

    if args.title and _story_exists(generate_phrase_hash(args.title)):
        print(f"A story titled '{args.title}' already exists.", file=sys.stderr)
        return 1

    phrases = get_phrases_by_collection(args.collection, args.deck)
    if not phrases:
        print(f"No phrases found for {args.collection}/{args.deck}.", file=sys.stderr)
        return 1
    print(f"Using {len(phrases)} phrases from {args.collection}/{args.deck}")

    generated_title, summary, dialogue = generate_story(
        phrase_list=phrases,
        learner_level=args.level,
        story_length=args.length,
    )
    title = args.title or unique_title(generated_title)
    print(f"Title:   {title}")
    print(f"Summary: {summary}")

    file_stem = sanitize_path_component(f"{args.collection}-{args.deck}-{title}")
    story_file = STORIES_DIR / f"{file_stem}-story.json"
    save_json(dialogue, str(story_file))
    print(f"Saved dialogue to {story_file}")

    story = Story.create(
        title=title,
        summary=f"{args.level.capitalize()} story. {summary}",
        story_dialogue=dialogue,
        collection=args.collection,
        deck=args.deck,
    )

    print(f"Publishing {source.to_tag()} -> {target.to_tag()}...")
    url = story.publish_story(source_language=source, target_language=target)
    print(f"Published. Story key: {story.key}")
    if url:
        print(f"Public URL: {url}")

    print("Updating story index pages...")
    update_indexes()
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
