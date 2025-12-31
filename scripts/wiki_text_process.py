import os
from typing import Dict, Union

import mwparserfromhell
import requests

UNWANTED_SECTIONS = {
    "references",
    "see also",
    "external links",
    "further reading",
    "bibliography",
    "notes",
    "sources",
}


def fetch_and_clean_wikitext(
    title: str,
    lang: str = "en",
    keep_sections: bool = True,
) -> Union[str, Dict[str, str]]:
    """
    Fetch raw Wikipedia wikitext and clean it for RAG ingestion.

    Args:
        title: Wikipedia page title (e.g. "Leslie_Cheung")
        lang: Language code
        keep_sections: If True, return {section_title: clean_text}
                       If False, return full clean text as a string

    Returns:
        Cleaned text (str or dict)
    """
    # ------------------------------------------------------------
    # 1) Fetch raw wikitext
    # ------------------------------------------------------------
    url = f"https://{lang}.wikipedia.org/w/index.php"
    params = {
        "title": title,
        "action": "raw",
    }

    headers = {"User-Agent": "rag-ingestion/0.1 (contact: example@email.com)"}

    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    wikitext = resp.text

    # ------------------------------------------------------------
    # 2) Parse wikitext
    # ------------------------------------------------------------
    wikicode = mwparserfromhell.parse(wikitext)

    # ------------------------------------------------------------
    # 3) Remove unwanted templates (infoboxes, citations, navboxes)
    # ------------------------------------------------------------
    for template in list(wikicode.filter_templates(recursive=True)):
        name = str(template.name).strip().lower()

        if (
            name.startswith("infobox")
            or name.startswith("cite")
            or name.startswith("citation")
            or name.startswith("navbox")
            or name.startswith("authority control")
            or name.startswith("reflist")
            or name == "citation needed"
        ):
            try:
                wikicode.remove(template)
            except ValueError:
                pass  # already removed / restructured

    # ------------------------------------------------------------
    # 4) Remove inline <ref>...</ref> tags
    # ------------------------------------------------------------
    for tag in list(wikicode.filter_tags(recursive=True)):
        if tag.tag.lower() == "ref":
            try:
                wikicode.remove(tag)
            except ValueError:
                pass

    # ------------------------------------------------------------
    # 5) Remove File/Image wikilinks (image captions & alt text)
    # ------------------------------------------------------------
    for wikilink in list(wikicode.filter_wikilinks(recursive=True)):
        title = str(wikilink.title).strip()
        # Remove File: and Image: links (they contain captions & alt text)
        if title.startswith("File:") or title.startswith("Image:"):
            try:
                wikicode.remove(wikilink)
            except ValueError:
                pass

    # ------------------------------------------------------------
    # 6) Return full article (no sections)
    # ------------------------------------------------------------
    if not keep_sections:
        return wikicode.strip_code().strip()

    # ------------------------------------------------------------
    # 7) Extract clean sections
    # ------------------------------------------------------------
    sections: Dict[str, str] = {}

    current_heading = "Introduction"
    current_nodes = []

    for node in wikicode.nodes:
        if isinstance(node, mwparserfromhell.nodes.Heading):
            # Save previous section
            if current_nodes:
                text = (
                    mwparserfromhell.parse("".join(str(n) for n in current_nodes))
                    .strip_code()
                    .strip()
                )

                if text:
                    sections[current_heading] = text

            # Start new section
            current_heading = node.title.strip_code().strip()
            current_nodes = []
        else:
            current_nodes.append(node)

    # Save final section
    if current_nodes:
        text = (
            mwparserfromhell.parse("".join(str(n) for n in current_nodes))
            .strip_code()
            .strip()
        )

        if text:
            sections[current_heading] = text

    # ------------------------------------------------------------
    # 8) Drop boilerplate sections
    # ------------------------------------------------------------
    sections = {
        title: text
        for title, text in sections.items()
        if title.lower() not in UNWANTED_SECTIONS
    }

    return sections


# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------
if __name__ == "__main__":
    # Fetch and clean Wikipedia article
    title = "Leslie_Cheung"
    sections = fetch_and_clean_wikitext(
        title=title,
        keep_sections=True,
    )

    print(f"Extracted {len(sections)} sections:\n")

    for heading, text in sections.items():
        print(f"=== {heading} ===")
        print(text[:200])
        print()

    # ------------------------------------------------------------
    # Save to cache folder
    # ------------------------------------------------------------
    # Get path to cache folder (relative to script location)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    daat_dir = os.path.join(project_root, "data")

    # Create cache directory if it doesn't exist
    os.makedirs(daat_dir, exist_ok=True)

    # Save cleaned text
    output_file = os.path.join(daat_dir, f"{title}_cleaned.txt")

    with open(output_file, "w", encoding="utf-8") as f:
        for heading, text in sections.items():
            f.write(f"{'='*80}\n")
            f.write(f"{heading}\n")
            f.write(f"{'='*80}\n\n")
            f.write(text)
            f.write("\n\n")

    print(f"✅ Saved cleaned text to: {output_file}")
    print(f"📊 Total sections: {len(sections)}")
    print(f"📝 Total characters: {sum(len(text) for text in sections.values())}")
