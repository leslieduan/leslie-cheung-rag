"""
Constants for semantic search configuration.
"""

# ChromaDB defaults
DEFAULT_COLLECTION_NAME = "leslie_knowledge"
DEFAULT_CHROMA_DB_PATH = ".chroma"

# Chunking defaults
DEFAULT_TARGET_WORDS = 400
DEFAULT_MAX_WORDS = 600
DEFAULT_MIN_WORDS = 50
DEFAULT_OVERLAP_WORDS = 50  # Words to overlap between consecutive chunks

# Embedding defaults
DEFAULT_BATCH_SIZE = 1000

# Default files configuration
DEFAULT_INDEX_FILES = {
    "files": [
        {
            "path": "data/Leslie_Cheung_wiki_cleaned.md",
            "source_type": "wikipedia",
            "source_url": "https://en.wikipedia.org/wiki/Leslie_Cheung",
        },
        {
            "path": "data/leslie_cheung_bio_cleaned.md",
            "source_type": "pdf",
            "source_url": "",
        },
    ]
}
