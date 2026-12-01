from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Load .env early so every setting below (and llm.py) sees the same values.
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # python-dotenv is optional for the core library
    pass

# All OrgMind data (SQLite database + original uploaded files) lives in one
# directory, separate from the code. Override it with ORGMIND_DATA_DIR.
DATA_DIR = Path(os.getenv("ORGMIND_DATA_DIR", PROJECT_ROOT / "orgmind_data")).resolve()
DB_PATH = DATA_DIR / "orgmind.db"
STORAGE_DIR = DATA_DIR / "storage"

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_RETRIEVAL_LIMIT = 5
MAX_UPLOAD_BYTES = 30 * 1024 * 1024

# Prompt budget for retrieved text (characters, not tokens). Persian is token-hungry,
# so keep this well under num_ctx. Tune it with scripts/evaluate.py.
MAX_CONTEXT_CHARS = int(os.getenv("ORGMIND_MAX_CONTEXT_CHARS", "4000"))

# Rough size of Persian text in model tokens; used to keep prompt + answer inside
# OLLAMA_NUM_CTX. Lower it if answers get cut off or the model forgets the question.
CHARS_PER_TOKEN = float(os.getenv("ORGMIND_CHARS_PER_TOKEN", "1.6"))

# Refuse to answer when the best retrieved chunk contains less than this share of the
# question's search terms (0 = off; try 0.2 after measuring with scripts/evaluate.py).
MIN_COVERAGE = float(os.getenv("ORGMIND_MIN_COVERAGE", "0"))

# OCR on a full scanned book takes minutes per 50 pages; stop after this many pages.
OCR_MAX_PAGES = int(os.getenv("ORGMIND_OCR_MAX_PAGES", "300"))
# Pages OCR'd at the same time (Tesseract is single-threaded per page). 1 = sequential.
OCR_WORKERS = max(1, int(os.getenv("ORGMIND_OCR_WORKERS", "1")))
# Resolution of the page image given to Tesseract (2 ~ 144 dpi, 3 ~ 216 dpi: slower, often more exact).
OCR_SCALE = float(os.getenv("ORGMIND_OCR_SCALE", "2"))
# Grayscale + automatic contrast before OCR (helps grey or faded scans).
OCR_PREPROCESS = os.getenv("ORGMIND_OCR_PREPROCESS", "1").strip().lower() not in {"0", "false", "no", "off"}

# Bump when the way text is normalized/indexed changes: databases with an older
# value are re-indexed automatically on startup.
INDEX_VERSION = "3"  # 3: FTS rowid == chunks.id (fast delete/join)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".xlsm", ".txt", ".md", ".csv",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp",
}
