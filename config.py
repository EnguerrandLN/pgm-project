from pathlib import Path

BASE_DIR: Path = Path(__file__).parent
DATA_DIR: Path = BASE_DIR / "data"
DB_PATH: Path = DATA_DIR / "pgm.db"
ENV_PATH: Path = BASE_DIR / ".env"
RESULTS_DIR: Path = BASE_DIR / "results"

PLATFORM_URL: str = "https://euw1.api.riotgames.com"
REGION_URL: str = "https://europe.api.riotgames.com"
RANKED_SOLO_QUEUE: int = 420

POPULATION_SINCE: str = "2026-09-10"
POPULATION_RESYNC_HOURS: int = 12
MASTERY_SNAPSHOT_DAYS: int = 7

MAX_RETRIES: int = 3
INITIAL_BACKOFF_S: float = 1.0
REQUEST_TIMEOUT_S: int = 15
