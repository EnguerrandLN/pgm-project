import argparse
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values

sys.path.insert(0, str(Path(__file__).parent))

from config import DB_PATH, ENV_PATH, MASTERY_SNAPSHOT_DAYS, POPULATION_RESYNC_HOURS, POPULATION_SINCE
from pgm_data.client import RiotApiClient
from pgm_data.crawler import PopulationCrawler
from pgm_data.db import connect
from pgm_data.mastery import import_mastery, snapshot_mastery


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)-8s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            RotatingFileHandler(
                Path(__file__).parent / "crawler.log",
                maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8",
            ),
        ],
    )
    logging.getLogger("urllib3").setLevel(logging.ERROR)


def read_api_key() -> Optional[str]:
    key: str = (dotenv_values(ENV_PATH).get("RIOT_API_KEY") or "").strip()
    return key if key.startswith("RGAPI-") else None


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Full ranked history of the EUW Master+ population",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--since", default=POPULATION_SINCE, metavar="YYYY-MM-DD",
                        help="First day (UTC) of the collected histories.")
    parser.add_argument("--max-matches", type=int, default=0, metavar="N",
                        help="Stop when the database holds N matches (0 = run forever).")
    parser.add_argument("--mastery-snapshot", action="store_true",
                        help="Fetch the champion mastery of every tracked player, then stop.")
    parser.add_argument("--import-mastery", metavar="DB",
                        help="Copy the mastery snapshots of tracked players from another database, then stop.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    if args.import_mastery:
        conn = connect(DB_PATH)
        import_mastery(conn, Path(args.import_mastery))
        conn.close()
        return
    api_key: Optional[str] = read_api_key()
    if api_key is None:
        logging.error("RIOT_API_KEY missing or invalid: create a .env file (see .env.example).")
        sys.exit(1)

    since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    conn = connect(DB_PATH)
    client = RiotApiClient(api_key=api_key)
    if args.mastery_snapshot:
        snapshot_mastery(conn, client, read_api_key)
        conn.close()
        return
    PopulationCrawler(
        conn=conn,
        client=client,
        since=int(since.timestamp()),
        resync_interval_s=POPULATION_RESYNC_HOURS * 3600,
        reload_api_key=read_api_key,
        periodic_task=lambda: snapshot_mastery(conn, client, read_api_key, MASTERY_SNAPSHOT_DAYS * 24.0),
    ).run(max_matches=args.max_matches)
    conn.close()


if __name__ == "__main__":
    main()
