import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import DB_PATH, RESULTS_DIR
from pgm_model.data import champion_names, db_summary, load_games
from pgm_model.pipeline import run_pipeline
from pgm_model.simulate import SimConfig, simulate


def to_ms(day: str | None) -> int | None:
    if day is None:
        return None
    return int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Learn the graph (TrueSkill SSM, form HMM, mastery SSM, match network) and evaluate it",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--simulate", action="store_true", help="Use a simulated league instead of the database.")
    parser.add_argument("--db", default=str(DB_PATH), help="SQLite database written by crawl.py.")
    parser.add_argument("--since", metavar="YYYY-MM-DD", help="First day (UTC) of the games used.")
    parser.add_argument("--until", metavar="YYYY-MM-DD", help="Last day (UTC, excluded) of the games used.")
    parser.add_argument("--out", default=None, help="Output folder (default: results/<real|simulated>).")
    parser.add_argument("--restarts", type=int, default=5, help="Random restarts of the EM of the form HMM.")
    parser.add_argument("--n-boot", type=int, default=200,
                        help="Bootstrap refits of the match network for the error bars of experiments 2 and 3.")
    parser.add_argument("--n-games", type=int, default=80000, help="Number of simulated games.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-placebo", action="store_true")
    parser.add_argument("--app", metavar="PATH", help="Also write the data of the web demo (app/data.js).")
    args = parser.parse_args()

    truth = db_info = names = None
    if args.simulate:
        games, truth = simulate(SimConfig(n_games=args.n_games, seed=args.seed))
    else:
        games = load_games(args.db, to_ms(args.since), to_ms(args.until))
        db_info = db_summary(args.db)
        names = champion_names(args.db)
    out = Path(args.out) if args.out else RESULTS_DIR / ("simulated" if args.simulate else "real")
    run_pipeline(games, out_dir=out, placebo=not args.no_placebo, truth=truth, db_info=db_info,
                 restarts=args.restarts, n_boot=args.n_boot, app_path=args.app, champ_names=names)
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
