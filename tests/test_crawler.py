import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from pgm_data.client import ApiUnavailableError
from pgm_data.crawler import KEY_POLL_INTERVAL_S, SAME_KEY_CHECK_S, PopulationCrawler, wait_for_new_key
from pgm_data.db import connect, enroll_population_players, insert_mastery_snapshot
from pgm_data.mastery import import_mastery, snapshot_mastery

SINCE: int = 1_788_998_400  # 2026-09-10 00:00 UTC
NOW: int = SINCE + 10 * 86400
DAY: int = 86400


def make_match(match_id: str) -> dict:
    participants = [
        {
            "puuid": f"{match_id}-p{i}",
            "teamId": 100 if i < 5 else 200,
            "teamPosition": ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"][i % 5],
            "championId": i + 1,
            "win": i < 5,
            "gameEndedInEarlySurrender": False,
            "gameEndedInSurrender": True,
            "teamEarlySurrendered": i >= 5,
            "item0": 3047,
        }
        for i in range(10)
    ]
    return {
        "metadata": {"matchId": match_id},
        "info": {
            "queueId": 420,
            "gameVersion": "16.19.823.722",
            "gameStartTimestamp": 1_000,
            "gameEndTimestamp": 1_801_000,
            "gameDuration": 1800,
            "participants": participants,
            "teams": [
                {"teamId": 100, "win": True, "bans": [{"pickTurn": 1, "championId": 99}]},
                {"teamId": 200, "win": False, "bans": []},
            ],
        },
    }


def apex_entry(puuid: str, lp: int) -> dict:
    return {"puuid": puuid, "rank": "I", "leaguePoints": lp, "wins": 60, "losses": 40, "hotStreak": True}


class TestPopulationCrawler(unittest.TestCase):

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self.tmp.name) / "test.db")

        self.client = MagicMock()
        self.client.api_key = "RGAPI-key"
        self.ladder = {"CHALLENGER": [apex_entry("chall", 1200)], "MASTER": [apex_entry("master", 80)]}
        self.client.get_apex_league.side_effect = lambda tier: self.ladder.get(tier, [])
        self.client.get_match_ids_by_puuid.side_effect = (
            lambda puuid, start=0, **kw: [f"EUW1_{puuid}_{i}" for i in (3, 2, 1)][start:]
        )
        self.client.get_match.side_effect = make_match

        self.crawler = PopulationCrawler(
            conn=self.conn,
            client=self.client,
            since=SINCE,
            resync_interval_s=12 * 3600,
            reload_api_key=MagicMock(return_value=None),
        )

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def _run_at(self, now: int) -> None:
        with patch("pgm_data.crawler.time.time", return_value=now), \
             patch("pgm_data.crawler.time.sleep", side_effect=KeyboardInterrupt):
            self.crawler.run()

    def _count(self, sql: str) -> int:
        return self.conn.execute(sql).fetchone()[0]

    def test_snapshot_enrolls_players_once_per_day(self) -> None:
        self._run_at(NOW)
        self._run_at(NOW + 3600)

        self.assertEqual(self._count("SELECT COUNT(*) FROM ladder_snapshots"), 2)
        self.assertEqual(self.client.get_apex_league.call_count, 3)
        snap = self.conn.execute(
            "SELECT tier, league_points, wins, losses, hot_streak FROM ladder_snapshots WHERE puuid = 'master'"
        ).fetchone()
        self.assertEqual(tuple(snap), ("MASTER", 80, 60, 40, 1))

    def test_full_history_is_stored_in_chronological_order(self) -> None:
        self._run_at(NOW)

        for call in self.client.get_match_ids_by_puuid.call_args_list:
            self.assertEqual(call.kwargs["start_time"], SINCE)
        fetched = [c.args[0] for c in self.client.get_match.call_args_list if "chall" in c.args[0]]
        self.assertEqual(fetched, ["EUW1_chall_1", "EUW1_chall_2", "EUW1_chall_3"])

        row = self.conn.execute(
            "SELECT synced_until, last_synced_at FROM population_players WHERE puuid = 'chall'"
        ).fetchone()
        self.assertEqual(tuple(row), (NOW - PopulationCrawler.GAME_OVERLAP_S, NOW))

        match = self.conn.execute(
            "SELECT patch, winning_team, ended_early, surrendered, game_end FROM matches WHERE match_id = 'EUW1_chall_1'"
        ).fetchone()
        self.assertEqual(tuple(match), ("16.19", 100, 0, 1, 1_801_000))
        self.assertEqual(self._count("SELECT COUNT(*) FROM participants WHERE match_id = 'EUW1_chall_1'"), 10)
        self.assertEqual(self._count("SELECT COUNT(*) FROM bans WHERE match_id = 'EUW1_chall_1'"), 1)
        self.assertEqual(
            self._count("SELECT SUM(team_early_surrendered) FROM participants WHERE match_id = 'EUW1_chall_1'"), 5
        )
        blob = self.conn.execute("SELECT json_zlib FROM raw_matches WHERE match_id = 'EUW1_chall_1'").fetchone()[0]
        self.assertEqual(json.loads(zlib.decompress(blob)), make_match("EUW1_chall_1"))

    def test_matchlist_pagination(self) -> None:
        self.ladder = {"MASTER": [apex_entry("master", 80)]}
        ids = [f"EUW1_m_{i}" for i in range(150, 0, -1)]
        self.client.get_match_ids_by_puuid.side_effect = (
            lambda puuid, start=0, count=100, **kw: ids[start:start + count]
        )

        self._run_at(NOW)

        starts = [c.kwargs["start"] for c in self.client.get_match_ids_by_puuid.call_args_list]
        self.assertEqual(starts, [0, 100])
        self.assertEqual(self._count("SELECT COUNT(*) FROM matches"), 150)

    def test_unavailable_api_mid_history_leaves_no_gap(self) -> None:
        self.ladder = {"MASTER": [apex_entry("master", 80)]}

        def flaky(match_id: str) -> dict:
            if match_id.endswith("_2"):
                raise ApiUnavailableError("down")
            return make_match(match_id)

        self.client.get_match.side_effect = flaky
        self._run_at(NOW)

        row = self.conn.execute(
            "SELECT synced_until, last_synced_at FROM population_players WHERE puuid = 'master'"
        ).fetchone()
        self.assertEqual(tuple(row), (SINCE, None))

        self.client.get_match.side_effect = make_match
        self._run_at(NOW + 60)
        self.assertEqual(self._count("SELECT COUNT(*) FROM matches"), 3)
        self.assertIsNotNone(
            self.conn.execute("SELECT last_synced_at FROM population_players WHERE puuid = 'master'").fetchone()[0]
        )

    def test_periodic_task_runs_at_most_once_per_hour(self) -> None:
        task = MagicMock()
        crawler = PopulationCrawler(conn=self.conn, client=self.client, since=SINCE, resync_interval_s=12 * 3600,
                                    reload_api_key=MagicMock(return_value=None), periodic_task=task)
        for now in (NOW, NOW + 60, NOW + 120, NOW + 4000):
            with patch("pgm_data.crawler.time.time", return_value=now), patch("pgm_data.crawler.time.sleep"):
                crawler._step(0)
        self.assertEqual(task.call_count, 2)

    def test_player_leaving_the_ladder_stays_tracked(self) -> None:
        self._run_at(NOW)
        self.ladder = {"CHALLENGER": [apex_entry("chall", 1210)]}
        self.client.get_match_ids_by_puuid.reset_mock()

        self._run_at(NOW + DAY)

        calls = self.client.get_match_ids_by_puuid.call_args_list
        self.assertEqual({c.kwargs["puuid"] for c in calls}, {"chall", "master"})
        start = next(c.kwargs["start_time"] for c in calls if c.kwargs["puuid"] == "master")
        self.assertEqual(start, NOW - PopulationCrawler.GAME_OVERLAP_S)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestWaitForNewKey(unittest.TestCase):
    def setUp(self) -> None:
        self.client = MagicMock()
        self.client.api_key = "RGAPI-old"

    def test_a_new_key_in_the_env_file_resumes_at_the_next_poll(self) -> None:
        reload = MagicMock(side_effect=["RGAPI-old", "RGAPI-new"])
        with patch("pgm_data.crawler.time.sleep") as sleep:
            wait_for_new_key(self.client, reload)
        self.assertEqual(sleep.call_count, 2)
        self.client.set_api_key.assert_called_once_with("RGAPI-new")

    def test_the_rejected_key_is_tried_again_when_it_is_accepted(self) -> None:
        self.client.key_is_valid.side_effect = [False, True]
        with patch("pgm_data.crawler.time.sleep") as sleep:
            wait_for_new_key(self.client, MagicMock(return_value="RGAPI-old"))
        self.assertEqual(sleep.call_count, 2 * SAME_KEY_CHECK_S // KEY_POLL_INTERVAL_S)
        self.assertEqual(self.client.key_is_valid.call_count, 2)
        self.client.set_api_key.assert_not_called()


class TestMasterySnapshot(unittest.TestCase):

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.conn = connect(Path(self.tmp.name) / "test.db")
        players = [{"puuid": p, "tier": "MASTER", "division": "I"} for p in ("a", "b", "gone")]
        enroll_population_players(self.conn, players, enrolled_at=NOW, since=SINCE)
        self.client = MagicMock()
        self.client.api_key = "RGAPI-key"
        self.client.get_champion_masteries.side_effect = lambda puuid: None if puuid == "gone" else [
            {"championId": 1, "championPoints": 1500, "championLevel": 3, "lastPlayTime": 1_000},
            {"championId": 2, "championPoints": 40, "championLevel": 1, "lastPlayTime": 2_000},
        ]

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def test_snapshot_stores_every_champion_and_resumes(self) -> None:
        self.assertEqual(snapshot_mastery(self.conn, self.client, MagicMock(return_value=None)), 3)
        rows = self.conn.execute("SELECT puuid, champion_id, points FROM champion_mastery ORDER BY 1, 2").fetchall()
        self.assertEqual([tuple(r) for r in rows], [("a", 1, 1500), ("a", 2, 40), ("b", 1, 1500), ("b", 2, 40)])
        gone = self.conn.execute("SELECT n_champions FROM mastery_snapshots WHERE puuid = 'gone'").fetchone()
        self.assertIsNone(gone[0])
        self.assertEqual(snapshot_mastery(self.conn, self.client, MagicMock(return_value=None)), 0)

    def test_import_keeps_only_tracked_players(self) -> None:
        other = connect(Path(self.tmp.name) / "other.db")
        other.executescript(
            "DROP TABLE champion_mastery; DROP TABLE mastery_snapshots;"
            "CREATE TABLE mastery_snapshots (puuid TEXT, fetched_at INTEGER, n_champions INTEGER);"
            "CREATE TABLE champion_mastery (puuid TEXT, champion_id INTEGER, points INTEGER, level INTEGER,"
            " last_play_time INTEGER);"
            "INSERT INTO mastery_snapshots VALUES ('a', 500, 1), ('stranger', 500, 1);"
            "INSERT INTO champion_mastery VALUES ('a', 7, 900, 2, 400), ('stranger', 7, 5, 1, 400);"
        )
        other.close()
        self.assertEqual(import_mastery(self.conn, Path(self.tmp.name) / "other.db"), 1)
        rows = self.conn.execute("SELECT puuid, fetched_at, champion_id, points FROM champion_mastery").fetchall()
        self.assertEqual([tuple(r) for r in rows], [("a", 500, 7, 900)])
        insert_mastery_snapshot(self.conn, "b", 600, [], "api")
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM mastery_snapshots").fetchone()[0], 2)
