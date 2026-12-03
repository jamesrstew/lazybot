"""Print the season's kickoffs that no regular lineup run decides in time.

The lineup runs are Thursday 8:00 AM, Friday 3:25 PM and Sunday 9:30 AM PT
(`jobs/scheduler.py`). A game on a Wednesday or a Friday kicks off before the run
that would otherwise decide its players, and a Thursday game before
`locks.THURSDAY_LOCK` would beat the Thursday run itself. Those kickoffs are
`locks.EARLY_KICKOFFS`, and this script is where that table comes from: run it
once the NFL schedule is out, each season, and paste its output over the table.
Never edit the table by hand -- a kickoff time typed from memory is exactly the
unmeasured number AGENTS.md forbids.

Source: nflverse's games.csv, the same project `fit_variance.py` reads. Times
there are US Eastern; this converts to Pacific because the engine schedules in
Pacific.

    poetry run python scripts/early_kickoffs.py 2026
"""

from __future__ import annotations

import csv
import io
import sys
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

GAMES = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
EASTERN = ZoneInfo("America/New_York")
PACIFIC = ZoneInfo("America/Los_Angeles")

TUESDAY, WEDNESDAY, THURSDAY, FRIDAY = 1, 2, 3, 4


def main(season: int) -> None:
    from fantasy_bot.jobs.locks import THURSDAY_LOCK

    with urllib.request.urlopen(GAMES, timeout=60) as response:  # noqa: S310
        rows = list(csv.DictReader(io.StringIO(response.read().decode())))
    games = [r for r in rows if r["season"] == str(season) and r["game_type"] == "REG"]
    if not games:
        sys.exit(f"no {season} regular-season games in {GAMES} -- schedule not out yet?")

    early: dict[datetime, list[tuple[int, str]]] = {}
    for game in games:
        if not game["gametime"]:
            continue
        kickoff = datetime.fromisoformat(f"{game['gameday']}T{game['gametime']}").replace(
            tzinfo=EASTERN
        ).astimezone(PACIFIC)
        day = kickoff.weekday()
        before_thursday_run = day == THURSDAY and kickoff.time() <= THURSDAY_LOCK
        if day in (TUESDAY, WEDNESDAY, FRIDAY) or before_thursday_run:
            early.setdefault(kickoff, []).append(
                (int(game["week"]), f"{game['away_team']} @ {game['home_team']}")
            )

    print(f"# {len(games)} regular-season games in {season}; read from {GAMES}")
    print("EARLY_KICKOFFS: tuple[datetime, ...] = (")
    # Only the FIRST kickoff of each day matters: it is the one the run must beat.
    first_of_day: dict[object, datetime] = {}
    for kickoff in sorted(early):
        first_of_day.setdefault(kickoff.date(), kickoff)
    for kickoff in first_of_day.values():
        others = [k for k in early if k.date() == kickoff.date()]
        games_that_day = [g for k in sorted(others) for g in early[k]]
        week = games_that_day[0][0]
        matchups = ", ".join(matchup for _, matchup in games_that_day)
        print(
            f"    datetime({kickoff.year}, {kickoff.month}, {kickoff.day}, "
            f"{kickoff.hour}, {kickoff.minute}, tzinfo=PACIFIC),  "
            f"# {kickoff:%a}, Week {week}: {matchups}"
        )
    print(")")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else datetime.now().year)
