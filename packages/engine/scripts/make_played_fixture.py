"""Build a synthetic PLAYED week-2 team page and matching scoreboard.

Yahoo has not scored a week in this league yet, so no capture of a completed
week exists. The structure below is the real week-2 page; only the values in the
Fan Pts, counting-stat and game-status cells are edited, by index, in document
order. Every claim about post-game markup is a hypothesis — which is exactly why
the outcome job refuses rather than guesses when what it sees disagrees.

Run from `packages/engine`:

    poetry run python scripts/make_played_fixture.py

Delete this the week a real completed page can be captured instead, and replace
both fixtures with the real thing — a synthetic fixture can only ever confirm
that the parser does what its author expected.
"""

import pathlib
import re

from fantasy_bot.ingest.yahoo_html import parse_roster

OUT = pathlib.Path("tests/fixtures")
html = (OUT / "mine_team9_week2.html").read_text()
roster = parse_roster(html)

# Realized points in roster order. TWO players score 0.00, and the difference
# between them is the entire reason this fixture exists:
#
#   index 6, Jadarian Price  -- INACTIVE. 0.00 with every counting stat a dash.
#   index 8, Chuba Hubbard   -- PLAYED and scored nothing. 0.00 with a stat cell
#                               filled, which a back who takes a carry for no
#                               yards produces exactly in half PPR.
#
# Before the second one existed, `played` was identical to `points > 0.00` for
# all fourteen players, so the fixture could only ever confirm the parser's own
# hypothesis -- it contained no case that could distinguish a working parser
# from one that had silently collapsed to `played = actual != 0.0`. That
# collapse is a real failure mode (`any([])` is False when the stat cells cannot
# be read), and `_played_flags_say_nothing` now refuses a week that looks like
# it. A fixture with no discriminating row would trip that guard, which is the
# correct behavior and is how the gap was found.
#
# Chuba Hubbard is on the BENCH, so `starter_total` and the scoreboard the
# reconciliation checks against are unchanged by his value.
REALIZED = [
    28.44, 11.30, 19.80, 6.40, 14.10, 5.30, 0.00,
    9.90, 0.00, 7.70, 16.10, 12.60, 8.00, 11.00,
]
STATUSES = [
    "Final W 31-24 vs Det", "Final L 17-20 vs Mia", "Final W 27-13 vs NO",
    "Final L 13-24 @ Ten", "Final W 28-21 @ TB", "Final W 26-20 vs Was",
    "Final W 24-10 @ Ari", "Final W 24-10 vs Cle", "Final L 10-24 @ Atl",
    "Final W 21-17 @ NYJ", "Final L 24-31 @ Buf", "Final L 20-27 vs NYG",
    "Final W 30-27 vs Cin", "Final L 14-17 @ NE",
]
DID_NOT_PLAY = {6}
assert len(roster.players) == len(REALIZED) == len(STATUSES)

PTS_CELL = re.compile(r'(<td[^>]*\bpts\b[^>]*><div\s*>)&#8211;(</div>)')
STATUS = re.compile(r'(<span class="ysf-game-status[^"]*">).*?(</span></div>)', re.S)
FADED = '<div ><span class="F-faded">-</span></div>'

assert len(PTS_CELL.findall(html)) == len(roster.players), PTS_CELL.findall(html)
assert len(STATUS.findall(html)) == len(roster.players)


def replace_indexed(text: str, pattern: re.Pattern, values: list[str]) -> str:
    counter = iter(range(len(values)))
    return pattern.sub(lambda m: m.group(1) + values[next(counter)] + m.group(2), text)


played = replace_indexed(html, PTS_CELL, [f"{p:.2f}" for p in REALIZED])
played = replace_indexed(played, STATUS, STATUSES)

# Fill one counting stat for everyone who played: the first placeholder cell
# after their id. A single number is enough to separate "played and scored
# nothing" from "did not take a snap", which is the only distinction being made.
for index, player in enumerate(roster.players):
    if index in DID_NOT_PLAY:
        continue
    at = played.index(f'data-ys-playerid="{player.yahoo_id}"')
    hit = played.index(FADED, at)
    played = played[:hit] + "<div >7</div>" + played[hit + len(FADED) :]

(OUT / "mine_team9_week2_played.html").write_text(played)

# The matching scoreboard, built from the real week-3 capture so its structure
# is real: rewritten to week 2, with our published total set to the sum of the
# starters above and the opponent given a total that loses.
starter_total = sum(REALIZED[i] for i, p in enumerate(roster.players) if p.is_starter)
board = (OUT / "scoreboard_week3.html").read_text()
board = board.replace("Week 3 Matchups", "Week 2 Matchups").replace("week=3&mid", "week=2&mid")
def set_actual(text: str, projected: str, actual: str) -> str:
    """Fill in a realized score, leaving the projected column exactly as it was."""
    pattern = re.compile(
        rf"(<div class='Fz-lg[^']*'>\s*)0\.00"
        rf"(\s*</div>\s*<div class='F-shade[^']*'>\s*{projected})"
    )
    updated, count = pattern.subn(rf"\g<1>{actual}\g<2>", text, count=1)
    assert count == 1, projected
    return updated


# The projected columns are DELIBERATELY left at week 3's values (103.65 and
# 105.43) while the team page they are paired with projects 106.57. An earlier
# version of this script overwrote them to agree, with a comment saying "so the
# scoreboard agrees with the team page it is paired with" — which quietly
# hardcoded the untested hypothesis (that Yahoo freezes a played week's
# projections) into the input of the test that was supposed to check it.
#
# Leaving them mismatched is the stronger fixture: the outcome job has to record
# the week on the strength of the REALIZED totals reconciling, which is the only
# thing it should ever have depended on.
board = set_actual(board, "103.65", f"{starter_total:.2f}")
board = set_actual(board, "105.43", "88.20")
# A DISTINCT record per team, in document order. A blanket replace would give
# all ten teams the same string, and a test asserting "team 9 is 1-0-0" would
# then pass no matter which team's block it actually read — it would be testing
# str.split, not the parse. Team 9 is deliberately not first.
records = iter(
    ["2-1-0", "1-2-0", "3-0-0", "0-3-0", "2-1-0",
     "1-2-0", "0-3-0", "3-0-0", "2-1-0", "1-2-0"]
)
board = re.sub(r"0-0-0", lambda _: next(records), board)
(OUT / "scoreboard_week2_played.html").write_text(board)
print("starter total", round(starter_total, 2))
