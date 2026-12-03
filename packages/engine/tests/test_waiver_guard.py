"""The waiver job's guard against a silently broken projection column."""

from __future__ import annotations

import re
from pathlib import Path

from fantasy_bot.ingest.yahoo_html import parse_available_players
from fantasy_bot.jobs.waivers import MIN_PROJECTED_SHARE, _projections_usable

LISTING = (Path(__file__).parent / "fixtures" / "players_listing.html").read_text()


class TestABrokenProjectionColumnIsCaught:
    """The failure mode this guards is silent, which is what makes it dangerous.

    The free-agent listing has no labeled projection column, so projections are
    read as "the first two-decimal number in the row". If Yahoo ever renders
    that column without two decimals — a season total as `128`, a one-decimal
    average — the regex matches nothing, every projection falls to 0.0,
    `suggest_pickups` drops everyone at or below zero, and the Tuesday message
    reads "nothing worth claiming — checked 150 available players" every week
    for the rest of the season. No exception, and a count that still looks
    healthy because it counts rows rather than usable numbers.
    """

    def test_the_real_page_passes_comfortably(self):
        players = parse_available_players(LISTING)
        usable, share = _projections_usable(players)
        assert usable
        # 17 of 18 on the real capture; the exception is a genuine zero.
        assert share > 0.9

    def test_a_column_rendered_without_decimals_is_caught(self):
        """The actual break, simulated on the real page: strip the cents and
        the two-decimal matcher stops matching."""
        broken = re.sub(
            r'<span class="Fw-b">(\d+)\.\d{2}</span>',
            r"<span class='Fw-b'>\1</span>",
            LISTING,
        )
        players = parse_available_players(broken)
        assert players, "rows still parse; only the numbers are gone"
        usable, share = _projections_usable(players)
        assert not usable
        assert share == 0.0

    def test_an_empty_wire_is_not_treated_as_a_parse_failure(self):
        """A league where everything useful is rostered is a real state, and
        'nothing worth claiming' is then a true statement rather than a bug."""
        usable, share = _projections_usable([])
        assert usable
        assert share == 0.0

    def test_the_threshold_leaves_room_for_a_thin_wire(self):
        """It has to catch a broken column without firing on a quiet week."""
        assert 0.0 < MIN_PROJECTED_SHARE < 0.9
