"""Roster construction audit tests, against this league's real settings:
QB/WR/WR/RB/RB/TE/W/R/T/K/DEF + 5 BN + 2 IR, half PPR, 8 of 10 playoffs.
"""

from __future__ import annotations

from types import SimpleNamespace

from fantasy_bot.decide.roster import RosterPlayerView, Severity, audit_roster


def view(pid, name, pos, slot, proj, injury=""):
    return RosterPlayerView(pid, name, pos, slot, proj, injury)


def real_roster() -> list[RosterPlayerView]:
    """The actual Week 2 roster."""
    return [
        view("qb1", "Josh Allen", "QB", "QB", 21.17),
        view("rb1", "Christian McCaffrey", "RB", "RB", 17.48),
        view("rb2", "Derrick Henry", "RB", "RB", 13.53),
        view("wr1", "DeVonta Smith", "WR", "WR", 11.49),
        view("wr2", "Davante Adams", "WR", "WR", 10.00),
        view("te1", "Harold Fannin Jr.", "TE", "TE", 8.57),
        view("fl", "Jadarian Price", "RB", "W/R/T", 11.14),
        view("k", "Ka'imi Fairbairn", "K", "K", 7.86),
        view("def", "Steelers", "DEF", "DEF", 6.04),
        view("b1", "Emeka Egbuka", "WR", "BN", 9.27),
        view("b2", "Chuba Hubbard", "RB", "BN", 8.33),
        view("b3", "Jayden Reed", "WR", "BN", 9.27),
        view("b4", "Jared Goff", "QB", "BN", 15.08),
        view("b5", "Jake Ferguson", "TE", "BN", 7.97),
    ]


class TestDeadWeight:
    def test_a_clearly_buried_backup_qb_is_flagged_to_act(self):
        """Goff at 15.08 behind Allen at 21.17 can never start, and QB is free
        off the wire in a league with rolling waivers and no acquisition cap."""
        findings = audit_roster(real_roster())
        act = [f for f in findings if f.severity is Severity.ACT]
        assert any("Jared Goff" in f.headline for f in act)

    def test_a_near_equal_backup_is_not_called_dead_weight(self):
        """Ferguson 7.97 behind Fannin 8.57 is a timeshare, not waste. Flagging
        it as ACT would cost credibility on the findings that are real."""
        findings = audit_roster(real_roster())
        ferguson = next(f for f in findings if "Ferguson" in f.headline)
        assert ferguson.severity is Severity.NOTE
        assert "same player" in ferguson.headline

    def test_a_backup_outprojecting_the_starter_is_not_a_roster_problem(self):
        """That is a lineup mistake and belongs to the weekly job."""
        roster = [
            view("a", "Weak Starter", "QB", "QB", 10.0),
            view("b", "Better Backup", "QB", "BN", 20.0),
        ]
        assert not [f for f in audit_roster(roster) if "Better Backup" in f.headline]


class TestIRSlots:
    def test_empty_ir_slots_are_surfaced(self):
        findings = audit_roster(real_roster())
        assert any("IR slots empty" in f.headline for f in findings)

    def test_full_ir_slots_are_not_flagged(self):
        roster = real_roster() + [
            view("i1", "Stashed One", "RB", "IR", 0.0, "IR"),
            view("i2", "Stashed Two", "WR", "IR", 0.0, "IR"),
        ]
        assert not any("IR slots empty" in f.headline for f in audit_roster(roster))


class TestOrdering:
    def test_actionable_findings_come_first(self):
        findings = audit_roster(real_roster())
        severities = [f.severity for f in findings]
        assert severities == sorted(
            severities, key=lambda s: {Severity.ACT: 0, Severity.CONSIDER: 1, Severity.NOTE: 2}[s]
        )


class TestDepth:
    def test_thin_running_back_depth_is_noted(self):
        roster = [
            view("qb1", "QB", "QB", "QB", 20.0),
            view("rb1", "RB One", "RB", "RB", 15.0),
            view("rb2", "RB Two", "RB", "RB", 10.0),
            view("wr1", "WR1", "WR", "WR", 12.0),
            view("wr2", "WR2", "WR", "WR", 11.0),
            view("wr3", "WR3", "WR", "BN", 9.0),
            view("wr4", "WR4", "WR", "BN", 8.0),
            view("te1", "TE", "TE", "TE", 9.0),
        ]
        assert any("Thin at RB" in f.headline for f in audit_roster(roster))

    def test_adequate_depth_is_not_flagged(self):
        assert not any("Thin at RB" in f.headline for f in audit_roster(real_roster()))


class TestItActuallyRunsSomewhere:
    """The audit found real things and ran nowhere. It now rides along with the
    Tuesday waiver scan, which is the job that decides what a bench spot is for.

    Everything above this class tests `audit_roster` in isolation, which stays
    green whether or not anything ever calls it — so on its own it could not
    have caught the state this audit spent its first weeks in: correct, tested,
    and wired to nothing. These reach it the way the Tuesday job does, through a
    parsed page and the message builder.
    """

    def test_the_real_roster_reaches_the_audit_from_a_parsed_page(self):
        from pathlib import Path

        from fantasy_bot.ingest.yahoo_html import parse_projections, parse_roster
        from fantasy_bot.jobs.waivers import _roster_view

        html = (Path(__file__).parent / "fixtures" / "mine_team9_week2.html").read_text()
        roster = parse_roster(html)
        snapshot = SimpleNamespace(players=roster.players, projections=parse_projections(html))
        views = _roster_view(snapshot)
        assert len(views) == len(roster.players)
        # Slot and position are distinct fields and must not be conflated: the
        # flex player is an RB in a W/R/T slot.
        flex = next(v for v in views if v.slot == "W/R/T")
        assert flex.position in ("RB", "WR", "TE")
        assert all(v.projection > 0 for v in views)

        # `assert findings` would be vacuous: `audit_roster` emits the empty-IR
        # finding for any roster of this league, so it can never return [].
        # Name the specific finding and the specific player instead.
        findings = audit_roster(views)
        act = [f for f in findings if f.severity is Severity.ACT]
        assert [f.headline for f in act] == ["Jared Goff is a bench QB you will never start"]
        goff = next(v for v in views if v.name == "Jared Goff")
        assert act[0].player_ids == (goff.player_id,)

    def test_the_message_section_names_the_findings(self):
        from fantasy_bot.jobs.waivers import _audit_section

        section = _audit_section(audit_roster(real_roster()))
        assert "Roster construction:" in section
        assert "[ACT]" in section

    def test_a_clean_roster_says_so_rather_than_saying_nothing(self):
        """Silence reads as a dead bot, which is the one thing every job here
        is not allowed to do."""
        from fantasy_bot.jobs.waivers import _audit_section

        assert "nothing to flag" in _audit_section([])


class TestALongAbsenceIsRaised:
    def _player(self, pid="r", slot="IR"):
        return RosterPlayerView(pid, "Jayden Reed", "WR", slot, 0.0, "O")

    def test_it_names_the_player_and_how_long(self):
        findings = audit_roster([self._player()], weeks_absent={"r": 5})
        found = [f for f in findings if "straight weeks" in f.headline]
        assert found and "Jayden Reed (5)" in found[0].detail
        assert found[0].player_ids == ("r",)

    def test_a_short_absence_is_not_raised(self):
        findings = audit_roster([self._player()], weeks_absent={"r": 2})
        assert not [f for f in findings if "straight weeks" in f.headline]

    def test_the_audit_works_without_a_ledger(self):
        assert not [f for f in audit_roster([self._player()]) if "straight weeks" in f.headline]
