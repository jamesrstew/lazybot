"""Capture one json_f roster response. READ ONLY — a single GET, no mutation.

Permitted by AGENTS.md: "Non-mutating probes may run against the real league."
There is no PUT, POST, or DELETE anywhere in this file.

Purpose: the committed evidence in AGENTS.md ("How lazybot talks to Yahoo") truncates
immediately after `"is_editable": 1` at the roster level, before the `players`
collection. That truncation is what blocks two review findings on the write
transport — whether a per-player lock field exists, and whether the collection
carries a `count` we can use to detect a partial response.

Prints STRUCTURE only. No cookie, no crumb, and no player-level values beyond
field names and slot codes.
"""

import json
import os
import pathlib
import sys

import httpx

# Reads the session the engine stored; override the location with DATA_DIR.
SESSION = pathlib.Path(os.environ.get("DATA_DIR", "/tmp/live")) / "yahoo_session.json"
RW_BASE = "https://pub-api-rw.fantasysports.yahoo.com/fantasy/v2"
GAME_KEY = os.environ.get("YAHOO_GAME_KEY", "470")
TEAM_KEY = f"{GAME_KEY}.l.{os.environ['YAHOO_LEAGUE_ID']}.t.{os.environ['YAHOO_TEAM_ID']}"
OUT = pathlib.Path(os.environ.get("CAPTURE_OUT", "roster_capture_raw.json"))

week = sys.argv[1] if len(sys.argv) > 1 else "2"

blob = json.loads(SESSION.read_text())
cookie = blob["cookie_header"]
agent = blob.get("user_agent") or "Mozilla/5.0"

url = f"{RW_BASE}/team/{TEAM_KEY}/roster;week={week}?format=json_f"

with httpx.Client(timeout=30.0, follow_redirects=False) as http:
    response = http.get(
        url,
        headers={
            "User-Agent": agent,
            "Accept": "application/json",
            "Origin": "https://football.fantasysports.yahoo.com",
            "Referer": "https://football.fantasysports.yahoo.com/",
            "Cookie": cookie,
        },
    )

print(f"week={week} HTTP {response.status_code}")
if response.is_redirect:
    print("REDIRECT -> session is dead or being bounced to login. Nothing captured.")
    raise SystemExit(1)
if response.status_code != 200:
    print("non-200; first 200 chars:", response.text[:200])
    raise SystemExit(1)

OUT.write_text(response.text)
print(f"saved {len(response.text)} bytes -> {OUT}")

data = json.loads(response.text)
content = data["fantasy_content"]
print("\ntop-level keys:", sorted(content.keys()))

team = content["team"]
print("team keys:", sorted(team.keys()))

roster = team["roster"]
print("\nROSTER node keys:", sorted(roster.keys()))
for field in ("is_editable", "is_prescoring", "count", "week", "coverage_type"):
    if field in roster:
        print(f"  roster.{field} = {roster[field]!r}")

players = roster.get("players")
print("\nplayers container type:", type(players).__name__)
if isinstance(players, dict):
    print("  dict keys (sample):", sorted(players.keys())[:6])
    if "count" in players:
        print("  *** players.count =", players["count"], "***")
    nodes = [v for k, v in players.items() if k != "count"]
elif isinstance(players, list):
    nodes = players
else:
    print("  UNRECOGNIZED shape")
    nodes = []

print(f"\nparsed {len(nodes)} player nodes")

union = set()
for node in nodes:
    p = node.get("player", node) if isinstance(node, dict) else {}
    union |= set(p.keys())
print("\nUNION of player-node field names:")
for name in sorted(union):
    print("   ", name)

print("\nfields whose name hints at lock / editability / game state:")
hits = [n for n in sorted(union)
        if any(t in n.lower() for t in ("lock", "edit", "status", "game", "start"))]
print("   ", hits or "(none)")

print("\nselected_position sub-keys and slot codes:")
sub, slots = set(), []
for node in nodes:
    p = node.get("player", node) if isinstance(node, dict) else {}
    sp = p.get("selected_position") or {}
    if isinstance(sp, dict):
        sub |= set(sp.keys())
        slots.append(sp.get("position"))
print("    selected_position keys:", sorted(sub))
print("    slot codes in use:", sorted({s for s in slots if s}))

for name in sorted(hits):
    values = []
    for node in nodes:
        p = node.get("player", node) if isinstance(node, dict) else {}
        if name in p and not isinstance(p[name], (dict, list)):
            values.append(p[name])
    if values:
        print(f"\n  {name}: distinct values = {sorted({str(v) for v in values})}")
