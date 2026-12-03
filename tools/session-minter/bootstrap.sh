#!/usr/bin/env bash
# Sign the minter's Chrome profile in to Google. Needed once, and again only
# when Google itself ends that sign-in (the minter pages when it does).
#
# Opens a normal, visible Chrome on the dedicated profile at Yahoo's sign-in.
# Click "Sign in with Google", finish Google's prompts, wait for the league
# page, then QUIT that Chrome window (Cmd-Q) so the minter can use the profile.
# Then: tools/session-minter/minter.py --force --fresh  (or wait for launchd).
#
# Normal Chrome, not Playwright: Google refuses sign-ins from automated
# browsers, and both launchers read the same Keychain-encrypted cookies.
set -euo pipefail

PROFILE="$HOME/Library/Application Support/lazybot/yahoo-chrome-profile"
CONFIG="$HOME/Library/Application Support/lazybot/minter.env"
LEAGUE_ID="${YAHOO_LEAGUE_ID:-$(sed -n 's/^YAHOO_LEAGUE_ID=//p' "$CONFIG" 2>/dev/null || true)}"
[ -n "$LEAGUE_ID" ] || { echo "Set YAHOO_LEAGUE_ID or run install.sh first." >&2; exit 1; }
LEAGUE="https://football.fantasysports.yahoo.com/f1/$LEAGUE_ID"

mkdir -p "$PROFILE"
open -na "Google Chrome" --args \
  --user-data-dir="$PROFILE" \
  --no-first-run --no-default-browser-check \
  "https://login.yahoo.com/?.done=${LEAGUE}"

echo "Sign in with Google in the new window, wait for the league page, then Cmd-Q it."
