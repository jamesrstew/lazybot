#!/usr/bin/env bash
# Install (or reinstall) the session minter as a launchd agent on this Mac.
#
#   * a private venv with Playwright (no bundled browser: it drives the
#     installed Google Chrome, which owns the Keychain entry)
#   * minter.env, 0600, filled from the engine's Railway variables
#   * a LaunchAgent that runs the minter every 4 hours and at login; launchd
#     runs a missed interval on wake, so a sleeping Mac catches up by itself
#
# Idempotent: rerun after pulling changes to minter.py.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
HOME_DIR="$HOME/Library/Application Support/lazybot"
APP="$HOME_DIR/minter"
VENV="$HOME_DIR/minter-venv"
CONFIG="$HOME_DIR/minter.env"
LABEL="com.lazybot.session-minter"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/lazybot-minter.log"

mkdir -p "$HOME_DIR" "$APP" "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

# A copy, not a symlink into the repo: launchd must keep working whatever
# branch or worktree the checkout is on.
cp "$REPO/tools/session-minter/minter.py" "$APP/minter.py"

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade playwright

vars=$(cd "$REPO/packages/engine" && railway variables --json)
umask 077
{
  echo "ENGINE_URL=$(jq -r .ENGINE_PUBLIC_URL <<<"$vars")"
  echo "YAHOO_LEAGUE_ID=$(jq -r .YAHOO_LEAGUE_ID <<<"$vars")"
  echo "ENGINE_API_KEY=$(jq -r .ENGINE_API_KEY <<<"$vars")"
  echo "TELEGRAM_BOT_TOKEN=$(jq -r .TELEGRAM_BOT_TOKEN <<<"$vars")"
  echo "TELEGRAM_CHAT_ID=$(jq -r .TELEGRAM_CHAT_ID <<<"$vars")"
} >"$CONFIG"
chmod 600 "$CONFIG"

cat >"$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$VENV/bin/python</string>
    <string>-I</string>
    <string>$APP/minter.py</string>
  </array>
  <key>StartInterval</key><integer>14400</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
  <key>ProcessType</key><string>Background</string>
</dict>
</plist>
PLIST

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $LABEL; log: $LOG"
