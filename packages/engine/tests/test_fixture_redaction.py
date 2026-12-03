"""Every captured Yahoo page in fixtures/ is free of personal data.

These pages were served to a logged-in account, so Yahoo's site chrome carries
that account's email, profile handle and GUID, and its scripts carry live
crumbs. An earlier check listed the owner's identifiers and asserted each was
absent -- which put them in the repository, and still missed a GUID on a page
it never opened. Checking what was looked for is not checking what is there.
So this checks every fixture, for the shape of a leak rather than for a name.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

FIXTURES = sorted((Path(__file__).parent / "fixtures").iterdir())

# Placeholders the capture scripts substitute, plus Yahoo's own public addresses.
ALLOWED_EMAILS = {"owner@example.com", "user@example.com", "sportsjobs@yahooinc.com"}
ALLOWED_HANDLES = {"owner-handle", "redacted"}
# Asset names like "football@2x.png" match an email pattern and are not one.
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?![0-9]x\.)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_HANDLE = re.compile(r"profiles\.sports\.yahoo\.com/profile/([^?\"'/\s]+)")
_GUID = re.compile(r"guid[\"'\s]*[:=]\s*[\"']([^\"']*)[\"']", re.I)


@pytest.fixture(params=FIXTURES, ids=lambda p: p.name)
def page(request) -> str:
    return request.param.read_text(errors="ignore")


def test_no_email_but_the_placeholders(page):
    assert set(_EMAIL.findall(page)) <= ALLOWED_EMAILS


def test_no_profile_handle_but_the_placeholders(page):
    assert set(_HANDLE.findall(page)) <= ALLOWED_HANDLES


def test_every_guid_is_redacted(page):
    guids = _GUID.findall(page)
    assert all(re.search("REDACTED|SCRUBBED", g) for g in guids), guids


def test_no_custom_team_logo(page):
    """User-uploaded logos can be photos of real people."""
    assert "yahoofantasysports-res.cloudinary.com" not in page
