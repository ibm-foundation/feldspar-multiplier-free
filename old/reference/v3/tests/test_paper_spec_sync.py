"""Paper<->spec drift gate (David, 2026-09-14: "keep the paper in sync
as the spec moves"). The paper drifted SIXTEEN spec revisions once
(pinned v3.3.1 while the spec reached v4.11.1) on good intentions
alone — several passages weren't merely stale but INVERTED. Willpower
failed; this is the machinery (w2).

Rule: paper/refs/SPEC-PIN.md's pinned spec version must EQUAL
fspec3.SPEC_VERSION, OR the file must carry an explicit acknowledgement
naming the CURRENT version:

    Acknowledged-behind: `4.11.2` — <reason / re-sync-owed note>

Naming the current version is deliberate: a stale acknowledgement (of
an older spec) does not satisfy the gate, so every spec bump forces the
keeper to either re-pin the paper or re-acknowledge the lag against the
new version — the drift is never silent. Non-normative lag (a caveat
or wording bump) is fine to acknowledge and carry; a NORMATIVE bump
should be re-synced before the paper is released, not merely
acknowledged (that judgment stays with the keeper; this gate only
guarantees the lag is visible and owned)."""
import os
import re

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PIN = os.path.join(ROOT, "paper", "refs", "SPEC-PIN.md")


def _ver_tuple(s):
    return tuple(int(x) for x in s.strip().split("."))


def _spec_version():
    src = open(os.path.join(ROOT, "reference", "v3", "fspec3",
                            "__init__.py")).read()
    return re.search(r'SPEC_VERSION\s*=\s*"([0-9.]+)"', src).group(1)


def test_paper_spec_pin_current_or_acknowledged():
    if not os.path.exists(PIN):
        pytest.skip("no paper/refs/SPEC-PIN.md in this checkout")
    txt = open(PIN, encoding="utf-8").read()
    m = re.search(r"pinned spec version:\s*`([0-9.]+)`", txt)
    assert m, "SPEC-PIN.md has no parseable 'pinned spec version: `X`' line"
    pinned = m.group(1)
    current = _spec_version()
    if _ver_tuple(pinned) >= _ver_tuple(current):
        return  # paper is current (or ahead, during a paper-first edit)
    # paper is behind — require an acknowledgement naming the CURRENT version
    ack = re.search(r"Acknowledged-behind:\s*`([0-9.]+)`", txt)
    assert ack and ack.group(1) == current, (
        f"paper is pinned to spec v{pinned} but spec is at v{current} "
        f"({'.'.join(str(a) for a in _ver_tuple(current))}). Keep the "
        f"paper in sync (David, 2026-09-14): EITHER re-pin the paper "
        f"(tools/track-spec.sh sync in the paper tree, then re-version the "
        f"docs if content moved), OR add to paper/refs/SPEC-PIN.md:\n"
        f"    Acknowledged-behind: `{current}` — <why the lag is ok / "
        f"re-sync-owed>\n"
        f"A NORMATIVE spec bump should be re-synced, not just acknowledged."
        + (f" (Found a stale acknowledgement of v{ack.group(1)}, which "
           f"does not cover the current v{current}.)" if ack else ""))
