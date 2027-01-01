#!/usr/bin/env python3
"""tests/tui_test.py — drive the TUI through a pty and assert on emulated
screen state (pyte). Works for any engine binary; with no model argument
it assumes the stub engine's canned replies.

    python3 tests/tui_test.py ./feldspar-chat [model.gguf]

Exit 0 on pass. Requires: pip install pyte
Assertions use TERM=vt100: ncurses then avoids insert/delete-char output
optimizations that pyte emulates imperfectly (a known artifact, not an
app bug — verified against xterm caps during v0.1 bring-up).
"""
import os, pty, time, select, sys, re

try:
    import pyte
except ImportError:
    print("SKIP: pyte not installed (pip install pyte)")
    sys.exit(0)

BIN = sys.argv[1] if len(sys.argv) > 1 else "./feldspar-chat"
MODEL = sys.argv[2] if len(sys.argv) > 2 else None
STUB = MODEL is None

pid, fd = pty.fork()
if pid == 0:
    os.environ["TERM"] = "vt100"
    os.environ["LINES"] = "24"; os.environ["COLUMNS"] = "80"
    os.environ["FC_MAX_TOKENS"] = "60"
    os.environ["FC_STUB_TOKPS_NEON"] = "400"
    args = [BIN] + ([MODEL] if MODEL else [])
    os.execv(BIN, args)

screen = pyte.Screen(80, 24)
stream = pyte.ByteStream(screen)

def pump(t=0.3):
    while True:
        r, _, _ = select.select([fd], [], [], t)
        if not r:
            break
        try:
            data = os.read(fd, 65536)
        except OSError:          # Linux: EIO after child exit
            break
        if not data:             # macOS: EOF reads as b"" forever
            break
        stream.feed(data)

def snap():
    return "\n".join(screen.display)

# model load can take a few seconds for a real engine
time.sleep(1.0 if STUB else 5.0); pump()

os.write(fd, b"Reply with the single word: lattice\r")
time.sleep(2.0 if STUB else 10.0); pump()
s1 = snap()

os.write(fd, b"\x02"); time.sleep(1.0); pump()   # ^B toggle
s2 = snap()

os.write(fd, b"\x03"); time.sleep(0.3); pump()   # ^C arm
s3 = snap()
os.write(fd, b"\x03"); time.sleep(0.5); pump()   # ^C exit

checks = {
    "title bar":       "feldspar-chat" in s1,
    "menu bar":        "^B Backend" in s1,
    "user line":       "you> Reply with the single word" in s1,
    "reply streamed":  "qz>" in s1 and len(s1.split("qz>")[-1].strip()) > 3,
    "telemetry strip": any(l.strip().startswith("CPU") for l in s1.split("\n")),
    "tok/s shown":     "tok/s" in s1,
    "toggle handled":  ("backend: GPU" in s2) or ("no GPU backend" in s2)
                       or ("not implemented" in s2),
    "ctrl-c armed":    "press ^C again to exit" in s3,
}

ok = True
for k, v in checks.items():
    print(("PASS " if v else "FAIL ") + k)
    ok = ok and v
print("overall:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
