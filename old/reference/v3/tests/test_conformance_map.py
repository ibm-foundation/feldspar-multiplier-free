"""Lint for spec/conformance.map (the annotation discipline,
David 2026-08-12): every substantive directory is annotated with the
spec version it conforms to; versions must exist; the fspec3 pin must
agree with the current spec file. New substantive dirs FAIL here until
annotated — that is the point."""
import glob
import os
import re

import fspec3

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MAP = os.path.join(ROOT, "spec", "conformance.map")


def load_map():
    entries = {}
    for line in open(MAP):
        line = line.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        path, ver, scope, notes = line.split("\t")
        entries[path] = (ver, scope, notes)
    return entries


def spec_versions_present():
    vers = set()
    for f in glob.glob(os.path.join(ROOT, "spec", "*.tex")) + \
            glob.glob(os.path.join(ROOT, "spec", "archive", "*.tex")) + \
            glob.glob(os.path.join(ROOT, "spec", "archive", "*.md")):
        m = re.search(r"spec-v([0-9.]+)\.(?:tex|md)$", f)
        if m:
            vers.add(m.group(1))
    return vers


def test_entries_parse_and_versions_exist():
    entries = load_map()
    assert entries, "empty conformance map"
    present = spec_versions_present()
    majors = {v.split(".")[0] for v in present}
    for path, (ver, _, _) in entries.items():
        assert os.path.isdir(os.path.join(ROOT, path)), \
            f"conformance.map names missing dir {path}"
        if ver == "-":
            continue
        assert ver in present or ver in majors, \
            f"{path}: version {ver} has no spec file in spec/"


def test_substantive_dirs_annotated():
    entries = load_map()
    covered = set(entries)

    SKIP = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}

    def need(path):
        if os.path.basename(path) in SKIP:
            return
        assert any(path == c or path.startswith(c + "/")
                   for c in covered), \
            f"substantive dir {path} lacks a conformance.map entry"

    for sub in sorted(os.listdir(os.path.join(ROOT, "reference"))):
        p = os.path.join(ROOT, "reference", sub)
        if os.path.isdir(p):
            need(f"reference/{sub}")
    for sub in sorted(os.listdir(os.path.join(ROOT, "tools"))):
        p = os.path.join(ROOT, "tools", sub)
        if os.path.isdir(p):
            need(f"tools/{sub}")
    eng = os.path.join(ROOT, "runtime", "engines")
    for sub in sorted(os.listdir(eng)):
        p = os.path.join(eng, sub)
        if os.path.isdir(p):
            need(f"runtime/engines/{sub}")
    for top in ("paper", "silicon", "ip"):
        if os.path.isdir(os.path.join(ROOT, top)):
            need(top)


def test_no_stray_top_level_dirs():
    known = {"spec", "reference", "tools", "runtime", "docs", "experiments",
             "paper", "silicon", "ip", "ingest", "flow"}
    for sub in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, sub)
        if not os.path.isdir(p) or sub.startswith("."):
            continue
        assert sub in known,             (f"stray top-level dir {sub!r}: place it in the layout "
             "(CLAUDE.md) and annotate it, or it does not belong")


def test_pin_matches_current_spec():
    cur = glob.glob(os.path.join(ROOT, "spec", "*.tex"))
    assert len(cur) == 1, \
        f"spec/ must hold exactly one current tex, found {cur}"
    m = re.search(r"spec-v([0-9.]+)\.tex$", cur[0])
    assert m and m.group(1) == fspec3.SPEC_VERSION, \
        (f"fspec3.SPEC_VERSION={fspec3.SPEC_VERSION} but current spec "
         f"file is {os.path.basename(cur[0])} — keeper rule violated")


SOFTWARE_PREFIXES = ("reference/", "runtime/engines/", "runtime/kernels", "tools/", "flow")
NON_SOFTWARE = {"tools/fixtures", "tools/cluster", "runtime/engines/stub",
                "runtime/engines/llamacpp", "runtime/engines/example"}


def test_software_entries_declare_a_design_doc():
    """David (2026-08-16): every substantive piece of software has a spec of
    its own — an engine design spec, a recipe-of-record spec, a training-
    engine spec — derived from the codec spec. The map entry names it as
    design=<path>; design=TODO:<owed> is accepted (debt made visible and
    printed), a missing declaration is not."""
    debt = []
    for path, (ver, scope, notes) in load_map().items():
        if not path.startswith(SOFTWARE_PREFIXES) or path in NON_SOFTWARE:
            continue
        m = re.search(r"design=(\S+(?: [^;]*)?)", notes)
        assert m, f"{path}: software entry without design=<doc> (or design=TODO:<owed>)"
        target = m.group(1)
        if target.startswith("TODO:"):
            debt.append(f"  {path}: {target[5:]}")
            continue
        target = target.split()[0].rstrip(".,;")
        assert os.path.exists(os.path.join(ROOT, target)),             f"{path}: design doc {target!r} does not exist"
    if debt:
        print("\nDESIGN-DOC DEBT (declared, not written):\n" + "\n".join(debt))
