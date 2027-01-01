#!/usr/bin/env python3
"""Drive reference/v3/tests with plain /usr/bin/python3 — NO pytest needed.

pytest is not installed on every box that must run the conformance lints
(the M3's system python, cluster interpreters). This is a tiny shim: it
installs a stand-in `pytest` module providing exactly what these tests
use — `raises`, `mark.parametrize`, `importorskip`, `skip` — then imports
every tests/test_*.py, runs each `test_*` function (expanding parametrize),
and reports. It is a runner for THIS suite, not a pytest replacement; if a
test starts using a pytest feature it lacks, add it here (loudly), don't
silence the test.

  /usr/bin/python3 reference/v3/runtests.py            # whole suite
  /usr/bin/python3 reference/v3/runtests.py conformance  # name filter(s)

Exit code: 0 all pass, 1 any failure. Skips are reported, never counted
as failures. When real pytest is available it remains the preferred
runner (`python -m pytest tests/ -q`); both must agree.
"""
import importlib
import inspect
import os
import sys
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                        # what tests/conftest.py does


# ------------------------------------------------------------- the shim
class _Skip(Exception):
    pass


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError(f"DID NOT RAISE {self.exc}")
        return issubclass(et, self.exc)


class _Mark:
    @staticmethod
    def parametrize(argnames, argvalues, ids=None):
        names = [a.strip() for a in argnames.split(",")]

        def deco(fn):
            fn._param = (names, list(argvalues), ids)
            return fn
        return deco

    def __getattr__(self, name):          # any other marker: no-op decorator
        return lambda *a, **k: (lambda fn: fn)


def _importorskip(modname):
    try:
        return importlib.import_module(modname)
    except ImportError:
        raise _Skip(f"module {modname} not available")


def _skip(reason=""):
    raise _Skip(reason)


def _install_shim():
    if "pytest" in sys.modules:
        return sys.modules["pytest"]           # real pytest present: use it
    try:
        import pytest  # noqa: F401
        return sys.modules["pytest"]
    except ImportError:
        pass
    m = types.ModuleType("pytest")
    m.raises = _Raises
    m.mark = _Mark()
    m.importorskip = _importorskip
    m.skip = _skip
    m.__shim__ = True
    sys.modules["pytest"] = m
    return m


# ------------------------------------------------------------ the runner
def _cases(fn):
    p = getattr(fn, "_param", None)
    if p is None:
        yield "", {}
        return
    names, values, ids = p
    for i, v in enumerate(values):
        if len(names) == 1:
            kw = {names[0]: v}
        else:
            kw = dict(zip(names, v))
        if callable(ids):
            label = "-".join(str(ids(x)) for x in kw.values())
        elif ids:
            label = ids[i]
        else:
            label = "-".join(str(x) for x in kw.values())
        yield f"[{label}]", kw


def main(argv):
    filters = [a for a in argv[1:] if not a.startswith("-")]
    _install_shim()
    tdir = os.path.join(HERE, "tests")
    sys.path.insert(0, tdir)
    files = sorted(f for f in os.listdir(tdir)
                   if f.startswith("test_") and f.endswith(".py"))
    passed = failed = skipped = 0
    fails = []
    for f in files:
        modname = f[:-3]
        if filters and not any(x in modname for x in filters):
            continue
        try:
            mod = importlib.import_module(modname)
        except _Skip as e:
            print(f"SKIP {modname}: {e}")
            skipped += 1
            continue
        except Exception:
            print(f"ERROR importing {modname}")
            traceback.print_exc()
            failed += 1
            fails.append(modname)
            continue
        for name, fn in sorted(vars(mod).items()):
            if not (name.startswith("test_") and inspect.isfunction(fn)):
                continue
            for suffix, kw in _cases(fn):
                label = f"{modname}::{name}{suffix}"
                try:
                    fn(**kw)
                    passed += 1
                except _Skip as e:
                    print(f"SKIP {label}: {e}")
                    skipped += 1
                except Exception:
                    failed += 1
                    fails.append(label)
                    print(f"FAIL {label}")
                    traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped "
          f"[runner: {'pytest shim' if getattr(sys.modules['pytest'], '__shim__', False) else 'real pytest module'}; "
          f"{sys.executable}]")
    if fails:
        print("failures:", *fails, sep="\n  ")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
