"""Container provenance (audit item 33, David 2026-08-17): every produced
fsc container carries a `provenance.tsv` saying WHICH CODE, WHICH INPUTS
and WHICH RUN made it, so an artifact can be attributed without its job
log. write_container adds `container_format` (e.g. "fsc 2") and
`container_kinds` ("coded dyad i32 (no fp32)").

Non-normative for decoding; mandatory to be present (the verifier and
the C loader report a container without it as UNATTRIBUTED). Written by
every producer (PTQ converter, QAT harness) via write_container(...,
provenance=collect(...)). Lineage: a QAT output carries its parent
container's provenance hash under `parent_*` keys.

Fields (tab-separated key\\tvalue, one per line, sorted):
  producer            tool identity + its spec doc + doc version
  repo_commit         git HEAD of the producing tree (or the .repo-stamp
                      copied at sync time when the tree is an rsync mirror)
  repo_dirty          1 if uncommitted changes were present at stamp time
  spec_version        fspec3.SPEC_VERSION (codec spec the writer conforms to)
  spec_sha_tex        sha256 of the spec tex the pins name
  model, model_revision, fixture, fixture_sha256
  fp32_reference_nll  the run's measured fp32 reference (sanity: a wrong
                      value means a corrupted model load)
  knob.<NAME>         every effective knob (defaults included)
  job_id, host, date, python, torch
  parent_container, parent_provenance_sha256   (QAT outputs)
"""
import hashlib
import os
import platform
import subprocess
import time


def _git(repo, *args):
    try:
        return subprocess.run(["git", "-C", repo, *args], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def repo_identity(repo):
    """(commit, dirty) from git, or from a `.repo-stamp` file written at
    sync time (`tools/cluster/stamp.sh`) when the tree is an rsync mirror."""
    if os.path.exists(os.path.join(repo, ".git")):    # dir, or a file in a git worktree
        commit = _git(repo, "rev-parse", "HEAD")
        dirty = 1 if _git(repo, "status", "--porcelain") else 0
        if commit:
            return commit, dirty
    stamp = os.path.join(repo, ".repo-stamp")
    if os.path.exists(stamp):
        kv = dict(ln.rstrip("\n").split("\t", 1) for ln in open(stamp) if "\t" in ln)
        return kv.get("commit", "unknown"), int(kv.get("dirty", "1"))
    return "unknown", 1


def sha256_file(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def collect(repo, producer, knobs, *, model=None, model_revision=None,
            fixture=None, fp32_reference_nll=None, parent_container=None,
            extra=None):
    """Assemble the provenance dict. `knobs` = {name: value} of every
    effective knob (pass the module's resolved values, not the raw env)."""
    import fspec3
    commit, dirty = repo_identity(repo)
    prov = {
        "producer": producer,
        "repo_commit": commit,
        "repo_dirty": str(dirty),
        "spec_version": fspec3.SPEC_VERSION,
        "spec_sha_tex": getattr(fspec3, "SPEC_SHA_TEX", ""),
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "job_id": os.environ.get("LSB_JOBID", os.environ.get("SLURM_JOB_ID", "")),
        "python": platform.python_version(),
    }
    try:
        import torch
        prov["torch"] = torch.__version__
    except Exception:
        pass
    if model is not None:
        prov["model"] = str(model)
    if model_revision is not None:
        prov["model_revision"] = str(model_revision)
    if fixture is not None:
        prov["fixture"] = os.path.basename(str(fixture))
        if os.path.exists(fixture):
            prov["fixture_sha256"] = sha256_file(fixture)
    if fp32_reference_nll is not None:
        prov["fp32_reference_nll"] = f"{float(fp32_reference_nll):.6f}"
    if parent_container is not None:
        prov["parent_container"] = os.path.basename(str(parent_container).rstrip("/"))
        pp = os.path.join(parent_container, "provenance.tsv")
        if os.path.exists(pp):
            prov["parent_provenance_sha256"] = sha256_file(pp)
        else:
            prov["parent_provenance_sha256"] = "absent (parent UNATTRIBUTED)"
    for k, v in sorted(knobs.items()):
        prov[f"knob.{k}"] = str(v)
    for k, v in (extra or {}).items():
        prov[str(k)] = str(v)
    return prov


def write(path, prov):
    """Write provenance.tsv into a container dir; returns its sha256."""
    p = os.path.join(path, "provenance.tsv")
    with open(p, "w") as f:
        for k in sorted(prov):
            v = str(prov[k]).replace("\t", " ").replace("\n", " ")
            f.write(f"{k}\t{v}\n")
    return sha256_file(p)


def read(path):
    """Provenance dict of a container, or None if UNATTRIBUTED."""
    p = os.path.join(path, "provenance.tsv")
    if not os.path.exists(p):
        return None
    out = {}
    for ln in open(path + "/provenance.tsv"):
        if "\t" in ln:
            k, v = ln.rstrip("\n").split("\t", 1)
            out[k] = v
    return out


def summary(prov):
    """One line for logs / declarations."""
    if prov is None:
        return "provenance: ABSENT — container is UNATTRIBUTED"
    return (f"provenance: {prov.get('producer','?')} @ {prov.get('repo_commit','?')[:12]}"
            f"{'+dirty' if prov.get('repo_dirty') == '1' else ''} spec {prov.get('spec_version','?')} "
            f"model {prov.get('model','?')} fixture {prov.get('fixture','?')} job {prov.get('job_id','')}"
            + (f" parent {prov['parent_container']}" if 'parent_container' in prov else ""))
