#!/usr/bin/env python3
"""Refuse a release unless it comes from main (stdlib only, Python 3.9+).

Rules: the tag's commit must be an ancestor of, or equal to, the main ref. A
final version X.Y.Z also needs an earlier prerelease tag X.Y.ZaN/bN/rcN on the
tag's history that is listed on TestPyPI (unless --skip-testpypi).
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.request

PROJECT = "brkraw-backup"
FINAL_RE = re.compile(r"^v?(\d+(?:\.\d+)*)$")
PRE_RE = re.compile(r"^v?(\d+(?:\.\d+)*)(?:a|b|rc)\d+$")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def is_ancestor(commit_ish, ref):
    return git("merge-base", "--is-ancestor", commit_ish, ref).returncode == 0


def list_tags():
    r = git("tag", "--list")
    return [t for t in r.stdout.split() if t]


def testpypi_versions(project):
    url = f"https://test.pypi.org/pypi/{project}/json"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return set(json.load(resp).get("releases", {}))


def fail(msg):
    print(f"check_release_ref: FAIL: {msg}")
    return 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--main-ref", default="origin/main")
    p.add_argument("--skip-testpypi", action="store_true")
    p.add_argument("--project", default=PROJECT)
    a = p.parse_args(argv)

    commit = f"{a.tag}^{{commit}}"
    if git("rev-parse", "--verify", "-q", commit).returncode != 0:
        return fail(f"tag {a.tag} not found")
    if git("rev-parse", "--verify", "-q", a.main_ref).returncode != 0:
        return fail(f"main ref {a.main_ref} not found")
    if not is_ancestor(commit, a.main_ref):
        return fail(f"tag {a.tag} is not on {a.main_ref}; release only from main")

    m = FINAL_RE.match(a.tag)
    if not m:
        if PRE_RE.match(a.tag):
            print(f"check_release_ref: OK prerelease {a.tag} is on {a.main_ref}")
            return 0
        return fail(f"tag {a.tag} is not a recognised version")

    base = m.group(1)
    pre = re.compile(r"^v?" + re.escape(base) + r"(?:a|b|rc)\d+$")
    cands = [t for t in list_tags() if pre.match(t) and is_ancestor(f"{t}^{{commit}}", commit)]
    if not cands:
        return fail(f"final {a.tag} has no earlier prerelease tag {base}(a|b|rc)N")
    if a.skip_testpypi:
        print(f"check_release_ref: OK {a.tag} follows prerelease {sorted(cands)[-1]} (TestPyPI skipped)")
        return 0
    try:
        listed = testpypi_versions(a.project)
    except Exception as exc:  # network or parse failure refuses the release
        return fail(f"cannot read TestPyPI listing: {exc}")
    for t in sorted(cands, reverse=True):
        if t.lstrip("v") in listed:
            print(f"check_release_ref: OK {a.tag} follows prerelease {t} listed on TestPyPI")
            return 0
    return fail(f"no prerelease of {base} ({', '.join(sorted(cands))}) is listed on TestPyPI")


if __name__ == "__main__":
    sys.exit(main())
