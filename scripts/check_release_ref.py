#!/usr/bin/env python3
"""Refuse a release unless it is on the right branch (stdlib only, Python 3.9+).

Rules: a prerelease tag X.Y.Z(a|b|rc)N is accepted only when its commit is on
<release-ref-prefix>X.Y.Z (default origin/release/X.Y.Z); on main it is refused.
A final tag X.Y.Z is accepted on that release branch or on the main ref. A final
version also needs a prerelease tag X.Y.Z(a|b|rc)N of the same base (a squash
merge to main does not keep the prerelease in its history) that is listed on
TestPyPI (unless --skip-testpypi).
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


def ref_exists(ref):
    return git("rev-parse", "--verify", "-q", f"{ref}^{{commit}}").returncode == 0


def fail(msg):
    print(f"check_release_ref: FAIL: {msg}")
    return 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tag", required=True)
    p.add_argument("--main-ref", default="origin/main")
    p.add_argument("--release-ref-prefix", default="origin/release/")
    p.add_argument("--skip-testpypi", action="store_true")
    p.add_argument("--project", default=PROJECT)
    a = p.parse_args(argv)

    commit = f"{a.tag}^{{commit}}"
    if git("rev-parse", "--verify", "-q", commit).returncode != 0:
        return fail(f"tag {a.tag} not found")

    final = FINAL_RE.match(a.tag)
    pre = PRE_RE.match(a.tag)
    if not final and not pre:
        return fail(f"tag {a.tag} is not a recognised version")
    base = (final or pre).group(1)
    rel_ref = f"{a.release_ref_prefix}{base}"
    on_release = ref_exists(rel_ref) and is_ancestor(commit, rel_ref)

    if pre:
        if not on_release:
            hint = ""
            if ref_exists(a.main_ref) and is_ancestor(commit, a.main_ref):
                hint = f" (it is on {a.main_ref}: main keeps only final releases)"
            return fail(
                f"prerelease {a.tag} must be on {rel_ref}; prereleases are tags on "
                f"release/{base} and never reach main{hint}"
            )
        print(f"check_release_ref: OK prerelease {a.tag} is on {rel_ref}")
        return 0

    on_main = ref_exists(a.main_ref) and is_ancestor(commit, a.main_ref)
    if not (on_release or on_main):
        return fail(f"final {a.tag} is on neither {rel_ref} nor {a.main_ref}")
    where = rel_ref if on_release else a.main_ref

    prepat = re.compile(r"^v?" + re.escape(base) + r"(?:a|b|rc)\d+$")
    cands = [t for t in list_tags() if prepat.match(t)]
    if not cands:
        return fail(f"final {a.tag} has no prerelease tag {base}(a|b|rc)N")
    if a.skip_testpypi:
        print(f"check_release_ref: OK {a.tag} on {where} follows prerelease {sorted(cands)[-1]} (TestPyPI skipped)")
        return 0
    try:
        listed = testpypi_versions(a.project)
    except Exception as exc:  # network or parse failure refuses the release
        return fail(f"cannot read TestPyPI listing: {exc}")
    for t in sorted(cands, reverse=True):
        if t.lstrip("v") in listed:
            print(f"check_release_ref: OK {a.tag} on {where} follows prerelease {t} listed on TestPyPI")
            return 0
    return fail(f"no prerelease of {base} ({', '.join(sorted(cands))}) is listed on TestPyPI")


if __name__ == "__main__":
    sys.exit(main())
