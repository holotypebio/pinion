"""Build provenance shared by both stages: which commit produced an output."""

import subprocess


def git_state():
    """Return (short commit hash, dirty) for the working tree, or (None, None) outside git.

    dirty is True when tracked files differ from HEAD (untracked files don't count).
    """
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None, None
    try:
        subprocess.check_call(["git", "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL)
        dirty = False
    except subprocess.CalledProcessError:
        dirty = True
    return commit, dirty


def get_git_commit():
    """Return short git commit hash, with '-dirty' suffix if working tree has changes."""
    commit, dirty = git_state()
    if commit is None:
        return None
    return commit + "-dirty" if dirty else commit
