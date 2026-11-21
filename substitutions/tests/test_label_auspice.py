"""Tests for label_auspice_json: train_test column resolution and root-sequence inlining.

branches.tsv comes in two layouts: legacy 4-column (parent, child, hamming,
train_test) and newer 5-column (parent, child, hamming, div, train_test). The
labels must be read by header name, not a fixed index, or the 5-column layout
silently labels every node with the div value.
"""

import json

from label_auspice_json import inline_root_sequence, load_train_test_labels


def _write(tmp_path, lines):
    p = tmp_path / "branches.tsv"
    p.write_text("\n".join(lines) + "\n")
    return str(p)


class TestLoadTrainTestLabels:

    def test_four_column(self, tmp_path):
        """Legacy layout: parent, child, hamming, train_test."""
        path = _write(tmp_path, [
            "parent\tchild\thamming\ttrain_test",
            "X\tA\t2\ttrain",
            "X\tB\t3\ttest",
        ])
        assert load_train_test_labels(path) == {"A": "train", "B": "test"}

    def test_five_column_div(self, tmp_path):
        """nt-full layout inserts a div column - the silent-mislabel case.

        A fixed parts[3] would read the div value ('0.5'/'0.9'); resolving by
        header must pick the real train_test column instead.
        """
        path = _write(tmp_path, [
            "parent\tchild\thamming\tdiv\ttrain_test",
            "X\tA\t2\t0.5\ttrain",
            "X\tB\t3\t0.9\ttest",
        ])
        assert load_train_test_labels(path) == {"A": "train", "B": "test"}

    def test_headerless_positional_fallback(self, tmp_path):
        """A header lacking child/train_test names falls back to positions (1, 3)."""
        path = _write(tmp_path, [
            "c0\tc1\tc2\tc3",
            "X\tA\t2\ttrain",
            "X\tB\t3\ttest",
        ])
        assert load_train_test_labels(path) == {"A": "train", "B": "test"}


class TestInlineRootSequence:
    """Sidecar root sequences get inlined; inline ones are never replaced."""

    def test_inlines_missing_root_sequence(self, tmp_path):
        sidecar = tmp_path / "auspice_raw_root-sequence.json"
        sidecar.write_text(json.dumps({"nuc": "ATGAAA", "HA1": "MK"}))
        auspice = {"version": "v2", "meta": {}, "tree": {"name": "root"}}
        assert inline_root_sequence(auspice, str(sidecar)) is True
        assert auspice["root_sequence"] == {"nuc": "ATGAAA", "HA1": "MK"}

    def test_keeps_existing_root_sequence(self, tmp_path):
        sidecar = tmp_path / "auspice_raw_root-sequence.json"
        sidecar.write_text(json.dumps({"nuc": "CCCCCC"}))
        auspice = {"tree": {"name": "root"}, "root_sequence": {"nuc": "ATGAAA"}}
        assert inline_root_sequence(auspice, str(sidecar)) is False
        assert auspice["root_sequence"] == {"nuc": "ATGAAA"}
