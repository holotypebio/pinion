# The substitutions prep stage: a protein source's pinned Auspice tree -> the labeled tree (auspice.json) and the
# substitutions corpus (substitutions.jsonl.zst) that the model stage trains on, rebuilt locally and checked byte for
# byte against the protein's corpus pin. See substitutions/README.md.
#
# A protein takes part when it has {protein}/configs/substitutions.yaml (its public S3 prefix and per-source
# settings). Its pin supplies, per source, the input tree (tree_{src}), the node_id namespace
# (auspice_{src}.analysis) and the reference outputs (auspice_{src}, corpus_{src}). The committed references for the
# gate are {protein}/source-data/prep/{src}.sha256 (content digests) and {src}.meta.json.
#
# Targets (neither is part of `all`, `{protein}`, or `{protein}_inputs`, so the existing DAG never depends on them):
#   {protein}_prep           fetch the pinned tree, rebuild, and pass the gate (gate.txt)
#   {protein}_publish_prep   upload the gated build to the public bucket (laptop, signed in; clean checkout only)
#
# Included after model/model.smk (it uses PROTEINS and MODEL_AWS_FLAG). Module-level names carry a SUBST_ / _subst_
# prefix because included files share one namespace, and wildcard constraints are rule-level only.
import json
import os
import re

import yaml

SUBST_SCRIPTS = "substitutions/scripts"
# Stage defaults. A source may override any of these in its configs/substitutions.yaml entry.
SUBST_DEFAULTS = {
    "max_per_parent": 4,          # prune_tree tip dereplication: keep <= 4 leaf children per parent
    "max_subs": 10,               # build_substitutions: drop branches with more than 10 point substitutions
    "zstd_level": 10,             # substitutions.jsonl.zst compression level
    "test_proportion": 0.1,       # train_test_split: held-out clades
    "mutations_back": 5,
    "max_clade_proportion": 0.01,
    "seed": 42,
}
_SUBST_KEYS = set(SUBST_DEFAULTS) | {"gene"}
_SUBST_PLACEHOLDER = {"", "<recorded on first fetch>"}
SUBST_FILES = ["auspice_unpruned.json", "auspice_pruned.json", "auspice_raw.json", "reroot.json",
               "branches_raw.tsv", "branches.tsv", "auspice.json", "substitutions.jsonl.zst",
               "substitutions.stats.json"]
SUBST_PUBLISH = ["auspice_unpruned.json", "auspice.json", "substitutions.jsonl.zst", "meta.json"]  # meta.json last


def _subst_protein(name):
    """A protein's prep settings, checked against its pin at parse time (no data files are read)."""
    path = f"{name}/configs/substitutions.yaml"
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    prefix = cfg["s3_prefix"].rstrip("/")
    assets = PROTEINS[name]["assets"]
    sources = {}
    for src, entry in (cfg.get("sources") or {}).items():
        entry = entry or {}
        if src not in PROTEINS[name]["sources"]:
            raise ValueError(f"{path}: {src!r} is not one of proteins.{name}.sources")
        unknown = set(entry) - _SUBST_KEYS
        if unknown:
            raise ValueError(f"{path}: {src}: unsupported settings {sorted(unknown)} (rerooting and trimming are "
                             f"not supported by this stage yet)")
        if "gene" not in entry:
            raise ValueError(f"{path}: {src}: needs `gene` (the tree's genome annotation to count mutations on)")
        for asset in (f"tree_{src}", f"auspice_{src}", f"corpus_{src}"):
            sha = (assets.get(asset) or {}).get("sha256")
            if not isinstance(sha, str) or sha in _SUBST_PLACEHOLDER:
                raise ValueError(f"{PROTEINS[name]['corpus_pin']}: {asset} needs a pinned sha256 for the prep gate")
        src_prefix = f"{prefix}/{name}/prep/{src}"
        if assets[f"tree_{src}"].get("s3") != f"{src_prefix}/auspice_unpruned.json":
            raise ValueError(f"{PROTEINS[name]['corpus_pin']}: tree_{src}.s3 must be "
                             f"{src_prefix}/auspice_unpruned.json")
        sources[src] = {**SUBST_DEFAULTS, **entry, "analysis": assets[f"auspice_{src}"]["analysis"],
                        "tree_s3": assets[f"tree_{src}"]["s3"], "prefix": src_prefix}
    return {"pin": PROTEINS[name]["corpus_pin"], "sources": sources} if sources else None


SUBST = {p: c for p in PROTEINS if (c := _subst_protein(p))}
_SUBST_PROTEIN_RE = "|".join(re.escape(p) for p in SUBST) or "NOMATCH"
_SUBST_SRC_RE = "|".join(sorted({re.escape(s) for c in SUBST.values() for s in c["sources"]})) or "NOMATCH"


def _subst(w):
    return SUBST[w.protein]["sources"][w.src]


def _subst_settings(s):
    """The settings recorded in meta.json, with the same keys the reference build recorded."""
    return {
        "prune": {"max_branch_divergence": None, "max_outlier_clade_size": None,
                  "max_branch_substitution_fraction": None, "max_per_parent": s["max_per_parent"]},
        "reroot": None,
        "split": {"test_proportion": s["test_proportion"], "mutations_back": s["mutations_back"],
                  "max_clade_proportion": s["max_clade_proportion"], "seed": s["seed"]},
        "trim_begin": None,
        "trim_end": None,
        "cds": None,
        "subsample": None,
        "max_subs": s["max_subs"],
    }


for _sp in SUBST:

    rule:
        name: f"{_sp}_prep"
        input: [f"{_sp}/data/prep/{s}/gate.txt" for s in SUBST[_sp]["sources"]]

    rule:
        name: f"{_sp}_publish_prep"
        input: [f"{_sp}/data/prep/{s}/publish.s3.txt" for s in SUBST[_sp]["sources"]]


rule subst_fetch_tree:
    """Fetch a source's pinned input tree from S3 and check it strictly against the pin."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    output:
        "{protein}/data/prep/{src}/auspice_unpruned.json",
    params:
        url=lambda w: _subst(w)["tree_s3"],
        pin=lambda w: SUBST[w.protein]["pin"],
        flag=MODEL_AWS_FLAG,
    log:
        "logs/{protein}/prep/fetch_tree_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          aws s3 cp {params.flag} {params.url} {output}
          python scripts/verify_pin.py --strict {params.pin} tree_{wildcards.src} {output}
        ) 2>&1 | tee {log}
        """


rule subst_prune_tree:
    """Tip dereplication: keep at most max_per_parent leaf children per parent (no outlier pruning). The tree must
    carry its root sequence inline; a root-sequence sidecar is refused rather than silently dropped."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        tree="{protein}/data/prep/{src}/auspice_unpruned.json",
        script=f"{SUBST_SCRIPTS}/prune_tree.py",
    output:
        "{protein}/data/prep/{src}/auspice_pruned.json",
    params:
        flags=lambda w: f"--max-per-parent {_subst(w)['max_per_parent']}" if _subst(w)["max_per_parent"] else "",
        sidecar="{protein}/data/prep/{src}/auspice_unpruned_root-sequence.json",
    log:
        "logs/{protein}/prep/prune_tree_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          if [ -e {params.sidecar} ]; then echo "subst_prune_tree: root-sequence sidecars are not supported"; exit 1; fi
          python {input.script} --input {input.tree} --output {output} {params.flags}
        ) 2>&1 | tee {log}
        """


rule subst_reroot_tree:
    """Rerooting is not configured for any source, so this is a byte-identical passthrough that records reroot.json."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        tree="{protein}/data/prep/{src}/auspice_pruned.json",
        script=f"{SUBST_SCRIPTS}/reroot_tree.py",
        helper=f"{SUBST_SCRIPTS}/prune_tree.py",
    output:
        tree="{protein}/data/prep/{src}/auspice_raw.json",
        stats="{protein}/data/prep/{src}/reroot.json",
    log:
        "logs/{protein}/prep/reroot_tree_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --input {input.tree} --output {output.tree} --stats {output.stats}
        ) 2>&1 | tee {log}
        """


rule subst_branches:
    """Per-branch Hamming distance (from the tree's mutations on `gene`) and divergence."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        auspice="{protein}/data/prep/{src}/auspice_raw.json",
        script=f"{SUBST_SCRIPTS}/branches.py",
    output:
        "{protein}/data/prep/{src}/branches_raw.tsv",
    params:
        gene=lambda w: _subst(w)["gene"],
    log:
        "logs/{protein}/prep/branches_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --json {input.auspice} --gene {params.gene:q} --output {output}
        ) 2>&1 | tee {log}
        """


rule subst_split:
    """Held-out clades: walk back from random tips (seeded) and mark whole clades as test."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        branches="{protein}/data/prep/{src}/branches_raw.tsv",
        script=f"{SUBST_SCRIPTS}/train_test_split.py",
    output:
        "{protein}/data/prep/{src}/branches.tsv",
    params:
        test_proportion=lambda w: _subst(w)["test_proportion"],
        mutations_back=lambda w: _subst(w)["mutations_back"],
        max_clade_proportion=lambda w: _subst(w)["max_clade_proportion"],
        seed=lambda w: _subst(w)["seed"],
    log:
        "logs/{protein}/prep/split_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --branches-raw {input.branches} --output {output} \
              --test-proportion {params.test_proportion} --mutations-back {params.mutations_back} \
              --max-clade-proportion {params.max_clade_proportion} --seed {params.seed}
        ) 2>&1 | tee {log}
        """


rule subst_label:
    """The labeled tree: train/test on every node and a node_id namespaced by the source's analysis."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        auspice="{protein}/data/prep/{src}/auspice_raw.json",
        branches="{protein}/data/prep/{src}/branches.tsv",
        script=f"{SUBST_SCRIPTS}/label_auspice_json.py",
        helper=f"{SUBST_SCRIPTS}/provenance.py",
    output:
        "{protein}/data/prep/{src}/auspice.json",
    params:
        analysis=lambda w: _subst(w)["analysis"],
    log:
        "logs/{protein}/prep/label_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --json {input.auspice} --branches {input.branches} \
              --analysis {params.analysis:q} --output {output}
        ) 2>&1 | tee {log}
        """


rule subst_build:
    """The substitutions corpus: one record per observed point substitution (zstd JSONL), plus its accounting."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        auspice="{protein}/data/prep/{src}/auspice.json",
        script=f"{SUBST_SCRIPTS}/build_substitutions.py",
        helpers=[f"{SUBST_SCRIPTS}/genetic_code.py", f"{SUBST_SCRIPTS}/provenance.py"],
    output:
        corpus="{protein}/data/prep/{src}/substitutions.jsonl.zst",
        stats="{protein}/data/prep/{src}/substitutions.stats.json",
    params:
        analysis=lambda w: _subst(w)["analysis"],
        max_subs=lambda w: _subst(w)["max_subs"],
        level=lambda w: _subst(w)["zstd_level"],
    log:
        "logs/{protein}/prep/build_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --auspice {input.auspice} --analysis {params.analysis:q} \
              --max-subs {params.max_subs} --level {params.level} --stats {output.stats} --output {output.corpus}
        ) 2>&1 | tee {log}
        """


rule subst_meta:
    """meta.json: the input tree's fingerprint and public URL, the git commit, the settings, tree and corpus counts."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        unpruned="{protein}/data/prep/{src}/auspice_unpruned.json",
        auspice="{protein}/data/prep/{src}/auspice.json",
        corpus="{protein}/data/prep/{src}/substitutions.jsonl.zst",
        stats="{protein}/data/prep/{src}/substitutions.stats.json",
        reroot="{protein}/data/prep/{src}/reroot.json",
        script=f"{SUBST_SCRIPTS}/build_meta.py",
        helper=f"{SUBST_SCRIPTS}/build_info.py",
    output:
        "{protein}/data/prep/{src}/meta.json",
    params:
        analysis=lambda w: _subst(w)["analysis"],
        source_url=lambda w: _subst(w)["tree_s3"],
        settings=lambda w: json.dumps(_subst_settings(_subst(w)), sort_keys=True),
    log:
        "logs/{protein}/prep/meta_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --analysis {params.analysis:q} --auspice {input.auspice} \
              --unpruned {input.unpruned} --source {input.unpruned} \
              --source-type local --source-url {params.source_url:q} --settings {params.settings:q} \
              --substitutions {input.corpus} --substitutions-stats {input.stats} --reroot {input.reroot} \
              --output {output}
        ) 2>&1 | tee {log}
        """


rule subst_gate:
    """Check the build against the committed references and the pin (substitutions/gate.py); gate.txt is the receipt."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        files=expand("{{protein}}/data/prep/{{src}}/{f}", f=SUBST_FILES),
        meta="{protein}/data/prep/{src}/meta.json",
        digests="{protein}/source-data/prep/{src}.sha256",
        ref_meta="{protein}/source-data/prep/{src}.meta.json",
        script="substitutions/gate.py",
    output:
        "{protein}/data/prep/{src}/gate.txt",
    params:
        dir="{protein}/data/prep/{src}",
        pin=lambda w: SUBST[w.protein]["pin"],
    log:
        "logs/{protein}/prep/gate_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --dir {params.dir} --src {wildcards.src} --pin {params.pin} \
              --digests {input.digests} --ref-meta {input.ref_meta} --receipt {output}
        ) 2>&1 | tee {log}
        """


rule subst_publish:
    """Upload the gated build to <s3_prefix>/{protein}/prep/{src}/ (signed; never overwrites a published object)."""
    wildcard_constraints:
        protein=_SUBST_PROTEIN_RE,
        src=_SUBST_SRC_RE,
    input:
        gate="{protein}/data/prep/{src}/gate.txt",
        files=expand("{{protein}}/data/prep/{{src}}/{f}", f=SUBST_PUBLISH),
        script="substitutions/publish.py",
    output:
        "{protein}/data/prep/{src}/publish.s3.txt",
    params:
        dir="{protein}/data/prep/{src}",
        prefix=lambda w: _subst(w)["prefix"],
        names=" ".join(SUBST_PUBLISH),
    log:
        "logs/{protein}/prep/publish_{src}.txt",
    shell:
        """
        set -euo pipefail
        (
          python {input.script} --dir {params.dir} --prefix {params.prefix} --receipt {output} {params.names}
        ) 2>&1 | tee {log}
        """
