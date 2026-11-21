"""Pin the node_id contract — these vectors are shared with the consumer (pinocchio).

If any of these change, every id embedded in already-published FASTA/JSONL and stamped on
the Auspice trees is invalidated, and cross-repo joins break silently. Treat as frozen.
"""

from provenance import node_id


def test_node_id_pinned_vectors():
    assert node_id("trellis-18aa-KEVT-phylo", "NODE_0000") == "29450f1306ddfb3069c5"
    assert node_id("trellis-18aa-KEVT-phylo", "TIP_2963") == "73c5ddb101fd97402582"
    assert node_id("bac120-actinomycetota-PF00380.20-sm", "NODE_0000") == "d5b1dfbcba105d89c01c"


def test_node_id_shape_and_determinism():
    i = node_id("x", "y")
    assert len(i) == 20 and all(c in "0123456789abcdef" for c in i)
    assert node_id("x", "y") == node_id("x", "y")


def test_node_id_namespaced_by_analysis():
    # same node name in different trees must not collide
    assert node_id("A", "NODE_0000") != node_id("B", "NODE_0000")
