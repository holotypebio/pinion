"""Standard genetic code: the DNA codon table and a tolerant translator.

Shared by usher_build_auspice_raw.py (synthesizing UShER aa mutations) and
build_substitutions.py (classifying observed substitutions). Uses Biopython's
standard table; a codon with any non-ACGT base translates to 'X', stops to '*'.
"""

from Bio.Data.CodonTable import standard_dna_table

CODON_TABLE = dict(standard_dna_table.forward_table)
CODON_TABLE.update({codon: "*" for codon in standard_dna_table.stop_codons})


def translate(nuc):
    """Translate an in-frame nucleotide string; codons with any non-ACGT base -> 'X'."""
    return "".join(CODON_TABLE.get(nuc[i:i + 3], "X") for i in range(0, len(nuc) - 2, 3))


def codon_aa(codon):
    """Amino acid for a single 3-nt codon ('*' stop, 'X' if any non-ACGT base)."""
    return CODON_TABLE.get(codon, "X")
