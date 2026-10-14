"""The v4 mutation-spectrum head q_psi: a per-parent, DNA-only reader of the parent ORF nucleotides that
returns 12 raw logits over the nucleotide-change types (``contour.readout.MUT_ORDER`` order).

It is its OWN nucleotide encoder -- the AA trunk (and ESM-C) never see the exact codons that mu is defined
over and identified through (synonymous codons collapse to one residue), so q_psi cannot hang off their
representation. This keeps "one object" true across the ESM-C swap: only the fitness trunk (ell) changes.

Ported from contour ``contour/mu_head.py`` (fixed 54-nt keyframe) and adapted for the *variable-length* CARD
ORFs: a padding mask + masked mean-pool replace the fixed positional pool. The head returns raw logits ``u``;
mu is formed downstream by ``KappaReadout.mu_from_spectrum`` as ``exp(u - mean(u))`` gathered by candidate
type -- the mean-centering (the one unidentified d.o.f.) and the normalization live in the readout.
"""
from __future__ import annotations

import torch
from torch import nn

# nucleotide -> id (A C G T), pad = 4. Matches ``collate_substitutions`` DNA tokenization.
DNA_VOCAB = 5
N_MUT = 12


class MuHead(nn.Module):
    """``dna_ids`` (B, L) long + ``dna_mask`` (B, L) bool -> ``u`` (B, 12) raw logits.

    Shallow Transformer over 4 nucleotide tokens + a masked mean-pool + linear. The mean-pool hands the head
    composition-like statistics (the out-of-distribution fallback -- e.g. per-family GC / Ts:Tv bias); the
    learned positional features give region sensitivity for the in-distribution lookup. Unconditioned (no z).
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, mlp_ratio: int = 4,
                 max_len: int = 1500) -> None:
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(DNA_VOCAB, d_model, padding_idx=DNA_VOCAB - 1)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * mlp_ratio, batch_first=True,
                                           norm_first=True, activation="gelu", dropout=0.0)
        self.layers = nn.TransformerEncoder(layer, n_layers)
        self.norm_out = nn.LayerNorm(d_model, elementwise_affine=False)
        self.head = nn.Linear(d_model, N_MUT)

    def forward(self, dna_ids: torch.Tensor, dna_mask: torch.Tensor) -> torch.Tensor:
        if dna_ids.size(1) > self.max_len:                     # cap over-long ORFs (spectrum ~ composition)
            dna_ids, dna_mask = dna_ids[:, :self.max_len], dna_mask[:, :self.max_len]
        x = self.tok(dna_ids) + self.pos[:, :dna_ids.size(1)]  # (B, L, d)
        x = self.layers(x, src_key_padding_mask=~dna_mask)     # attend over valid nucleotides only
        m = dna_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(1) / m.sum(1).clamp_min(1.0)      # masked mean-pool -> (B, d)
        return self.head(self.norm_out(pooled))                # (B, 12) raw logits u_psi(x)
