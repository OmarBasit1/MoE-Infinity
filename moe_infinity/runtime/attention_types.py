from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class KVCacheSpec:
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    block_size: int
    # Every transformer layer's paged attention shares one PagedAttentionBackend
    # instance (set via a classvar on the *PagedAttention class), so the cache
    # tensors need their own per-layer slot or layer N+1's write clobbers layer
    # N's data before it's ever read back. Defaults to 1 for existing
    # single-layer tests/callers.
    num_layers: int = 1

    @property
    def page_size_bytes(self) -> int:
        dtype_size = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4}[
            self.dtype
        ]
        return (
            self.block_size * self.num_kv_heads * self.head_dim * dtype_size * 2
        )


@dataclass
class AttentionMetadata:
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    max_seq_len: int
    num_prefill_tokens: int
    num_decode_tokens: int
    slot_mapping: torch.Tensor
    is_prefill: bool
    # Per-sequence query length for this step. None means qo_len == seq_len
    # (whole-prompt prefill / single-token decode). Set when a prefill
    # sequence attends to KV context beyond what it contributes as queries
    # this step (chunked prefill: kv_len > qo_len).
    query_lens: Optional[torch.Tensor] = None
