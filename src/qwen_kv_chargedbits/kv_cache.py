"""Physical quantized KV-cache for Transformers >= 5.27 (`CacheLayerMixin` & `Cache`).

Enforces strict physical storage invariants:
- ``method == "fp16"`` stores ONLY ``k_fp16`` and ``v_fp16`` (``torch.float16``).
- All compressed methods store ONLY ``k_packed_chunks`` / ``v_packed_chunks``
  (each a ``PackedTensor`` containing strictly ``torch.uint8`` codes and
  ``torch.float16`` metadata) and, only when an incomplete tail exists,
  ``k_residual`` / ``v_residual`` (``torch.float16``).
- Never holds uncompressed historical FP16/FP32 tensors in ``self.keys`` or
  ``self.values``.
- ``inspect_live_tensors()`` independently walks the full Python object graph
  to prove zero hidden uncompressed buffers exist anywhere in the cache object.
"""

from __future__ import annotations

import array
import dataclasses
import functools
import types
from collections import defaultdict
from typing import Any, Literal

import numpy as np
import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from .quantizers import (
    _METHOD_GROUP_SIZE,
    SUPPORTED_METHODS,
    PackedTensor,
    get_kv_axes,
    pack_tensor,
    unpack_tensor,
)

FlushPolicy = Literal["immediate", "post_return_flush", "prefill_compress_decode_stream"]
VALID_FLUSH_POLICIES: tuple[FlushPolicy, ...] = (
    "immediate",
    "post_return_flush",
    "prefill_compress_decode_stream",
)


def _resolve_axes(method: str) -> tuple[Literal["per_token", "per_channel"], Literal["per_token", "per_channel"]]:
    """Return ``(k_axis, v_axis)`` for any supported method, including ``fp16``."""
    if method == "fp16":
        return ("per_token", "per_token")
    return get_kv_axes(method)


def _move_packed_tensor(packed: PackedTensor, device: torch.device | str) -> PackedTensor:
    """Move a frozen ``PackedTensor`` to ``device`` without materializing uncompressed states."""
    target = torch.device(device)
    if packed.codes_u8.device == target and packed.meta_fp16.device == target:
        return packed
    return PackedTensor(
        method=packed.method,
        axis=packed.axis,
        orig_shape=packed.orig_shape,
        codes_u8=packed.codes_u8.to(target, non_blocking=True),
        meta_fp16=packed.meta_fp16.to(target, non_blocking=True),
    )


class PhysicalQuantizedCacheLayer(CacheLayerMixin):
    """Single-layer physical quantized KV-cache compliant with ``transformers>=5.27``.

    Unlike simulation caches, historical states are stored strictly as physical
    ``PackedTensor`` objects (``uint8`` codes + ``float16`` metadata) and optional
    bounded ``float16`` residual tail buffers; ``self.keys`` and ``self.values``
    are deliberately absent.
    """

    is_compileable = False
    is_sliding = False
    is_croppable = False
    supports_early_init = True

    def __init__(
        self,
        method: str,
        group_size: int = 64,
        flush_policy: FlushPolicy = "prefill_compress_decode_stream",
    ) -> None:
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported KV-cache method {method!r}; expected one of {SUPPORTED_METHODS}.")
        if group_size <= 0:
            raise ValueError(f"group_size must be a positive integer, got {group_size}.")
        if method != "fp16":
            req_group = _METHOD_GROUP_SIZE[method]
            if group_size % req_group != 0:
                raise ValueError(
                    f"group_size ({group_size}) must be a multiple of method {method!r}'s "
                    f"native block size ({req_group})."
                )
        if flush_policy not in VALID_FLUSH_POLICIES:
            raise ValueError(
                f"Unsupported flush_policy {flush_policy!r}; expected one of {VALID_FLUSH_POLICIES}."
            )

        # Intentionally do NOT create self.keys / self.values attributes.
        self.method: str = method
        self.group_size: int = int(group_size)
        self.flush_policy: FlushPolicy = flush_policy
        self.k_axis, self.v_axis = _resolve_axes(method)

        self.is_initialized: bool = False
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self._num_heads: int = 0
        self._head_dim: int = 0
        self._seq_len: int = 0

        # Physical storage attributes (mutually exclusive by method):
        if self.method == "fp16":
            self.k_fp16: torch.Tensor | None = None
            self.v_fp16: torch.Tensor | None = None
        else:
            self.k_packed_chunks: list[PackedTensor] = []
            self.v_packed_chunks: list[PackedTensor] = []
            self.k_residual: torch.Tensor | None = None
            self.v_residual: torch.Tensor | None = None

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"method={self.method!r}, group_size={self.group_size}, "
            f"flush_policy={self.flush_policy!r}, seq_len={self._seq_len})"
        )

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """Record tensor metadata lazily on first update (or early_initialization)."""
        if key_states.ndim != 4 or value_states.ndim != 4:
            raise ValueError(
                f"Expected 4D KV tensors [B, H, L, D], got K={tuple(key_states.shape)}, V={tuple(value_states.shape)}."
            )
        self.device = key_states.device
        self.dtype = key_states.dtype
        self.batch_size = int(key_states.shape[0])
        self._num_heads = int(key_states.shape[1])
        self._head_dim = int(key_states.shape[3])
        self.is_initialized = True

    def _unpack_chunks(self, chunks: list[PackedTensor], out_dtype: torch.dtype) -> torch.Tensor | None:
        if not chunks:
            return None
        if len(chunks) == 1:
            return unpack_tensor(chunks[0], out_dtype=out_dtype)
        return torch.cat([unpack_tensor(chunk, out_dtype=out_dtype) for chunk in chunks], dim=-2)

    def _empty_like_meta(self, out_dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(
            (getattr(self, "batch_size", 1), self._num_heads, 0, self._head_dim),
            dtype=out_dtype,
            device=self.device,
        )

    def _append_residual(self, k_fp16: torch.Tensor, v_fp16: torch.Tensor) -> None:
        if self.k_residual is None:
            self.k_residual = k_fp16.contiguous()
            self.v_residual = v_fp16.contiguous()
        else:
            assert self.v_residual is not None
            self.k_residual = torch.cat([self.k_residual, k_fp16], dim=-2).contiguous()
            self.v_residual = torch.cat([self.v_residual, v_fp16], dim=-2).contiguous()

    def _flush_residual_blocks(self, flush_all: bool = False) -> None:
        """Pack complete ``group_size`` blocks (or all residual tokens) into ``PackedTensor``."""
        if self.k_residual is None:
            return
        assert self.v_residual is not None
        res_len = int(self.k_residual.shape[-2])
        if res_len == 0:
            self.k_residual = None
            self.v_residual = None
            return

        if flush_all:
            n_flush = res_len
        else:
            n_flush = (res_len // self.group_size) * self.group_size

        if n_flush <= 0:
            return

        k_block = self.k_residual[:, :, :n_flush, :].contiguous()
        v_block = self.v_residual[:, :, :n_flush, :].contiguous()
        self.k_packed_chunks.append(pack_tensor(k_block, self.method, self.k_axis))
        self.v_packed_chunks.append(pack_tensor(v_block, self.method, self.v_axis))

        if n_flush == res_len:
            self.k_residual = None
            self.v_residual = None
        else:
            # Use .clone() rather than .contiguous() so B=1, H=1 (MQA) views release
            # the old untyped_storage() instead of retaining flushed prefix memory.
            self.k_residual = self.k_residual[:, :, n_flush:, :].clone()
            self.v_residual = self.v_residual[:, :, n_flush:, :].clone()

    def _reconstruct_stored(self, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.method == "fp16":
            if self.k_fp16 is None or self.v_fp16 is None:
                empty = self._empty_like_meta(out_dtype)
                return empty, empty.clone()
            return self.k_fp16.to(out_dtype), self.v_fp16.to(out_dtype)

        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        k_past = self._unpack_chunks(self.k_packed_chunks, out_dtype)
        v_past = self._unpack_chunks(self.v_packed_chunks, out_dtype)
        if k_past is not None and v_past is not None:
            k_parts.append(k_past)
            v_parts.append(v_past)
        if self.k_residual is not None and self.v_residual is not None:
            k_parts.append(self.k_residual.to(out_dtype))
            v_parts.append(self.v_residual.to(out_dtype))

        if not k_parts:
            empty = self._empty_like_meta(out_dtype)
            return empty, empty.clone()
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=-2), torch.cat(v_parts, dim=-2)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update physical KV storage and return ``(full_k, full_v)`` for attention."""
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        out_dtype = key_states.dtype
        q_len = int(key_states.shape[-2])
        if q_len == 0:
            return self._reconstruct_stored(out_dtype)

        # Detach and normalize to FP16 so no autograd graph or FP32 tensor can ever enter storage.
        k_in_fp16 = key_states.detach().to(dtype=torch.float16)
        v_in_fp16 = value_states.detach().to(dtype=torch.float16)

        if self.method == "fp16":
            if self.k_fp16 is None:
                self.k_fp16 = k_in_fp16.contiguous()
                self.v_fp16 = v_in_fp16.contiguous()
            else:
                assert self.v_fp16 is not None
                self.k_fp16 = torch.cat([self.k_fp16, k_in_fp16], dim=-2).contiguous()
                self.v_fp16 = torch.cat([self.v_fp16, v_in_fp16], dim=-2).contiguous()
            self._seq_len = int(self.k_fp16.shape[-2])
            return self.k_fp16.to(out_dtype), self.v_fp16.to(out_dtype)

        # Quantized storage paths according to flush_policy:
        if self.flush_policy == "immediate":
            if self.k_axis == "per_channel" and (q_len % self.group_size != 0):
                raise ValueError(
                    f"flush_policy='immediate' with per-channel Keys ({self.method}) requires "
                    f"incoming sequence length ({q_len}) to be a multiple of group_size ({self.group_size})."
                )
            if self.v_axis == "per_channel" and (q_len % self.group_size != 0):
                raise ValueError(
                    f"flush_policy='immediate' with per-channel Values ({self.method}) requires "
                    f"incoming sequence length ({q_len}) to be a multiple of group_size ({self.group_size})."
                )
            self.k_packed_chunks.append(pack_tensor(k_in_fp16.contiguous(), self.method, self.k_axis))
            self.v_packed_chunks.append(pack_tensor(v_in_fp16.contiguous(), self.method, self.v_axis))
            self.k_residual = None
            self.v_residual = None
            self._seq_len += q_len
            full_k = self._unpack_chunks(self.k_packed_chunks, out_dtype)
            full_v = self._unpack_chunks(self.v_packed_chunks, out_dtype)
            assert full_k is not None and full_v is not None
            return full_k, full_v

        if self.flush_policy == "post_return_flush":
            # 100% causally airtight chunked streaming:
            # 1. Build transient (full_k, full_v) using ONLY compressed past chunks + past residual
            #    + current causal FP16 chunk (so NO future token inside k_new leaks to an earlier
            #    token inside k_new through per-channel statistics).
            k_parts: list[torch.Tensor] = []
            v_parts: list[torch.Tensor] = []
            k_past = self._unpack_chunks(self.k_packed_chunks, out_dtype)
            v_past = self._unpack_chunks(self.v_packed_chunks, out_dtype)
            if k_past is not None and v_past is not None:
                k_parts.append(k_past)
                v_parts.append(v_past)
            if self.k_residual is not None and self.v_residual is not None:
                k_parts.append(self.k_residual.to(out_dtype))
                v_parts.append(self.v_residual.to(out_dtype))
            k_parts.append(k_in_fp16.to(out_dtype))
            v_parts.append(v_in_fp16.to(out_dtype))

            full_k = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=-2)
            full_v = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=-2)

            # 2. Immediately pack any complete group_size blocks into physical PackedTensor chunks
            #    so the persistent cache NEVER retains uncompressed historical FP16 chunks.
            self._append_residual(k_in_fp16, v_in_fp16)
            self._flush_residual_blocks(flush_all=False)
            self._seq_len += q_len
            return full_k, full_v

        # flush_policy == "prefill_compress_decode_stream"
        self._append_residual(k_in_fp16, v_in_fp16)
        if self.k_axis == "per_token" and self.v_axis == "per_token":
            self._flush_residual_blocks(flush_all=True)
        else:
            self._flush_residual_blocks(flush_all=False)
        self._seq_len += q_len
        return self._reconstruct_stored(out_dtype)

    def get_seq_length(self) -> int:
        """Return cached sequence length in O(1) without unpacking."""
        return self._seq_len

    def get_max_length(self) -> int:
        """Dynamic cache has no fixed maximum length (``-1`` in transformers>=5.27)."""
        return -1

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        """Return ``(kv_length, kv_offset)`` for causal attention mask construction."""
        kv_offset = 0
        kv_length = self.get_seq_length() + query_length
        return kv_length, kv_offset

    def reset(self) -> None:
        """Clear all stored tensors and reset layer state cleanly."""
        if self.method == "fp16":
            self.k_fp16 = None
            self.v_fp16 = None
        else:
            self.k_packed_chunks = []
            self.v_packed_chunks = []
            self.k_residual = None
            self.v_residual = None
        self._seq_len = 0
        self._num_heads = 0
        self._head_dim = 0
        self.device = None
        self.dtype = None
        self.is_initialized = False
        if hasattr(self, "batch_size"):
            del self.batch_size

    def offload(self) -> None:
        """Offload physical tensors to CPU."""
        if not self.is_initialized:
            return
        if self.method == "fp16":
            if self.k_fp16 is not None:
                self.k_fp16 = self.k_fp16.to("cpu", non_blocking=True)
            if self.v_fp16 is not None:
                self.v_fp16 = self.v_fp16.to("cpu", non_blocking=True)
        else:
            self.k_packed_chunks = [_move_packed_tensor(c, "cpu") for c in self.k_packed_chunks]
            self.v_packed_chunks = [_move_packed_tensor(c, "cpu") for c in self.v_packed_chunks]
            if self.k_residual is not None:
                self.k_residual = self.k_residual.to("cpu", non_blocking=True)
            if self.v_residual is not None:
                self.v_residual = self.v_residual.to("cpu", non_blocking=True)

    def prefetch(self) -> None:
        """Move offloaded physical tensors back to the layer's active device."""
        if not self.is_initialized or self.device is None:
            return
        if self.method == "fp16":
            if self.k_fp16 is not None and self.k_fp16.device != self.device:
                self.k_fp16 = self.k_fp16.to(self.device, non_blocking=True)
            if self.v_fp16 is not None and self.v_fp16.device != self.device:
                self.v_fp16 = self.v_fp16.to(self.device, non_blocking=True)
        else:
            self.k_packed_chunks = [_move_packed_tensor(c, self.device) for c in self.k_packed_chunks]
            self.v_packed_chunks = [_move_packed_tensor(c, self.device) for c in self.v_packed_chunks]
            if self.k_residual is not None and self.k_residual.device != self.device:
                self.k_residual = self.k_residual.to(self.device, non_blocking=True)
            if self.v_residual is not None and self.v_residual.device != self.device:
                self.v_residual = self.v_residual.to(self.device, non_blocking=True)

    def _transform_batch(self, fn_tensor: Any) -> None:
        if self.get_seq_length() == 0:
            return
        if self.method == "fp16":
            assert self.k_fp16 is not None and self.v_fp16 is not None
            self.k_fp16 = fn_tensor(self.k_fp16).contiguous()
            self.v_fp16 = fn_tensor(self.v_fp16).contiguous()
            self.batch_size = int(self.k_fp16.shape[0])
            return

        new_k_chunks: list[PackedTensor] = []
        new_v_chunks: list[PackedTensor] = []
        new_batch: int | None = None
        for kc, vc in zip(self.k_packed_chunks, self.v_packed_chunks):
            ku = fn_tensor(unpack_tensor(kc, out_dtype=torch.float16)).contiguous()
            vu = fn_tensor(unpack_tensor(vc, out_dtype=torch.float16)).contiguous()
            new_batch = int(ku.shape[0])
            new_k_chunks.append(pack_tensor(ku, self.method, self.k_axis))
            new_v_chunks.append(pack_tensor(vu, self.method, self.v_axis))
        self.k_packed_chunks = new_k_chunks
        self.v_packed_chunks = new_v_chunks
        if self.k_residual is not None and self.v_residual is not None:
            self.k_residual = fn_tensor(self.k_residual).contiguous()
            self.v_residual = fn_tensor(self.v_residual).contiguous()
            new_batch = int(self.k_residual.shape[0])
        if new_batch is not None:
            self.batch_size = new_batch

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        """Reorder cached batch dimension for beam search."""
        if self.get_seq_length() == 0:
            return
        self._transform_batch(lambda t: t.index_select(0, beam_idx.to(t.device)))

    def batch_repeat_interleave(self, repeats: int) -> None:
        """Repeat the cache ``repeats`` times along the batch dimension."""
        if repeats == 1 or self.get_seq_length() == 0:
            return
        self._transform_batch(lambda t: t.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        """Keep only ``indices`` along the batch dimension."""
        if self.get_seq_length() == 0:
            return
        self._transform_batch(lambda t: t.index_select(0, indices.to(t.device)))

    def audit_layer_bytes(self) -> dict[str, Any]:
        """Compute exact physical byte breakdown for this single layer."""
        if self.method == "fp16":
            if self.k_fp16 is None or self.v_fp16 is None:
                return {
                    "seq_len": 0,
                    "total_kv_elements": 0,
                    "compressed_kv_elements": 0,
                    "residual_kv_elements": 0,
                    "fp16_reference_bytes": 0,
                    "fp16_stored_bytes": 0,
                    "compressed_code_bytes": 0,
                    "compressed_meta_bytes": 0,
                    "compressed_total_bytes": 0,
                    "residual_fp16_bytes": 0,
                    "total_stored_bytes": 0,
                    "residual_tokens": 0,
                }
            k_bytes = int(self.k_fp16.numel() * self.k_fp16.element_size())
            v_bytes = int(self.v_fp16.numel() * self.v_fp16.element_size())
            total_elems = int(self.k_fp16.numel() + self.v_fp16.numel())
            total_bytes = k_bytes + v_bytes
            return {
                "seq_len": int(self.k_fp16.shape[-2]),
                "total_kv_elements": total_elems,
                "compressed_kv_elements": 0,
                "residual_kv_elements": 0,
                "fp16_reference_bytes": total_elems * 2,
                "fp16_stored_bytes": total_bytes,
                "compressed_code_bytes": 0,
                "compressed_meta_bytes": 0,
                "compressed_total_bytes": 0,
                "residual_fp16_bytes": 0,
                "total_stored_bytes": total_bytes,
                "residual_tokens": 0,
            }

        code_bytes = 0
        meta_bytes = 0
        comp_elems = 0
        for chunk in (*self.k_packed_chunks, *self.v_packed_chunks):
            cb = int(chunk.codes_u8.numel() * chunk.codes_u8.element_size())
            mb = int(chunk.meta_fp16.numel() * chunk.meta_fp16.element_size())
            if cb + mb != chunk.payload_bytes:
                raise AssertionError(
                    f"PackedTensor payload_bytes mismatch: {cb} + {mb} != {chunk.payload_bytes}"
                )
            code_bytes += cb
            meta_bytes += mb
            comp_elems += int(chunk.num_elements)

        res_bytes = 0
        res_elems = 0
        res_tokens = 0
        if self.k_residual is not None:
            res_bytes += int(self.k_residual.numel() * self.k_residual.element_size())
            res_elems += int(self.k_residual.numel())
            res_tokens = int(self.k_residual.shape[-2])
        if self.v_residual is not None:
            res_bytes += int(self.v_residual.numel() * self.v_residual.element_size())
            res_elems += int(self.v_residual.numel())

        total_elems = comp_elems + res_elems
        comp_total = code_bytes + meta_bytes
        total_stored = comp_total + res_bytes
        return {
            "seq_len": self._seq_len,
            "total_kv_elements": total_elems,
            "compressed_kv_elements": comp_elems,
            "residual_kv_elements": res_elems,
            "fp16_reference_bytes": total_elems * 2,
            "fp16_stored_bytes": 0,
            "compressed_code_bytes": code_bytes,
            "compressed_meta_bytes": meta_bytes,
            "compressed_total_bytes": comp_total,
            "residual_fp16_bytes": res_bytes,
            "total_stored_bytes": total_stored,
            "residual_tokens": res_tokens,
        }


class PhysicalQuantizedKVCache(Cache):
    """Multi-layer physical quantized KV-cache with live-tensor byte auditing."""

    def __init__(
        self,
        method: str,
        group_size: int = 64,
        flush_policy: FlushPolicy = "prefill_compress_decode_stream",
        offloading: bool = False,
        offload_only_non_sliding: bool = True,
    ) -> None:
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported KV-cache method {method!r}; expected one of {SUPPORTED_METHODS}.")
        if group_size <= 0:
            raise ValueError(f"group_size must be a positive integer, got {group_size}.")
        if method != "fp16":
            req_group = _METHOD_GROUP_SIZE[method]
            if group_size % req_group != 0:
                raise ValueError(
                    f"group_size ({group_size}) must be a multiple of method {method!r}'s "
                    f"native block size ({req_group})."
                )
        if flush_policy not in VALID_FLUSH_POLICIES:
            raise ValueError(
                f"Unsupported flush_policy {flush_policy!r}; expected one of {VALID_FLUSH_POLICIES}."
            )

        self.method: str = method
        self.group_size: int = int(group_size)
        self.flush_policy: FlushPolicy = flush_policy

        super().__init__(
            layer_class_to_replicate=functools.partial(
                PhysicalQuantizedCacheLayer,
                method=self.method,
                group_size=self.group_size,
                flush_policy=self.flush_policy,
            ),
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )

    def audit_storage_bytes(self) -> dict[str, Any]:
        """Return exact physical byte and bits-per-weight accounting across all layers."""
        num_layers = len(self.layers)
        seq_len = self.get_seq_length(0) if num_layers > 0 else 0

        total_kv_elements = 0
        compressed_kv_elements = 0
        residual_kv_elements = 0
        fp16_reference_bytes = 0
        compressed_code_bytes = 0
        compressed_meta_bytes = 0
        compressed_total_bytes = 0
        residual_fp16_bytes = 0
        total_stored_bytes = 0
        residual_tokens_list: list[int] = []

        for layer in self.layers:
            if not isinstance(layer, PhysicalQuantizedCacheLayer):
                raise TypeError(f"Unexpected cache layer type: {type(layer).__name__}")
            info = layer.audit_layer_bytes()
            total_kv_elements += info["total_kv_elements"]
            compressed_kv_elements += info["compressed_kv_elements"]
            residual_kv_elements += info["residual_kv_elements"]
            fp16_reference_bytes += info["fp16_reference_bytes"]
            compressed_code_bytes += info["compressed_code_bytes"]
            compressed_meta_bytes += info["compressed_meta_bytes"]
            compressed_total_bytes += info["compressed_total_bytes"]
            residual_fp16_bytes += info["residual_fp16_bytes"]
            total_stored_bytes += info["total_stored_bytes"]
            residual_tokens_list.append(info["residual_tokens"])

        if self.method == "fp16":
            compressed_bpw = 16.0 if total_kv_elements > 0 else 0.0
        else:
            compressed_bpw = (
                (compressed_total_bytes * 8.0) / compressed_kv_elements
                if compressed_kv_elements > 0
                else 0.0
            )

        effective_total_bpw = (
            (total_stored_bytes * 8.0) / total_kv_elements if total_kv_elements > 0 else 0.0
        )
        compression_ratio_vs_fp16 = (
            (fp16_reference_bytes / total_stored_bytes) if total_stored_bytes > 0 else 0.0
        )

        # All layers observe identical sequence length; report single int if uniform else max
        if not residual_tokens_list:
            residual_tokens_per_layer = 0
        elif len(set(residual_tokens_list)) == 1:
            residual_tokens_per_layer = residual_tokens_list[0]
        else:
            residual_tokens_per_layer = max(residual_tokens_list)

        compressed_token_fraction = (
            (seq_len - residual_tokens_per_layer) / seq_len if seq_len > 0 else 1.0
        )
        if self.method == "fp16":
            compressed_token_fraction = 0.0

        return {
            "method": self.method,
            "group_size": self.group_size,
            "flush_policy": self.flush_policy,
            "num_layers": num_layers,
            "seq_len": seq_len,
            "total_kv_elements": total_kv_elements,
            "compressed_kv_elements": compressed_kv_elements,
            "residual_kv_elements": residual_kv_elements,
            "fp16_reference_bytes": fp16_reference_bytes,
            "compressed_code_bytes": compressed_code_bytes,
            "compressed_meta_bytes": compressed_meta_bytes,
            "compressed_total_bytes": compressed_total_bytes,
            "residual_fp16_bytes": residual_fp16_bytes,
            "total_stored_bytes": total_stored_bytes,
            "compressed_bpw": round(compressed_bpw, 9),
            "effective_total_bpw": round(effective_total_bpw, 9),
            "compression_ratio_vs_fp16": round(compression_ratio_vs_fp16, 9),
            "residual_tokens_per_layer": residual_tokens_per_layer,
            "compressed_token_fraction": round(compressed_token_fraction, 9),
        }

    def inspect_live_tensors(self) -> dict[str, Any]:
        """Independently walk the full Python object graph of ``self`` and verify every live tensor.

        Proves by direct graph traversal (avoiding cycles via ``id()``) that:
        1. Total walked tensor bytes == ``audit_storage_bytes()["total_stored_bytes"]``.
        2. For non-FP16 methods, ZERO ``float32``/``float64``/``bfloat16`` tensors exist anywhere
           in the cache object.
        3. For non-FP16 methods, ZERO ``float16`` tensors exist outside ``meta_fp16``,
           ``k_residual``, and ``v_residual`` (and every ``uint8`` tensor lives in ``codes_u8``).
        4. For ``fp16``, every tensor is ``torch.float16`` in ``k_fp16`` or ``v_fp16``.
        """
        visited_containers: set[int] = set()
        seen_tensors: set[int] = set()
        bytes_by_dtype: dict[str, int] = defaultdict(int)
        bytes_by_dtype_and_field: dict[str, int] = defaultdict(int)
        tensor_counts_by_dtype_and_field: dict[str, int] = defaultdict(int)
        forbidden_tensors: list[dict[str, Any]] = []
        total_walked_bytes = 0
        total_untyped_storage_bytes = 0
        num_live_tensors = 0

        skip_types = (
            type,
            types.ModuleType,
            types.FunctionType,
            types.BuiltinFunctionType,
            types.MethodType,
            torch.dtype,
            torch.device,
            int,
            float,
            str,
            bool,
            type(None),
        )

        allowed_quant_fp16_fields = {"meta_fp16", "k_residual", "v_residual"}
        allowed_quant_u8_fields = {"codes_u8"}
        allowed_fp16_fields = {"k_fp16", "v_fp16"}

        def _walk(obj: Any, path: str, owner_field: str) -> None:
            nonlocal total_walked_bytes, total_untyped_storage_bytes, num_live_tensors

            if isinstance(obj, torch.Tensor):
                tid = id(obj)
                if tid in seen_tensors:
                    return
                seen_tensors.add(tid)
                nbytes = int(obj.numel() * obj.element_size())
                storage_bytes = int(obj.untyped_storage().nbytes())
                dtype_str = str(obj.dtype)
                key = f"{dtype_str}::{owner_field}"
                total_walked_bytes += nbytes
                total_untyped_storage_bytes += storage_bytes
                num_live_tensors += 1
                bytes_by_dtype[dtype_str] += nbytes
                bytes_by_dtype_and_field[key] += nbytes
                tensor_counts_by_dtype_and_field[key] += 1

                if storage_bytes != nbytes:
                    forbidden_tensors.append(
                        {
                            "path": path,
                            "owner_field": owner_field,
                            "dtype": dtype_str,
                            "shape": list(obj.shape),
                            "bytes": nbytes,
                            "storage_bytes": storage_bytes,
                            "reason": "untyped_storage().nbytes() exceeds logical numel()*element_size() (aliased/retained storage leak)",
                        }
                    )

                if self.method == "fp16":
                    if obj.dtype != torch.float16 or owner_field not in allowed_fp16_fields:
                        forbidden_tensors.append(
                            {
                                "path": path,
                                "owner_field": owner_field,
                                "dtype": dtype_str,
                                "shape": list(obj.shape),
                                "bytes": nbytes,
                                "reason": "fp16 method allows only float16 in k_fp16/v_fp16",
                            }
                        )
                else:
                    if obj.dtype in (torch.float32, torch.float64, torch.bfloat16):
                        forbidden_tensors.append(
                            {
                                "path": path,
                                "owner_field": owner_field,
                                "dtype": dtype_str,
                                "shape": list(obj.shape),
                                "bytes": nbytes,
                                "reason": "high-precision float tensor forbidden in quantized cache",
                            }
                        )
                    elif obj.dtype == torch.float16:
                        if owner_field not in allowed_quant_fp16_fields:
                            forbidden_tensors.append(
                                {
                                    "path": path,
                                    "owner_field": owner_field,
                                    "dtype": dtype_str,
                                    "shape": list(obj.shape),
                                    "bytes": nbytes,
                                    "reason": "uncompressed float16 tensor outside meta_fp16/k_residual/v_residual",
                                }
                            )
                    elif obj.dtype == torch.uint8:
                        if owner_field not in allowed_quant_u8_fields:
                            forbidden_tensors.append(
                                {
                                    "path": path,
                                    "owner_field": owner_field,
                                    "dtype": dtype_str,
                                    "shape": list(obj.shape),
                                    "bytes": nbytes,
                                    "reason": "uint8 tensor outside codes_u8",
                                }
                            )
                    else:
                        forbidden_tensors.append(
                            {
                                "path": path,
                                "owner_field": owner_field,
                                "dtype": dtype_str,
                                "shape": list(obj.shape),
                                "bytes": nbytes,
                                "reason": f"unexpected tensor dtype {dtype_str} in quantized cache",
                            }
                        )
                return

            if isinstance(obj, np.ndarray):
                forbidden_tensors.append(
                    {
                        "path": path,
                        "owner_field": owner_field,
                        "dtype": f"numpy.{obj.dtype}",
                        "shape": list(obj.shape),
                        "bytes": int(obj.nbytes),
                        "reason": "untracked numpy.ndarray buffer forbidden inside PhysicalQuantizedKVCache",
                    }
                )
                return

            if isinstance(obj, (bytes, bytearray, memoryview, array.array)):
                nbytes = int(obj.nbytes) if isinstance(obj, memoryview) else int(len(obj) * (obj.itemsize if isinstance(obj, array.array) else 1))
                if nbytes > 0:
                    forbidden_tensors.append(
                        {
                            "path": path,
                            "owner_field": owner_field,
                            "dtype": type(obj).__name__,
                            "shape": [nbytes],
                            "bytes": nbytes,
                            "reason": f"untracked raw binary buffer ({type(obj).__name__}) forbidden inside PhysicalQuantizedKVCache",
                        }
                    )
                return

            if isinstance(obj, skip_types):
                return

            oid = id(obj)
            if oid in visited_containers:
                return
            visited_containers.add(oid)

            if isinstance(obj, (list, tuple, set, frozenset)):
                for idx, item in enumerate(obj):
                    _walk(item, f"{path}[{idx}]", owner_field)
                return

            if isinstance(obj, dict):
                for k, v in obj.items():
                    _walk(v, f"{path}[{k!r}]", str(k))
                return

            if isinstance(obj, functools.partial):
                _walk(obj.args, f"{path}.args", f"{owner_field}.args")
                _walk(obj.keywords, f"{path}.keywords", f"{owner_field}.keywords")
                return

            walked_names: set[str] = set()
            if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                for f in dataclasses.fields(obj):
                    walked_names.add(f.name)
                    _walk(getattr(obj, f.name), f"{path}.{f.name}", f.name)

            obj_dict = getattr(obj, "__dict__", None)
            if isinstance(obj_dict, dict):
                for k, v in obj_dict.items():
                    if k not in walked_names:
                        walked_names.add(k)
                        _walk(v, f"{path}.{k}", str(k))

            # Also inspect __slots__ across the MRO so slot-only objects cannot hide tensors.
            for cls in type(obj).__mro__:
                slots = getattr(cls, "__slots__", ())
                if isinstance(slots, str):
                    slots = (slots,)
                for slot_name in slots:
                    if slot_name in ("__dict__", "__weakref__") or slot_name in walked_names:
                        continue
                    if hasattr(obj, slot_name):
                        walked_names.add(slot_name)
                        _walk(getattr(obj, slot_name), f"{path}.{slot_name}", str(slot_name))

        _walk(self, "cache", "root")

        audit = self.audit_storage_bytes()
        audited_bytes = int(audit["total_stored_bytes"])

        if total_walked_bytes != audited_bytes:
            raise AssertionError(
                f"Live-tensor audit mismatch for method={self.method!r}: "
                f"walked {total_walked_bytes} bytes != audited {audited_bytes} bytes. "
                f"Breakdown: {dict(bytes_by_dtype_and_field)}"
            )
        if forbidden_tensors:
            raise AssertionError(
                f"Forbidden live tensors detected in PhysicalQuantizedKVCache(method={self.method!r}): "
                f"{forbidden_tensors}"
            )

        return {
            "method": self.method,
            "num_live_tensors": num_live_tensors,
            "total_walked_bytes": total_walked_bytes,
            "total_untyped_storage_bytes": total_untyped_storage_bytes,
            "audited_stored_bytes": audited_bytes,
            "bytes_match_audit": True,
            "storage_exact_match": total_untyped_storage_bytes == total_walked_bytes,
            "bytes_by_dtype": dict(sorted(bytes_by_dtype.items())),
            "bytes_by_dtype_and_field": dict(sorted(bytes_by_dtype_and_field.items())),
            "tensor_counts_by_dtype_and_field": dict(sorted(tensor_counts_by_dtype_and_field.items())),
            "forbidden_tensors": [],
            "passed": True,
        }


__all__ = [
    "FlushPolicy",
    "VALID_FLUSH_POLICIES",
    "PhysicalQuantizedCacheLayer",
    "PhysicalQuantizedKVCache",
]
