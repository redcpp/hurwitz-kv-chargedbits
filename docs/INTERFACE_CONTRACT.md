# Interface Contract (`src/qwen_kv_chargedbits`)

Immutable module boundary specification for parallel Builders A, B, and C.

## Module Layout
- `src/qwen_kv_chargedbits/__init__.py` — exports public API.
- `src/qwen_kv_chargedbits/primitives.py` — pure mathematical primitives, exact codebooks, reversible gates, orthogonal mixing matrices.
- `src/qwen_kv_chargedbits/quantizers.py` — physical byte-exact pack/unpack quantizers (PyTorch MPS & CPU).
- `src/qwen_kv_chargedbits/kv_cache.py` — `transformers>=5.27` `CacheLayerMixin` & `Cache` physical KV-cache implementation + recursive live-tensor byte auditor.
- `src/qwen_kv_chargedbits/benchmarks.py` — WikiText-2 causal streaming PPL, Long-Context exact retrieval (Passkey/Needle-in-a-Haystack), side-by-side generation, scaling-curve runner.

## Exact Data Structures & Signatures

### 1. `primitives.py`
- `LUT_4BIT: np.ndarray` (`uint8[16]`), `INV_LUT_4BIT: np.ndarray` (`uint8[16]`)
- `LUT_8BIT: np.ndarray` (`uint8[256]`), `INV_LUT_8BIT: np.ndarray` (`uint8[256]`) — nibble-wise $\Gamma = \gamma \otimes \gamma$
- `LLOYD_MAX_1D_2BIT: np.ndarray` (`float64[4]`) = `[-1.51041761, -0.45278003, 0.45278003, 1.51041761]`
- `build_coprime_permutation(dim: int, stride: int = 37, offset: int = 13) -> tuple[np.ndarray, np.ndarray]`
- `build_balanced_signs(dim: int = 64) -> np.ndarray` (`float64[dim]` with entries in `{-1.0, +1.0}`)
- `build_hadamard_matrix(n: int = 64) -> np.ndarray` (`float64[n, n]`, orthogonal $H^T H = I$)
- `build_hurwitz_orthogonal_64() -> np.ndarray` (`float64[64, 64]`, $L(q_H)^{\otimes 3}$, orthogonal $Q^T Q = I$)
- `build_mixing_matrix(dim: int = 64, kind: str = "hadamard") -> np.ndarray` ($M = Q_{64} \cdot \mathrm{diag}(s) \cdot P_{\text{move\_q}}$, exact orthogonal)
- `enumerate_hurwitz_256_pure() -> np.ndarray` (`float64[256, 4]`, 256 closed Hurwitz quaternion orbits optimally scaled for $\mathcal{N}(0, I_4)$)
- `get_hurwitz_4d_vq_codebook() -> np.ndarray` (`float64[256, 4]`, deterministic cached Hurwitz-seeded 4D Gaussian VQ codebook, zero LLM data, verified sha256)
- `verify_shannon_entropy_conservation(probs: np.ndarray, lut: np.ndarray) -> float` (returns $|\Delta H|$)

### 2. `quantizers.py`
```python
@dataclass(frozen=True)
class PackedTensor:
    method: str
    axis: Literal["per_token", "per_channel"]
    orig_shape: tuple[int, ...]          # (B, H, L, D)
    codes_u8: torch.Tensor               # dtype=torch.uint8 ONLY (packed 2-bit or 8-bit 4D codes)
    meta_fp16: torch.Tensor              # dtype=torch.float16 ONLY (scales/means/zeros)

    @property
    def payload_bytes(self) -> int:
        return self.codes_u8.numel() * self.codes_u8.element_size() + self.meta_fp16.numel() * self.meta_fp16.element_size()

    @property
    def num_elements(self) -> int: ...

    @property
    def fp16_reference_bytes(self) -> int:
        return self.num_elements * 2

    @property
    def effective_bpw(self) -> float:
        return (self.payload_bytes * 8.0) / self.num_elements

    @property
    def compression_ratio_vs_fp16(self) -> float:
        return self.fp16_reference_bytes / self.payload_bytes

    def to_raw_bytes(self) -> bytes:
        """Concatenate raw uint8 code bytes + raw float16 metadata bytes (exact physical payload)."""
        ...

    @classmethod
    def from_raw_bytes(
        cls,
        raw: bytes,
        method: str,
        axis: Literal["per_token", "per_channel"],
        orig_shape: tuple[int, ...],
        device: str | torch.device = "cpu",
    ) -> "PackedTensor":
        """Reconstruct PackedTensor strictly from raw physical bytes (proves zero hidden precision)."""
        ...
```

Supported `method` identifiers (ALL compressed methods MUST have exact `effective_bpw == 2.500` and `compression_ratio_vs_fp16 == 6.40` on every block of 64 elements!):
- `"fp16"`: Uncompressed FP16 baseline (`16.000 bpw`, `1.00x`).
- `"group_int2"`: Per-token symmetric uniform 2-bit, `G=32`, 1 FP16 absmax scale per 32 elems (`codes_u8` 4 codes/byte + `meta_fp16` `[N_groups, 1]` = `2.500 bpw`).
- `"group_nf2"`: Per-token true Gaussian Lloyd-Max 2-bit (`LLOYD_MAX_1D_2BIT`), `G=32`, 1 FP16 RMS scale per 32 elems (`2.500 bpw`).
- `"kivi_2bit"`: ICML 2024 asymmetric min-max 2-bit, `G=64`, FP16 `(min, scale)` per 64 elems (`2.500 bpw`). Keys quantized `"per_channel"` (along seq dim `L`), Values quantized `"per_token"` (along `head_dim` `D`).
- `"chargedbits_v0"`: Original per-token 2D dipole quantizer from `chargedbits_kv_benchmark.py`, `G=64`, 32 4-bit reversible nibbles in 16 bytes `uint8` + 2 FP16 `(core_rms, amax)` (`2.500 bpw`).
- `"chargedbits_v2_pertoken"`: Evolved `ChargedBits-v2` (Hurwitz-4D VQ + $M_{64}$ + `W.proj` 2-step + $\Gamma \in S_{256}$), BOTH K and V quantized `"per_token"` (`G=64`, `R=0` immediate compression, `2.500 bpw`).
- `"chargedbits_v2_dualaxis"`: Evolved `ChargedBits-v2` (Hurwitz-4D VQ + $M_{64}$ + `W.proj` 2-step + $\Gamma \in S_{256}$), Keys quantized `"per_channel"` (`G=64` along `L`) and Values quantized `"per_token"` (`G=64` along `D`) — exact same axis layout and streaming residual policy as `kivi_2bit` (`2.500 bpw`).
- `"chargedbits_v2_pure_hurwitz"`: Ablation variant using pure algebraic 256-point Hurwitz quaternion lattice (zero Lloyd-Max refinement), dual-axis (`2.500 bpw`).

Functions:
- `get_kv_axes(method: str) -> tuple[Literal["per_token", "per_channel"], Literal["per_token", "per_channel"]]` (returns `(k_axis, v_axis)`)
- `pack_tensor(x: torch.Tensor, method: str, axis: Literal["per_token", "per_channel"]) -> PackedTensor`
- `unpack_tensor(packed: PackedTensor, out_dtype: torch.dtype = torch.float16) -> torch.Tensor`
- `SUPPORTED_METHODS: tuple[str, ...]`

### 3. `kv_cache.py`
- `PhysicalQuantizedCacheLayer(CacheLayerMixin)`:
  - Args: `method: str`, `group_size: int = 64`, `residual_length: int = 0`
  - Stores ONLY:
    - `self.k_packed_chunks: list[PackedTensor]` (each strictly `uint8` + `float16` ONLY!)
    - `self.v_packed_chunks: list[PackedTensor]` (each strictly `uint8` + `float16` ONLY!)
    - `self.k_residual: torch.Tensor | None` (FP16 tail buffer of length `<= residual_length`, ONLY for incomplete chunks when `residual_length > 0` or `k_axis == "per_channel"`!)
    - `self.v_residual: torch.Tensor | None` (FP16 tail buffer matching `k_residual` length)
    - When `method == "fp16"`: stores `self.k_fp16` and `self.v_fp16` directly (`torch.float16`).
  - **CRITICAL FAIRNESS & CAUSALITY RULE:**
    - When `residual_length == 0` AND `k_axis == "per_token"` AND `v_axis == "per_token"`: EVERY incoming chunk of ANY length is immediately packed into `PackedTensor` (`k_residual is None`, `v_residual is None`).
    - When `k_axis == "per_channel"` (or `residual_length > 0`):
      - New tokens append to `k_residual` / `v_residual` (FP16).
      - **Causal Streaming Rule:** If `flush_mode == "strict_causal"` (used for WikiText-2 streaming PPL with `residual_length = 64`):
        - During `update(k_new, v_new)` where `k_new` has length `q_len` (e.g. `q_len = 64` or `1`):
        - Any tokens ALREADY in `residual` BEFORE this call that form complete groups of `64` are flushed FIRST (BEFORE returning `k, v` for the current step!), OR even simpler and 100% causal:
          - On step $t$: existing `k_packed_chunks` + `k_residual` are strictly past tokens!
          - First, concatenate `k_new` to `k_residual`.
          - Wait: if `q_len = 64` in chunked causal PPL, `k_new` are the tokens BEING SCORED right now! They MUST NOT be quantized per-channel together with each other BEFORE scoring them (that would leak token $t+63$ into token $t$'s key scale!).
          - So in `"strict_causal"` mode:
            1. Compute `full_k = cat([unpack_all(k_packed_chunks), k_residual_old, k_new])`, `full_v = cat([unpack_all(v_packed_chunks), v_residual_old, v_new])` — notice `k_new` itself is NOT per-channel quantized with its future peers yet! (For per-token methods with `residual_length=0`, `k_new` IS quantized per-token immediately because per-token has ZERO future leakage! And when `residual_length=64` in the fair streaming track, BOTH per-token methods AND dual-axis methods keep the exact same `<= 64` active tail tokens in `residual` so bytes are 100% IDENTICAL across methods!)
            2. THEN append `k_new, v_new` to `residual`, and whenever `residual.shape[-2] >= group_size` and we have at least `residual_length` left (or after scoring the chunk of 64, flush complete blocks of 64 into `k_packed_chunks` / `v_packed_chunks` so the NEXT chunk attends to 100% compressed past tokens!).
          - Let's make `flush_policy` explicit and crystal clear:
            - `"immediate"` (`residual_length = 0`, valid for per-token methods, AND for prefill-then-decode when `seq_len % 64 == 0`!): packs incoming tokens immediately during `update()`, returning ONLY unpacked quantized `k, v` (`residual` is `None` after every complete multiple of 64).
            - `"post_return_flush"` (used for 100% causally airtight chunked WikiText-2 PPL with chunk size `C = 64`, `residual_length = 64`!):
              - On chunk $b$ (`64` new tokens):
                - All past chunks `0 .. b-1` are ALREADY compressed in `k_packed_chunks` / `v_packed_chunks` (`2.500 bpw`).
                - Current chunk `b` (`64` tokens) is kept in FP16 for scoring chunk `b` causally (ZERO future token leakage within chunk `b`!), AND IMMEDIATELY after returning `(full_k, full_v)` for chunk `b`, chunk `b` is compressed into `k_packed_chunks` / `v_packed_chunks` and `k_residual` / `v_residual` is cleared (`None`)!
              - **WAIT A SECOND!! CHECK THAT!!**
                - Does chunk `b` ever see future tokens from chunk `b` via per-channel quantization? **NEVER!!** (Because chunk `b` is in FP16 while scoring chunk `b`, and every past chunk `0 .. b-1` is strictly in the past!)
                - Does EVERY past token `0 .. 64b - 1` attend via **100% physically quantized 2.500 bpw KV-cache**? **YES!!** (At $L = 2048$, 96.9% of all KV pairs attended to across the sequence are quantized — and during the final chunk `[1984..2047]`, 1984/2048 = 96.9% of cache is 2.500 bpw; AND after the final chunk returns, `k_residual` is `None`, so 100% of the stored cache is 2.500 bpw!)
                - Does `KIVI-2bit`, `ChargedBits-v2-DualAxis`, `Group-INT2`, `Group-NF2`, and `ChargedBits-v0` ALL share the **EXACT SAME active-chunk FP16 rule** in Track B (Streaming PPL), while Track A (`R = 0`, `flush_policy="immediate"`) tests **100.0% compressed per-token PPL** with ZERO FP16 tokens ever?! **YES!! 100% SYMMETRIC AND AIRTIGHT!!**
            - `"prefill_compress_decode_stream"` (used for Long-Context Needle-in-a-Haystack & Generation!):
              - On prompt prefill of length $P$ (multiple of 64): packs ALL $P$ prompt tokens into physical `PackedTensor` chunks immediately (`k_residual = None`, **100.0% compressed at exact 2.500 bpw = 6.40x vs FP16**!) and returns the unpacked quantized prompt K, V.
              - On each autoregressive decode token ($q_{\text{len}} = 1$):
                - For `per_token` methods: immediately packs the new token (`residual = None`, exact 2.500 bpw always!).
                - For `per_channel` K methods (`kivi_2bit`, `chargedbits_v2_dualaxis`): appends the single decode token to `k_residual` / `v_residual` (FP16) until 64 decode tokens accumulate, then flushes the 64-token block into `PackedTensor` (`exact KIVI paper streaming semantics!`), AND `audit_storage_bytes()` reports **BOTH** `compressed_bytes`, `residual_bytes`, `total_bytes`, `compressed_bpw` (`2.500`), and `effective_total_bpw` (including every byte of `residual`!) so NOTHING is ever hidden!

- `PhysicalQuantizedKVCache(Cache)`:
  - Subclasses `transformers.cache_utils.Cache` (`transformers==5.27.1`).
  - Methods: `audit_storage_bytes() -> dict[str, Any]` and `inspect_live_tensors() -> dict[str, Any]` (walks `__dict__` recursively to prove ZERO hidden uncompressed FP16/FP32 historical tensors exist in the cache!).

### 4. `pyproject.toml`
Ensure `src` layout is importable cleanly (`[tool.hatch.build.targets.wheel]` or `[build-system]` + `uv pip install -e .` / `pythonpath = ["src"]` in pytest config).
