#!/usr/bin/env python3
"""Hermetic A/B for byte versus packed-int32 speculative-attention KV loads.

The production int8-per-token-head cache has a padded head stride of 260 bytes.
That is four-byte aligned but misaligns odd KV heads for wider byte-vector loads.
This benchmark keeps the cache, scales, attention math, and output reduction
unchanged while comparing:

* ``byte``: the installed ``SpecDecodeAttention`` implementation;
* ``packed_int32``: a benchmark-local Triton partial kernel that reads four
  identical int8 values through each aligned int32 load and unpacks them before
  entering the installed arithmetic path.

Nothing is patched or installed. Imports of torch, Triton, and vLLM are lazy so
``--plan`` and the offline tests run without CUDA or a vLLM import.

GPU use (only when the production model is idle):

    venv/bin/python bench/int8_spec_attn_load_ab.py --run \
      --output /tmp/int8-spec-attn-ab.json

Offline matrix/provenance preview:

    python3 bench/int8_spec_attn_load_ab.py --plan
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


SCHEMA_VERSION = 1
DEFAULT_CONTEXTS = (1_000, 8_000, 32_000, 64_000, 115_000, 128_000)
DEFAULT_SEGMENTS = (16, 32)
LOAD_ARMS = ("byte", "packed_int32")
H_Q = 24
H_KV = 4
HEAD_DIM = 256
PADDED_HEAD_DIM = HEAD_DIM + 4
BLOCK_SIZE = 480
QUERY_LEN = 4
SEED = 20260824


@dataclass(frozen=True)
class Case:
    context: int
    segments: int
    query_len: int = QUERY_LEN


def cases(
    contexts: Sequence[int] = DEFAULT_CONTEXTS,
    segments: Sequence[int] = DEFAULT_SEGMENTS,
    query_len: int = QUERY_LEN,
) -> tuple[Case, ...]:
    """Return the stable context-major experiment matrix."""
    if not contexts or not segments:
        raise ValueError("contexts and segments must both be nonempty")
    if query_len <= 0:
        raise ValueError("query_len must be positive")
    if any(value <= 0 for value in (*contexts, *segments)):
        raise ValueError("contexts and segments must contain positive integers")
    return tuple(Case(c, s, query_len) for c in contexts for s in segments)


def signed_bytes_from_u32(word: int) -> tuple[int, int, int, int]:
    """Little-endian int32 unpack used as the pure reference for the Triton arm."""
    unsigned = word & 0xFFFF_FFFF
    return tuple(
        byte if byte < 128 else byte - 256
        for byte in ((unsigned >> shift) & 0xFF for shift in (0, 8, 16, 24))
    )  # type: ignore[return-value]


def u32_from_signed_bytes(values: Sequence[int]) -> int:
    """Pack four signed bytes exactly as a little-endian int32 cache view does."""
    if len(values) != 4 or any(value < -128 or value > 127 for value in values):
        raise ValueError("expected exactly four signed int8 values")
    return struct.unpack("<I", struct.pack("<4b", *values))[0]


def _sha256(path: pathlib.Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def plan_payload(matrix: Iterable[Case]) -> dict[str, object]:
    script = pathlib.Path(__file__).resolve()
    root = script.parents[1]
    installed_kernel = (
        root
        / "venv/lib/python3.12/site-packages/vllm/v1/attention/ops/spec_decode_attn.py"
    )
    rows = []
    for case in matrix:
        blocks = math.ceil(case.context / BLOCK_SIZE)
        rows.append(
            {
                **asdict(case),
                "arms": list(LOAD_ARMS),
                "cache_blocks": blocks,
                "head_stride_bytes": PADDED_HEAD_DIM,
                "head_stride_int32": PADDED_HEAD_DIM // 4,
            }
        )
    return {
        "schema": SCHEMA_VERSION,
        "kind": "int8-spec-attn-load-ab-plan",
        "seed": SEED,
        "shape": {
            "h_q": H_Q,
            "h_kv": H_KV,
            "head_dim": HEAD_DIM,
            "padded_head_dim": PADDED_HEAD_DIM,
            "block_size": BLOCK_SIZE,
            "scales": "inline-fp32-alias-of-final-four-head-bytes",
        },
        "parity": {
            "byte_vs_packed": "exact",
            "segments_16_vs_32_max_abs": 0.002,
            "segments_16_vs_32_mean_abs": 0.0002,
        },
        "cases": rows,
        "provenance": {
            "benchmark": str(script),
            "benchmark_sha256": _sha256(script),
            "installed_kernel": str(installed_kernel),
            "installed_kernel_sha256": _sha256(installed_kernel),
        },
    }


def _install_gpu_kernel():
    """Define the candidate kernel lazily and return its callable wrapper.

    The installed combine kernel is deliberately reused. Only the partial KV
    loads differ from the current implementation.
    """
    import torch
    import triton
    import triton.language as tl
    from vllm.v1.attention.ops.spec_decode_attn import _spec_attn_combine

    @triton.jit
    def packed_partial(
        q_ptr,
        k32_ptr,
        v32_ptr,
        bt_ptr,
        seqused_ptr,
        cu_q_ptr,
        part_o_ptr,
        part_m_ptr,
        part_l_ptr,
        ks_ptr,
        vs_ptr,
        scale,
        stride_qt,
        stride_qh,
        stride_kb32,
        stride_ks32,
        stride_kh32,
        stride_vb32,
        stride_vs32,
        stride_vh32,
        stride_bt,
        stride_ksb,
        stride_kss,
        stride_ksh,
        stride_vsb,
        stride_vss,
        stride_vsh,
        G: tl.constexpr,
        Hq: tl.constexpr,
        QMAX: tl.constexpr,
        D: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        TILE: tl.constexpr,
        NSEG: tl.constexpr,
        QT: tl.constexpr,
        NTILE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        req = pid // NTILE
        qtile = pid % NTILE
        kvh = tl.program_id(1)
        seg = tl.program_id(2)

        q_start = tl.load(cu_q_ptr + req)
        q_len = tl.load(cu_q_ptr + req + 1) - q_start
        kv_len = tl.load(seqused_ptr + req)
        r = tl.arange(0, BLOCK_M)
        ri = qtile * QT + r // G
        rg = r % G
        row_ok = (r < QT * G) & (ri < q_len)
        q_pos = kv_len - q_len + ri
        d = tl.arange(0, D)
        q_ptrs = (
            q_ptr
            + (q_start + ri)[:, None] * stride_qt
            + (kvh * G + rg)[:, None] * stride_qh
            + d[None, :]
        )
        q = tl.load(q_ptrs, mask=row_ok[:, None], other=0.0)

        tiles_total = (kv_len + TILE - 1) // TILE
        tiles_per_seg = (tiles_total + NSEG - 1) // NSEG
        t0 = seg * tiles_per_seg
        t1 = tl.minimum(t0 + tiles_per_seg, tiles_total)
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D], tl.float32)
        qs = (q * scale).to(tl.bfloat16)

        # Each cache head contains D data bytes followed by four scale bytes.
        # Its 260-byte stride is exactly 65 int32 elements. Loading D/4 words
        # therefore never touches the inline scale and every word is aligned.
        d4 = tl.arange(0, D // 4)
        lane = tl.arange(0, 4)
        for t in range(t0, t1):
            pos = t * TILE + tl.arange(0, TILE)
            k_ok = pos < kv_len
            blk = tl.load(
                bt_ptr + req * stride_bt + pos // BLOCK_SIZE,
                mask=k_ok,
                other=0,
            )
            slot = pos % BLOCK_SIZE
            k_words = tl.load(
                k32_ptr
                + blk[:, None] * stride_kb32
                + slot[:, None] * stride_ks32
                + kvh * stride_kh32
                + d4[None, :],
                mask=k_ok[:, None],
                other=0,
            ).to(tl.uint32)
            v_words = tl.load(
                v32_ptr
                + blk[:, None] * stride_vb32
                + slot[:, None] * stride_vs32
                + kvh * stride_vh32
                + d4[None, :],
                mask=k_ok[:, None],
                other=0,
            ).to(tl.uint32)
            shifts = lane[None, None, :] * 8
            k_u8 = (k_words[:, :, None] >> shifts) & 0xFF
            v_u8 = (v_words[:, :, None] >> shifts) & 0xFF
            # Cast before subtracting: subtraction in uint32 would wrap the
            # negative half of int8 into large positive integers.
            k_i32 = k_u8.to(tl.int32)
            v_i32 = v_u8.to(tl.int32)
            k = tl.where(k_i32 < 128, k_i32, k_i32 - 256).reshape(TILE, D)
            v = tl.where(v_i32 < 128, v_i32, v_i32 - 256).reshape(TILE, D)
            k = k.to(tl.bfloat16)
            v = v.to(tl.bfloat16)
            k_sc = tl.load(
                ks_ptr
                + blk * stride_ksb
                + slot * stride_kss
                + kvh * stride_ksh,
                mask=k_ok,
                other=0.0,
            )
            v_sc = tl.load(
                vs_ptr
                + blk * stride_vsb
                + slot * stride_vss
                + kvh * stride_vsh,
                mask=k_ok,
                other=0.0,
            )
            s = tl.dot(qs, tl.trans(k)).to(tl.float32) * k_sc[None, :]
            allowed = (
                k_ok[None, :]
                & (pos[None, :] <= q_pos[:, None])
                & row_ok[:, None]
            )
            s = tl.where(allowed, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp(s - m_safe[:, None])
            alpha = tl.exp(
                tl.where(m_i == float("-inf"), float("-inf"), m_i - m_safe)
            )
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(
                (p * v_sc[None, :]).to(tl.bfloat16), v
            ).to(tl.float32)
            m_i = m_new

        hrow = kvh * G + rg
        pidx = ((req * Hq + hrow) * QMAX + ri) * NSEG + seg
        tl.store(
            part_o_ptr + pidx[:, None] * D + d[None, :],
            acc,
            mask=row_ok[:, None],
        )
        tl.store(part_m_ptr + pidx, m_i, mask=row_ok)
        tl.store(part_l_ptr + pidx, l_i, mask=row_ok)

    class PackedAttention:
        def __init__(self, *, num_segments: int, device: str):
            self.nseg = num_segments
            self.qmax = QUERY_LEN
            n = H_Q * self.qmax * self.nseg
            self.part_o = torch.empty(
                n, HEAD_DIM, dtype=torch.float32, device=device
            )
            self.part_m = torch.empty(n, dtype=torch.float32, device=device)
            self.part_l = torch.empty(n, dtype=torch.float32, device=device)

        def run(self, q, kc, vc, out, cu, seqused, bt, ks, vs):
            assert kc.dtype == torch.int8 and vc.dtype == torch.int8
            assert kc.shape[-1] == PADDED_HEAD_DIM
            k32 = kc.view(torch.int32)
            v32 = vc.view(torch.int32)
            group = H_Q // H_KV
            rows = QUERY_LEN * group
            block_m = 32 if rows <= 32 else 64
            qt = block_m // group
            ntile = triton.cdiv(QUERY_LEN, qt)
            tile = 64 if block_m <= 32 else 32
            packed_partial[(ntile, H_KV, self.nseg)](
                q,
                k32,
                v32,
                bt,
                seqused,
                cu,
                self.part_o,
                self.part_m,
                self.part_l,
                ks,
                vs,
                HEAD_DIM**-0.5,
                q.stride(0),
                q.stride(1),
                k32.stride(0),
                k32.stride(1),
                k32.stride(2),
                v32.stride(0),
                v32.stride(1),
                v32.stride(2),
                bt.stride(0),
                *ks.stride(),
                *vs.stride(),
                G=group,
                Hq=H_Q,
                QMAX=self.qmax,
                D=HEAD_DIM,
                BLOCK_SIZE=BLOCK_SIZE,
                BLOCK_M=block_m,
                TILE=tile,
                NSEG=self.nseg,
                QT=qt,
                NTILE=ntile,
                num_warps=4,
                num_stages=1,
            )
            _spec_attn_combine[(1, H_Q, QUERY_LEN)](
                self.part_o,
                self.part_m,
                self.part_l,
                out,
                cu,
                out.stride(0),
                out.stride(1),
                Hq=H_Q,
                QMAX=self.qmax,
                D=HEAD_DIM,
                NSEG=self.nseg,
                num_warps=4,
            )
            return out

    return PackedAttention


def _cuda_time_us(torch, fn, warmups: int, iterations: int) -> float:
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(iterations):
        fn()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) * 1_000 / iterations


def run_gpu(matrix: Sequence[Case], warmups: int, iterations: int) -> dict[str, object]:
    import torch
    from vllm.v1.attention.ops.spec_decode_attn import SpecDecodeAttention

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for --run; use --plan for offline validation")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    PackedAttention = _install_gpu_kernel()
    payload = plan_payload(matrix)
    payload["kind"] = "int8-spec-attn-load-ab-result"
    payload["runtime"] = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "warmups": warmups,
        "iterations": iterations,
    }
    results = []
    byte_outputs: dict[tuple[int, int], object] = {}

    for case in matrix:
        # Segment-count arms must see bit-identical inputs. Resetting per
        # context also makes an interrupted/resumed matrix reproducible.
        torch.manual_seed(SEED + case.context)
        torch.cuda.manual_seed_all(SEED + case.context)
        blocks = math.ceil(case.context / BLOCK_SIZE)
        # Extra blocks make an accidental out-of-range table access observable.
        kc = torch.randint(
            -127,
            128,
            (blocks + 2, BLOCK_SIZE, H_KV, PADDED_HEAD_DIM),
            device="cuda",
            dtype=torch.int8,
        )
        vc = torch.randint_like(kc, low=-127, high=128)
        # Match TRITON_ATTN exactly: scale tensors are float32 aliases carved
        # from the final four inline bytes of every padded head. The candidate
        # reads only words 0..63; word 64 is the scale and must remain untouched.
        ks = kc[..., HEAD_DIM:].view(torch.float32).squeeze(-1)
        vs = vc[..., HEAD_DIM:].view(torch.float32).squeeze(-1)
        ks.uniform_(0.001, 0.031)
        vs.uniform_(0.001, 0.031)
        bt = torch.arange(blocks, device="cuda", dtype=torch.int32).view(1, blocks)
        q = torch.randn(
            case.query_len, H_Q, HEAD_DIM, device="cuda", dtype=torch.bfloat16
        )
        cu = torch.tensor([0, case.query_len], device="cuda", dtype=torch.int32)
        seqused = torch.tensor([case.context], device="cuda", dtype=torch.int32)
        out_byte = torch.empty_like(q)
        out_packed = torch.empty_like(q)
        byte = SpecDecodeAttention(
            max_num_reqs=1,
            num_heads=H_Q,
            head_dim=HEAD_DIM,
            device="cuda",
            qmax=case.query_len,
            num_segments=case.segments,
        )
        packed = PackedAttention(num_segments=case.segments, device="cuda")

        def byte_call():
            return byte.run(
                q,
                kc,
                vc,
                out_byte,
                cu,
                seqused,
                bt,
                HEAD_DIM**-0.5,
                1,
                case.query_len,
                k_scale_cache=ks,
                v_scale_cache=vs,
            )

        def packed_call():
            return packed.run(q, kc, vc, out_packed, cu, seqused, bt, ks, vs)

        byte_call()
        packed_call()
        torch.cuda.synchronize()
        exact = torch.equal(out_byte, out_packed)
        delta = (out_byte.float() - out_packed.float()).abs()
        max_abs = delta.max().item()
        mean_abs = delta.mean().item()
        # ABBA reduces a stable ordering/thermal bias without mixing kernels
        # inside a timed interval. Report the median and retain raw samples.
        byte_samples = [
            _cuda_time_us(torch, byte_call, warmups, iterations),
        ]
        packed_samples = [
            _cuda_time_us(torch, packed_call, warmups, iterations),
            _cuda_time_us(torch, packed_call, warmups, iterations),
        ]
        byte_samples.append(_cuda_time_us(torch, byte_call, warmups, iterations))
        byte_us = statistics.median(byte_samples)
        packed_us = statistics.median(packed_samples)
        if not exact:
            raise AssertionError(
                f"byte/packed parity failed at context={case.context} "
                f"segments={case.segments}: max_abs={max_abs} mean_abs={mean_abs}"
            )
        byte_outputs[(case.context, case.segments)] = out_byte.clone()
        results.append(
            {
                **asdict(case),
                "byte_us": round(byte_us, 3),
                "packed_int32_us": round(packed_us, 3),
                "byte_samples_us": [round(value, 3) for value in byte_samples],
                "packed_int32_samples_us": [
                    round(value, 3) for value in packed_samples
                ],
                "speedup": round(byte_us / packed_us, 6),
                "byte_vs_packed_exact": exact,
                "byte_vs_packed_max_abs": max_abs,
                "byte_vs_packed_mean_abs": mean_abs,
            }
        )
        del kc, vc, ks, vs, bt, q, cu, seqused, out_byte, out_packed, byte, packed
        torch.cuda.empty_cache()

    # Changing segment count changes the FP32 reduction partition, so this is a
    # tolerance check rather than a bitwise promise.
    by_case = {(row["context"], row["segments"]): row for row in results}
    for context in sorted({case.context for case in matrix}):
        key16, key32 = (context, 16), (context, 32)
        if key16 not in byte_outputs or key32 not in byte_outputs:
            continue
        delta = (byte_outputs[key16].float() - byte_outputs[key32].float()).abs()
        max_abs = delta.max().item()
        mean_abs = delta.mean().item()
        ok = max_abs <= 0.002 and mean_abs <= 0.0002
        by_case[key32]["segments_16_vs_32_max_abs"] = max_abs
        by_case[key32]["segments_16_vs_32_mean_abs"] = mean_abs
        by_case[key32]["segments_16_vs_32_tolerance_pass"] = ok
        if not ok:
            raise AssertionError(
                f"segment parity failed at context={context}: "
                f"max_abs={max_abs} mean_abs={mean_abs}"
            )

    payload["results"] = results
    payload["passed"] = True
    payload["created_unix"] = time.time()
    return payload


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _csv_ints(value: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item.replace("_", "")) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("all values must be positive")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print offline JSON plan")
    mode.add_argument("--run", action="store_true", help="execute the CUDA A/B")
    parser.add_argument(
        "--contexts", type=_csv_ints, default=DEFAULT_CONTEXTS, help="CSV context lengths"
    )
    parser.add_argument(
        "--segments", type=_csv_ints, default=DEFAULT_SEGMENTS, help="CSV segment counts"
    )
    parser.add_argument("--query-len", type=_positive_int, default=QUERY_LEN)
    parser.add_argument("--warmups", type=_positive_int, default=5)
    parser.add_argument("--iterations", type=_positive_int, default=30)
    parser.add_argument("--output", type=pathlib.Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    matrix = cases(args.contexts, args.segments, args.query_len)
    if args.run and args.query_len != QUERY_LEN:
        raise SystemExit(
            f"candidate kernel currently attests the production d3 verify shape q={QUERY_LEN}"
        )
    payload = (
        plan_payload(matrix)
        if args.plan
        else run_gpu(matrix, args.warmups, args.iterations)
    )
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    sys.stdout.write(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
