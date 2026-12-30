"""CPU compile-key dedup and CUDA single-cubin parity tests for PLE hash and embedding."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.program_cache import PreparationProgramCache
from b12x.preparation import FrozenMapping, detect_device
from b12x.sequence import ple_embedding, ple_hash
from b12x.sequence.ple_embedding import _preparation as emb_prep, reference as emb_ref
from b12x.sequence.ple_hash import _preparation as hash_prep
from b12x.sequence.ple_hash.reference import ple_hash_packed_reference

from ..conftest import require_b12x


def _hash_caps(
    *,
    device: str | torch.device = "cuda:0",
    max_tokens: int = 16,
    max_seqs: int = 4,
    max_order: int = 3,
    heads_per_order: int = 2,
    dense_layer_ordinal: int = 0,
    eos_token_id: int = 99,
    base_table_size: int = 17,
    table_alignment: int = 16,
) -> ple_hash.Caps:
    return ple_hash.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        vocab_size=256,
        eos_token_id=eos_token_id,
        max_order=max_order,
        heads_per_order=heads_per_order,
        base_table_size=base_table_size,
        dense_layer_ordinal=dense_layer_ordinal,
        table_alignment=table_alignment,
    )


def _emb_caps(
    *,
    device: str | torch.device = "cuda:0",
    max_tokens: int = 16,
    max_seqs: int = 4,
    max_order: int = 3,
    heads_per_order: int = 2,
    dense_layer_ordinal: int = 0,
    eos_token_id: int = 99,
    embedding_dim: int = 64,
    tp_size: int = 2,
    tp_rank: int = 0,
    quant_mode: str = "nvfp4_group16",
    table_memory: str = "device",
) -> ple_embedding.Caps:
    return ple_embedding.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        vocab_size=256,
        eos_token_id=eos_token_id,
        max_order=max_order,
        heads_per_order=heads_per_order,
        base_table_size=17,
        dense_layer_ordinal=dense_layer_ordinal,
        table_alignment=16,
        embedding_dim=embedding_dim,
        tp_size=tp_size,
        tp_rank=tp_rank,
        quant_mode=quant_mode,
        table_memory=table_memory,
    )


def test_ple_hash_compile_jobs_deduplicate_across_buckets_layers_and_eos() -> None:
    detected = SimpleNamespace(ordinal=0)
    cfg = hash_prep.TUNING.default_config(None, None)

    jobs = {
        ple_hash.plan(
            _hash_caps(
                max_tokens=mt,
                max_seqs=ms,
                dense_layer_ordinal=layer,
                eos_token_id=eos,
                base_table_size=base,
            )
        )._compile_jobs(cfg, detected)
        for mt, ms, layer, eos, base in (
            (1, 1, 0, 0, 17),
            (5, 2, 1, 1, 23),
            (16, 4, 3, 16, 31),
            (64, 8, 7, 99, 53),
            (512, 32, 19, 255, 101),
        )
    }
    assert len(jobs) == 1

    # Distinct static specialization parameters still yield distinct compile jobs.
    base_job = next(iter(jobs))
    assert (
        ple_hash.plan(_hash_caps(max_order=4))._compile_jobs(cfg, detected) != base_job
    )
    assert (
        ple_hash.plan(_hash_caps(heads_per_order=3))._compile_jobs(cfg, detected)
        != base_job
    )
    unaligned_job = ple_hash.plan(
        _hash_caps(),
        invocation=FrozenMapping(
            {"input_alignments": (8, 16, 16, 4, 4, 16, 16, 16, 16, 16)}
        ),
    )._compile_jobs(cfg, detected)
    assert unaligned_job != base_job


def test_ple_embedding_compile_jobs_deduplicate_across_buckets_layers_and_shards() -> (
    None
):
    detected = SimpleNamespace(ordinal=0)
    cfg = emb_prep.TUNING.default_config(None, None)

    jobs = {
        ple_embedding.plan(
            _emb_caps(
                max_tokens=mt,
                max_seqs=ms,
                dense_layer_ordinal=layer,
                eos_token_id=eos,
                tp_rank=rank,
                table_memory=mem,
            )
        )._compile_jobs(cfg, detected)
        for mt, ms, layer, eos, rank, mem in (
            (1, 1, 0, 0, 0, "device"),
            (5, 2, 1, 1, 1, "device"),
            (16, 4, 4, 16, 0, "mapped_host"),
            (64, 8, 9, 99, 1, "mapped_host"),
            (1024, 32, 23, 255, 0, "device"),
        )
    }
    assert len(jobs) == 1

    base_job = next(iter(jobs))
    for distinct_caps in (
        _emb_caps(quant_mode="bf16"),
        _emb_caps(quant_mode="fp8_e4m3_per_tensor"),
        _emb_caps(table_memory="io_uring"),
        _emb_caps(embedding_dim=128),
        _emb_caps(max_order=4, embedding_dim=96),
        _emb_caps(heads_per_order=3, embedding_dim=96),
    ):
        assert (
            ple_embedding.plan(distinct_caps)._compile_jobs(cfg, detected) != base_job
        )

    unaligned_job = ple_embedding.plan(
        _emb_caps(),
        invocation=FrozenMapping({"lookup_alignments": (8, 16, 16, 16)}),
    )._compile_jobs(cfg, detected)
    assert unaligned_job != base_job


_DESCRIBE_CHILD = """
import json, multiprocessing, sys
from types import SimpleNamespace
from b12x._lib import compile_pool
compile_pool._initialize_worker(
    0, (12, 1), "48d28d14-08f3-f3d1-cb99-20c3fa5eca41", "NVIDIA GB10",
    48, 232448, 232448, multiprocessing.get_context("spawn").Array("q", (0, 0)),
)
import torch
from b12x._lib.compile_pool import describe_compilation
from b12x.sequence import ple_embedding, ple_hash

device = torch.device("cuda", 0)
detected = SimpleNamespace(ordinal=0)

def describe(plan):
    cfg = plan.contract.default_config(plan.query, None)
    progs = set()
    for job in plan._compile_jobs(cfg, detected):
        for p in describe_compilation(job).programs:
            progs.add((p.dialect, p.key, p.name))
    return sorted(progs)

hash_a = describe(ple_hash.plan(ple_hash.Caps(
    device=device, max_tokens=1, max_seqs=1, vocab_size=256, eos_token_id=0,
    max_order=3, heads_per_order=2, base_table_size=17, dense_layer_ordinal=0,
    table_alignment=16,
)))
hash_b = describe(ple_hash.plan(ple_hash.Caps(
    device=device, max_tokens=512, max_seqs=16, vocab_size=256, eos_token_id=99,
    max_order=3, heads_per_order=2, base_table_size=101, dense_layer_ordinal=11,
    table_alignment=16,
)))
emb_a = describe(ple_embedding.plan(ple_embedding.Caps(
    device=device, max_tokens=1, max_seqs=1, vocab_size=256, eos_token_id=0,
    max_order=3, heads_per_order=2, base_table_size=17, dense_layer_ordinal=0,
    table_alignment=16, embedding_dim=64, tp_size=2, tp_rank=0,
    quant_mode="nvfp4_group16", table_memory="device",
)))
emb_b = describe(ple_embedding.plan(ple_embedding.Caps(
    device=device, max_tokens=512, max_seqs=16, vocab_size=256, eos_token_id=99,
    max_order=3, heads_per_order=2, base_table_size=101, dense_layer_ordinal=11,
    table_alignment=16, embedding_dim=64, tp_size=2, tp_rank=1,
    quant_mode="nvfp4_group16", table_memory="mapped_host",
)))
json.dump({"hash_a": hash_a, "hash_b": hash_b, "emb_a": emb_a, "emb_b": emb_b}, sys.stdout)
"""


def test_ple_triton_program_keys_are_identical_across_buckets_and_layers() -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    completed = subprocess.run(
        [sys.executable, "-c", _DESCRIBE_CHILD],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    data = json.loads(completed.stdout)
    hash_a = {tuple(item) for item in data["hash_a"]}
    hash_b = {tuple(item) for item in data["hash_b"]}
    emb_a = {tuple(item) for item in data["emb_a"]}
    emb_b = {tuple(item) for item in data["emb_b"]}

    assert len(hash_a) == 2
    assert hash_a == hash_b
    assert len(emb_a) == 3
    assert emb_a == emb_b
    assert hash_a.issubset(emb_a)


def test_compile_factories_validate_payloads() -> None:
    valid_hash = {
        "max_order": 3,
        "heads_per_order": 2,
        "input_alignments": (16, 16, 16, 4, 4, 16, 16, 16, 16, 16),
    }
    with pytest.raises(ValueError, match="compile dimensions"):
        hash_prep.compile_hash._function(
            {**valid_hash, "max_order": 1}, {"backend": "triton"}, 0
        )
    with pytest.raises(ValueError, match="alignment coordinates"):
        hash_prep.compile_hash._function(
            {**valid_hash, "input_alignments": (3, 16, 16, 4, 4, 16, 16, 16, 16, 16)},
            {"backend": "triton"},
            0,
        )
    valid_emb = {
        **valid_hash,
        "quant_mode": "nvfp4_group16",
        "compact_rows": False,
        "output_dtype": "bfloat16",
        "embedding_dim": 64,
        "lookup_alignments": (16, 16, 16, 16),
    }
    with pytest.raises(ValueError, match="quantization"):
        emb_prep.compile_embedding._function(
            {**valid_emb, "quant_mode": "int8"}, {"backend": "triton"}, 0
        )
    with pytest.raises(ValueError, match="compact_rows"):
        emb_prep.compile_embedding._function(
            {**valid_emb, "compact_rows": 1}, {"backend": "triton"}, 0
        )
    with pytest.raises(ValueError, match="alignment"):
        emb_prep.compile_embedding._function(
            {**valid_emb, "lookup_alignments": (16, 16, 3, 16)},
            {"backend": "triton"},
            0,
        )


def _make_storage(layout):
    device = layout.caps.device
    if layout.caps.quant_mode == "bf16":
        weight = (
            torch.arange(
                layout.weight_shape[0] * layout.weight_shape[1],
                dtype=torch.float32,
                device=device,
            )
            .remainder(17)
            .sub(8)
            .view(layout.weight_shape)
            .to(torch.bfloat16)
            .contiguous()
        )
        return weight, None, None
    if layout.caps.quant_mode == "fp8_e4m3_per_tensor":
        weight = (
            torch.arange(
                layout.weight_shape[0] * layout.weight_shape[1],
                dtype=torch.float32,
                device=device,
            )
            .remainder(15)
            .sub(7)
            .view(layout.weight_shape)
            .to(torch.float8_e4m3fn)
            .contiguous()
        )
        return weight, torch.tensor([0.25], dtype=torch.bfloat16, device=device), None
    codes = (
        torch.arange(
            layout.weight_shape[0] * layout.weight_shape[1] * 2,
            dtype=torch.uint8,
            device=device,
        )
        .remainder_(16)
        .view(layout.weight_shape[0], layout.weight_shape[1], 2)
    )
    weight = (codes[..., 0] | (codes[..., 1] << 4)).contiguous()
    scales = (
        torch.arange(
            layout.weight_scale_shape[0] * layout.weight_scale_shape[1],
            dtype=torch.float32,
            device=device,
        )
        .remainder(4)
        .add(1)
        .mul(0.5)
        .view(layout.weight_scale_shape)
        .to(torch.float8_e4m3fn)
        .contiguous()
    )
    return weight, scales, torch.tensor([0.25], dtype=torch.float32, device=device)


@torch.inference_mode()
@pytest.mark.parametrize("quant_mode", ["bf16", "fp8_e4m3_per_tensor", "nvfp4_group16"])
def test_ple_embedding_single_cubin_parity_across_buckets_layers_shards_and_graph_cuda(
    quant_mode: str,
) -> None:
    """Buckets (M=1, 5, 16, 64), layers, EOS IDs, and TP ranks share ONE compiled
    hash+lookup program triple with exact reference parity, padded tails, and CUDAGraph.
    """
    device = require_b12x()
    detected = detect_device(device)
    cfg = emb_prep.TUNING.default_config(None, None)

    # (max_tokens, max_seqs, live_tokens, live_seqs, layer_ord, eos, tp_rank)
    cases = [
        (1, 1, 1, 1, 0, 0, 0),
        (5, 2, 4, 2, 1, 1, 1),
        (16, 4, 11, 3, 2, 16, 0),
        (64, 8, 45, 5, 5, 99, 1),
    ]

    req_progs: list[int] = []
    hash_progs: list[int] = []
    lookup_progs: list[int] = []

    with PreparationProgramCache().activate():
        for idx, (mt, ms, live_t, live_s, layer, eos, tp_rank) in enumerate(cases):
            caps = _emb_caps(
                device=device,
                max_tokens=mt,
                max_seqs=ms,
                dense_layer_ordinal=layer,
                eos_token_id=eos,
                tp_rank=tp_rank,
                quant_mode=quant_mode,
            )
            geometry = ple_embedding.compute_geometry(caps)
            layout = ple_embedding.storage_layout(caps, geometry=geometry)
            geom_tensors = ple_hash.allocate_geometry(geometry, device=device)
            weight, weight_scale, weight_scale_2 = _make_storage(layout)

            # Partition live_t across live_s sequences.
            lengths = [live_t // live_s] * live_s
            for r in range(live_t % live_s):
                lengths[r] += 1
            qsl = [0]
            for length in lengths:
                qsl.append(qsl[-1] + length)
            while len(qsl) < ms + 1:
                qsl.append(qsl[-1])

            token_ids = (
                torch.arange(mt, dtype=torch.int64, device=device) * 7 + idx + 3
            ).remainder_(caps.vocab_size)
            if mt >= 3:
                token_ids[1] = eos
            history = torch.full(
                (ms, caps.max_order - 1), eos, dtype=torch.int64, device=device
            )
            if ms >= 2:
                history[1, 0] = (eos + 5) % caps.vocab_size
                history[1, 1] = (eos + 11) % caps.vocab_size

            tensors = dict(
                weight=weight,
                weight_scale=weight_scale,
                weight_scale_2=weight_scale_2,
                token_ids=token_ids,
                query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
                committed_history=history,
                num_seqs=torch.tensor([live_s], dtype=torch.int32, device=device),
                num_tokens=torch.tensor([live_t], dtype=torch.int32, device=device),
                out=torch.full(
                    layout.output_shape, 37, dtype=layout.output_dtype, device=device
                ),
            )
            plan = ple_embedding.plan(
                caps,
                geometry=geometry,
                prime_sizes=geom_tensors.prime_sizes,
                table_offsets=geom_tensors.table_offsets,
                multipliers=geom_tensors.multipliers,
                invocation=ple_embedding.invocation_from_tensors(**tensors),
            )
            state = plan._materialize(SimpleNamespace(config=cfg), detected)
            req_progs.append(id(state.hash_state.programs[0]))
            hash_progs.append(id(state.hash_state.programs[1]))
            lookup_progs.append(id(state.lookup))

            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            binding = state.bind(scratch=scratch, **tensors)

            expected = emb_ref.fused(
                weight,
                weight_scale,
                tensors["token_ids"],
                tensors["query_start_loc"],
                tensors["committed_history"],
                quant_mode=quant_mode,
                weight_scale_2=weight_scale_2,
                num_seqs=live_s,
                num_tokens=live_t,
                eos_token_id=eos,
                multipliers=geom_tensors.multipliers,
                prime_sizes=geom_tensors.prime_sizes,
                table_offsets=geom_tensors.table_offsets,
                heads_per_order=caps.heads_per_order,
                shard_start=layout.shard_start,
                embedding_dim=caps.embedding_dim,
                output_dtype=layout.output_dtype,
            )

            actual = state.run(binding)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if live_t < mt:
                assert bool((actual[live_t:] == 0).all().item())

            # Runtime max_tokens guard: device num_tokens > max_tokens must zero output.
            tensors["num_tokens"].fill_(mt + 1)
            tensors["out"].fill_(37)
            guarded = state.run(binding)
            torch.cuda.synchronize(device)
            assert bool((guarded == 0).all().item())
            tensors["num_tokens"].fill_(live_t)

            # CUDAGraph capture & replay on the largest bucket.
            if idx == len(cases) - 1:
                graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(graph):
                        state.run(binding)
                    tensors["out"].fill_(37)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    torch.testing.assert_close(tensors["out"], expected, rtol=0, atol=0)
                finally:
                    graph.reset()

    assert len(set(req_progs)) == 1
    assert len(set(hash_progs)) == 1
    assert len(set(lookup_progs)) == 1


@torch.inference_mode()
def test_ple_hash_single_cubin_parity_across_buckets_layers_and_eos_cuda() -> None:
    """Standalone ple_hash reuses one compiled program pair across buckets/layers/EOS."""
    device = require_b12x()
    detected = detect_device(device)
    cfg = hash_prep.TUNING.default_config(None, None)

    req_progs: list[int] = []
    hash_progs: list[int] = []

    with PreparationProgramCache().activate():
        for mt, ms, layer, eos in (
            (1, 1, 0, 0),
            (5, 2, 1, 1),
            (16, 4, 3, 16),
            (32, 4, 6, 99),
        ):
            caps = _hash_caps(
                device=device,
                max_tokens=mt,
                max_seqs=ms,
                dense_layer_ordinal=layer,
                eos_token_id=eos,
            )
            geometry = ple_hash.compute_geometry(caps)
            geom_tensors = ple_hash.allocate_geometry(geometry, device=device)
            token_ids = (
                torch.arange(mt, dtype=torch.int64, device=device) * 5 + layer + 1
            ).remainder_(caps.vocab_size)
            if mt >= 2:
                token_ids[0] = eos
            qsl = [0, mt] + [mt] * (ms - 1)
            history = torch.full(
                (ms, caps.max_order - 1), eos, dtype=torch.int64, device=device
            )
            tensors = dict(
                token_ids=token_ids,
                query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=device),
                committed_history=history,
                num_seqs=torch.tensor([1], dtype=torch.int32, device=device),
                num_tokens=torch.tensor([mt], dtype=torch.int32, device=device),
                out=torch.full(
                    (mt, caps.head_count), -777, dtype=torch.int64, device=device
                ),
            )
            plan = ple_hash.plan(
                caps,
                geometry=geometry,
                prime_sizes=geom_tensors.prime_sizes,
                table_offsets=geom_tensors.table_offsets,
                multipliers=geom_tensors.multipliers,
                invocation=ple_hash.invocation_from_tensors(**tensors),
            )
            state = plan._materialize(SimpleNamespace(config=cfg), detected)
            req_progs.append(id(state.programs[0]))
            hash_progs.append(id(state.programs[1]))
            (spec,) = state.layout.scratch_specs()
            binding = state.bind(
                scratch=torch.empty(spec.shape, dtype=spec.dtype, device=spec.device),
                **tensors,
            )
            actual = state.run(binding)
            torch.cuda.synchronize(device)
            expected = ple_hash_packed_reference(
                token_ids,
                tensors["query_start_loc"],
                history,
                eos_token_id=eos,
                multipliers=geom_tensors.multipliers,
                prime_sizes=geom_tensors.prime_sizes,
                table_offsets=geom_tensors.table_offsets,
                heads_per_order=caps.heads_per_order,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert len(set(req_progs)) == 1
    assert len(set(hash_progs)) == 1
