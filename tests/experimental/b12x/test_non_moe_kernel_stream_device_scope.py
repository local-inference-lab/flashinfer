"""Multi-ordinal CUDA device and stream scoping tests for non-MoE b12x kernel wrappers."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch


class _FakeCudaTensor:
    """CPU-backed tensor proxy reporting an arbitrary CUDA device ordinal."""

    def __init__(self, tensor: torch.Tensor, device: torch.device):
        self._t = tensor
        self.device = device

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def is_meta(self) -> bool:
        return False

    @property
    def dtype(self) -> torch.dtype:
        return self._t.dtype

    @property
    def shape(self):
        return self._t.shape

    @property
    def ndim(self) -> int:
        return self._t.ndim

    def numel(self) -> int:
        return self._t.numel()

    def element_size(self) -> int:
        return self._t.element_size()

    def is_contiguous(self) -> bool:
        return self._t.is_contiguous()

    def contiguous(self):
        return _FakeCudaTensor(self._t.contiguous(), self.device)

    def stride(self, dim: int | None = None):
        return self._t.stride() if dim is None else self._t.stride(dim)

    def data_ptr(self) -> int:
        return self._t.data_ptr()

    def untyped_storage(self):
        return self._t.untyped_storage()

    def storage_offset(self) -> int:
        return self._t.storage_offset()

    def __getitem__(self, item):
        return _FakeCudaTensor(self._t[item], self.device)

    def view(self, *args):
        return _FakeCudaTensor(self._t.view(*args), self.device)

    def reshape(self, *args):
        return _FakeCudaTensor(self._t.reshape(*args), self.device)

    def as_strided(self, size, stride, storage_offset=None):
        if storage_offset is None:
            return _FakeCudaTensor(self._t.as_strided(size, stride), self.device)
        return _FakeCudaTensor(
            self._t.as_strided(size, stride, storage_offset), self.device
        )


def _install_two_ordinal_env(monkeypatch: pytest.MonkeyPatch, *modules):
    """Simulate two CUDA ordinals (0 current with stream 0xAAA0, 1 with stream 0xBBB1)."""
    active = [0]
    streams = {0: 0xAAA0, 1: 0xBBB1}

    @contextmanager
    def fake_device(dev):
        prev = active[0]
        if isinstance(dev, int):
            active[0] = dev
        else:
            d = torch.device(dev)
            active[0] = 0 if d.index is None else int(d.index)
        try:
            yield
        finally:
            active[0] = prev

    def fake_current_stream():
        return streams[active[0]]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: active[0])
    monkeypatch.setattr(torch.cuda, "device", fake_device)
    for mod in modules:
        if hasattr(mod, "current_cuda_stream"):
            monkeypatch.setattr(mod, "current_cuda_stream", fake_current_stream)
    return active, streams


def test_bf16_to_fp6_small_m_ordinal_cache_and_device_stream_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.quantization.mxfp6.bf16_to_fp6_small_m as mod

    saved_cache = dict(mod._KERNEL_CACHE)
    mod._KERNEL_CACHE.clear()
    try:
        active, streams = _install_two_ordinal_env(monkeypatch, mod)
        compile_events: list[tuple[int, int, object]] = []
        launch_events: list[tuple[int, int]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            compile_events.append((active[0], args[-1], compile_spec.hash_key))

            def raw(*call_args):
                launch_events.append((active[0], call_args[-1]))

            return raw

        monkeypatch.setattr(mod, "b12x_compile", fake_compile)

        # Reject explicit non-CUDA devices before cache lookup.
        with pytest.raises(ValueError, match="CUDA device required"):
            mod.compile_bf16_to_fp6_small_m(1, 128, device="cpu")
        with pytest.raises(ValueError, match="CUDA device required"):
            mod.compile_bf16_to_fp6_small_m(1, 128, device=-1)
        assert compile_events == []

        # Distinct cached launchers per ordinal, ordinal-agnostic compile_spec key.
        l0 = mod.compile_bf16_to_fp6_small_m(2, 128, device=torch.device("cuda", 0))
        l1 = mod.compile_bf16_to_fp6_small_m(2, 128, device=torch.device("cuda", 1))
        assert l0 is not l1
        assert active[0] == 0
        assert len(compile_events) == 2
        assert compile_events[0][:2] == (0, streams[0])
        assert compile_events[1][:2] == (1, streams[1])
        assert compile_events[0][2] == compile_events[1][2]

        dev0 = torch.device("cuda", 0)
        dev1 = torch.device("cuda", 1)

        def mk_args(dev):
            return (
                _FakeCudaTensor(torch.zeros((2, 128), dtype=torch.bfloat16), dev),
                _FakeCudaTensor(torch.ones((1,), dtype=torch.float32), dev),
                _FakeCudaTensor(torch.zeros((256,), dtype=torch.uint8), dev),
                _FakeCudaTensor(torch.zeros((64,), dtype=torch.uint8), dev),
                _FakeCudaTensor(torch.zeros((1,), dtype=torch.float32), dev),
                _FakeCudaTensor(torch.zeros((2,), dtype=torch.bfloat16), dev),
            )

        # GPU 0 is current; invoking GPU 1 launcher scopes raw dispatch to GPU 1 & stream 1.
        l1(*mk_args(dev1))
        assert launch_events == [(1, streams[1])]
        assert active[0] == 0

        # Mismatched device ordinal rejected.
        with pytest.raises(ValueError, match="must be on cuda:1"):
            l1(*mk_args(dev0))

        # Mixed-device operands rejected.
        bad = list(mk_args(dev1))
        bad[1] = _FakeCudaTensor(torch.ones((1,), dtype=torch.float32), dev0)
        with pytest.raises(ValueError, match="must be on one device"):
            l1(*bad)
    finally:
        mod._KERNEL_CACHE.clear()
        mod._KERNEL_CACHE.update(saved_cache)


def test_mxfp6_preparation_passes_ordinal_device_to_small_m(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.quantization.mxfp6._preparation as prep
    import b12x.quantization.mxfp6.bf16_to_fp6_small_m as small_m

    seen_devices: list[object] = []
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: _noop_ctx())
    monkeypatch.setattr(
        prep._module__lib_dense_gemm_preparation,
        "_compile_dense_lowering",
        lambda _lowering, _ordinal: SimpleNamespace(__b12x_programs__=()),
    )

    def fake_small_m(m, k, fmt, per_row, *, device=None):
        seen_devices.append((m, k, fmt, per_row, device))
        return SimpleNamespace(__b12x_programs__=())

    monkeypatch.setattr(small_m, "compile_bf16_to_fp6_small_m", fake_small_m)
    query = prep.Mxfp6DenseQuery(
        max_tokens=4,
        in_features=512,
        out_features=512,
        activation_format="e3m2",
        weight_format="e2m3",
        weight_storage="bytes",
        global_scale_kind="fp32",
        output_mode="bf16",
        per_row_global_scale=True,
    )
    config = prep.Mxfp6DenseConfig()
    from dataclasses import asdict

    prep.compile_mxfp6_dense.__wrapped__(asdict(query), asdict(config), 1, 48)
    assert seen_devices == [(4, 512, "e3m2", True, torch.device("cuda", 1))]


def test_eager_small_m_quantize_forwards_input_device_across_ordinals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.quantization.mxfp6.bf16_to_fp6_small_m as small_m
    import b12x.quantization.mxfp6.fp6_dense_weights as weights_mod

    saved_cache = dict(small_m._KERNEL_CACHE)
    small_m._KERNEL_CACHE.clear()
    try:
        active, streams = _install_two_ordinal_env(monkeypatch, small_m)
        compile_events: list[tuple[int, int]] = []
        launch_events: list[tuple[int, int]] = []
        scratch_devices: list[torch.device] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            compile_events.append((active[0], args[-1]))

            def raw(*call_args):
                launch_events.append((active[0], call_args[-1]))

            return raw

        monkeypatch.setattr(small_m, "b12x_compile", fake_compile)

        dev1 = torch.device("cuda", 1)

        def fake_scratch(m_pad: int, k: int, device: torch.device):
            scratch_devices.append(device)
            out = SimpleNamespace(
                packed_a_flat=_FakeCudaTensor(
                    torch.zeros((m_pad * k,), dtype=torch.uint8), device
                ),
                packed_a_storage=_FakeCudaTensor(
                    torch.zeros((m_pad * k,), dtype=torch.uint8), device
                ),
                scale_flat=_FakeCudaTensor(
                    torch.zeros((m_pad * (k // 32),), dtype=torch.uint8), device
                ),
                scale_storage=_FakeCudaTensor(
                    torch.zeros((m_pad * (k // 32),), dtype=torch.uint8), device
                ),
            )
            alpha = _FakeCudaTensor(torch.ones((1,), dtype=torch.float32), device)
            inv_gs = _FakeCudaTensor(torch.ones((m_pad,), dtype=torch.bfloat16), device)
            return out, alpha, inv_gs

        monkeypatch.setattr(weights_mod, "_small_m_quant_scratch", fake_scratch)

        mat_bf16 = _FakeCudaTensor(torch.zeros((2, 128), dtype=torch.bfloat16), dev1)
        w_gs = _FakeCudaTensor(torch.ones((1,), dtype=torch.float32), dev1)
        codes, scales, alpha, inv_gs = weights_mod._quantize_matrix_fp6_bytes_small_m(
            mat_bf16, "e3m2", w_gs, m_pad=128, per_row=True
        )
        assert codes.device == dev1
        assert scales.device == dev1
        assert alpha.device == dev1
        assert inv_gs.device == dev1
        assert scratch_devices == [dev1]
        assert compile_events == [(1, streams[1])]
        assert launch_events == [(1, streams[1])]
        assert active[0] == 0
    finally:
        small_m._KERNEL_CACHE.clear()
        small_m._KERNEL_CACHE.update(saved_cache)


@contextmanager
def _noop_ctx():
    yield


def test_wo_projection_quant_cute_ordinal_cache_and_device_stream_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.gemm.wo_projection._quant_cute as mod

    mod._get_compiled_wo_quant.cache_clear()
    try:
        active, streams = _install_two_ordinal_env(monkeypatch, mod)
        compile_events: list[tuple[int, int, object]] = []
        launch_events: list[tuple[int, int]] = []

        def fake_compile(_launch, *args, compile_spec=None):
            compile_events.append((active[0], args[-1], compile_spec.hash_key))

            def raw(*call_args):
                launch_events.append((active[0], call_args[-1]))

            return raw

        monkeypatch.setattr(mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(mod, "get_active_sm_count", lambda _dev: 48)

        dev0 = torch.device("cuda", 0)
        dev1 = torch.device("cuda", 1)

        # Reject non-CUDA tensors.
        cpu_t = torch.zeros((2, 512), dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="requires CUDA tensors"):
            mod.quantize_wo_grouped_rows_cute(
                cpu_t, cpu_t, cpu_t, cpu_t, m=2, groups=2, group_width=256
            )

        # GPU 0 is current; invoke grouped + group_major on GPU 1 tensors.
        def mk(dev):
            return (
                _FakeCudaTensor(torch.zeros((2, 512), dtype=torch.bfloat16), dev),
                _FakeCudaTensor(torch.zeros((2, 128), dtype=torch.uint32), dev),
                _FakeCudaTensor(torch.zeros((2, 16), dtype=torch.uint8), dev),
                _FakeCudaTensor(torch.zeros((2, 16), dtype=torch.uint8), dev),
            )

        s1, v1, sr1, sm1 = mk(dev1)
        mod.quantize_wo_grouped_rows_cute(
            s1, v1, sr1, sm1, m=2, groups=2, group_width=256
        )
        mod.quantize_wo_group_major_rows_cute(s1, v1, sr1, sm1, m=2, groups=2, rank=256)
        assert active[0] == 0
        assert [(d, st) for d, st, _ in compile_events] == [
            (1, streams[1]),
            (1, streams[1]),
        ]
        assert launch_events == [(1, streams[1]), (1, streams[1])]

        # Compiling for ordinal 0 produces a distinct launcher with identical compile_spec.key.
        s0, v0, sr0, sm0 = mk(dev0)
        mod.quantize_wo_grouped_rows_cute(
            s0, v0, sr0, sm0, m=2, groups=2, group_width=256
        )
        assert len(compile_events) == 3
        assert compile_events[2][0] == 0 and compile_events[2][1] == streams[0]
        assert compile_events[2][2] == compile_events[0][2]

        # Mismatched device on explicit ordinal launcher rejected.
        l1 = mod._get_compiled_wo_quant(
            "grouped",
            512,
            256,
            torch.bfloat16,
            False,
            0,
            0,
            0,
            torch.int64,
            torch.bfloat16,
            device_ordinal=1,
        )
        with pytest.raises(ValueError, match="must be on cuda:1"):
            l1(s0, s0, s0, v0, sr0, sm0, 2)
    finally:
        mod._get_compiled_wo_quant.cache_clear()


def test_mhc_pre_prefill_scopes_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.norm.mhc._pre_prefill as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    seen_runs: list[tuple[int, int]] = []
    seen_compiles: list[tuple[int, int]] = []

    monkeypatch.setattr(mod, "_to_kernel_tensor", lambda tensor, *_a, **_kw: tensor)
    monkeypatch.setattr(mod, "_norm_weight_kernel_tensor", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        mod,
        "run_compiled",
        lambda _compiled, args: seen_runs.append((active[0], args[-1])),
    )
    monkeypatch.setattr(
        mod,
        "_compile_mhc_entry",
        lambda _kernel, *, compile_spec, compile_args, runtime_args: (
            seen_compiles.append((active[0], runtime_args[-1]))
        ),
    )

    dev1 = torch.device("cuda", 1)
    residual = _FakeCudaTensor(torch.zeros((2, 4, 64), dtype=torch.bfloat16), dev1)
    output = _FakeCudaTensor(torch.zeros((2, 4, 64), dtype=torch.bfloat16), dev1)
    partials = _FakeCudaTensor(torch.zeros((2, 4, 64), dtype=torch.float32), dev1)

    mod.prepare_lagged_prefill(residual, output, partials, _prepared=SimpleNamespace())
    assert seen_runs == [(1, streams[1])]
    assert active[0] == 0

    mod.prepare_lagged_prefill(residual, output, partials, _prepared=None)
    assert seen_compiles == [(1, streams[1])]
    assert active[0] == 0


def test_dsa_indexer_fp8_grouped_decode_and_prefill_fused_scope_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.attention.dsa_indexer.fp8_grouped_decode as gdec
    import b12x.attention.dsa_indexer.fp8_prefill_fused as pf

    active, streams = _install_two_ordinal_env(monkeypatch, gdec, pf)

    # 1. fp8_grouped_decode
    gdec_runs: list[tuple[int, int]] = []
    monkeypatch.setattr(gdec, "_to_kernel_tensor", lambda tensor, *_a, **_kw: tensor)
    monkeypatch.setattr(
        gdec,
        "run_compiled",
        lambda _launcher, args: gdec_runs.append((active[0], args[-1])),
    )

    dev1 = torch.device("cuda", 1)
    q = _FakeCudaTensor(torch.zeros((1, 8, 128), dtype=torch.uint8), dev1)
    w = _FakeCudaTensor(torch.ones((1, 8), dtype=torch.float32), dev1)
    k_cache = _FakeCudaTensor(torch.zeros((4, 64 * 132), dtype=torch.uint8), dev1)
    pt = _FakeCudaTensor(torch.zeros((1, 4), dtype=torch.int32), dev1)
    req_ids = _FakeCudaTensor(torch.zeros((1,), dtype=torch.int32), dev1)
    seqlens = _FakeCudaTensor(torch.tensor([64], dtype=torch.int32), dev1)
    out_i = _FakeCudaTensor(torch.zeros((1, 2048), dtype=torch.int32), dev1)
    out_s = _FakeCudaTensor(torch.zeros((1, 2048), dtype=torch.float32), dev1)
    (carry_shape, carry_dt), (counts_shape, counts_dt), (meta_shape, meta_dt) = (
        gdec.fp8_grouped_decode_scratch_shapes(max_q_rows=1, topk=2048, num_ctas=16)
    )
    carry_pairs = _FakeCudaTensor(torch.zeros(carry_shape, dtype=carry_dt), dev1)
    split_counts = _FakeCudaTensor(torch.zeros(counts_shape, dtype=counts_dt), dev1)
    group_meta = _FakeCudaTensor(torch.zeros(meta_shape, dtype=meta_dt), dev1)

    gdec.run_fp8_grouped_decode(
        q_bytes=q,
        weights=w,
        index_k_cache=k_cache,
        page_table=pt,
        request_ids=req_ids,
        seqlens=seqlens,
        active_width=None,
        topk=2048,
        out_indices=out_i,
        out_scores=out_s,
        carry_pairs=carry_pairs,
        split_counts=split_counts,
        group_meta=group_meta,
        num_ctas=16,
        launchers=(SimpleNamespace(), SimpleNamespace(), SimpleNamespace()),
    )
    assert gdec_runs == [(1, streams[1])] * 3
    assert active[0] == 0

    # 2. fp8_prefill_fused
    import b12x._lib.compiler as compiler_mod

    pf_runs: list[tuple[int, int]] = []
    monkeypatch.setattr(pf, "_to_kernel_tensor", lambda tensor, *_a, **_kw: tensor)
    monkeypatch.setattr(
        compiler_mod,
        "run_compiled",
        lambda _launcher, args: pf_runs.append((active[0], args[-1])),
    )

    q_pf = _FakeCudaTensor(torch.zeros((1, 8, 128), dtype=torch.float8_e4m3fn), dev1)
    k_cache_pf = _FakeCudaTensor(torch.zeros((4, 64 * 132), dtype=torch.uint8), dev1)
    pt_pf = _FakeCudaTensor(torch.zeros((1, 4), dtype=torch.int32), dev1)
    qt = pf.fp8_prefill_fused_q_tile(8)
    ccap = pf.fp8_prefill_fused_carry_cap(2048)
    carry_pf = _FakeCudaTensor(torch.zeros((16, qt, ccap), dtype=torch.uint64), dev1)

    pf.run_fp8_prefill_fused(
        q_fp8=q_pf,
        weights=w,
        index_k_cache=k_cache_pf,
        real_page_table=pt_pf,
        seqlens=seqlens,
        carry_pairs=carry_pf,
        out_indices=out_i,
        out_scores=out_s,
        topk=2048,
        num_ctas=16,
        launcher=SimpleNamespace(),
    )
    assert pf_runs == [(1, streams[1])]
    assert active[0] == 0

    # Reject CPU q_fp8 (including q_rows == 0) and cross-device operands before launch.
    q_cpu_zero = torch.zeros((0, 8, 128), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        pf.run_fp8_prefill_fused(
            q_fp8=q_cpu_zero,
            weights=torch.ones((0, 8), dtype=torch.float32),
            index_k_cache=torch.zeros((4, 64 * 132), dtype=torch.uint8),
            real_page_table=torch.zeros((1, 4), dtype=torch.int32),
            seqlens=torch.zeros((0,), dtype=torch.int32),
            carry_pairs=torch.zeros((16, qt, ccap), dtype=torch.uint64),
            topk=2048,
            num_ctas=16,
            launcher=SimpleNamespace(),
        )
    dev0 = torch.device("cuda", 0)
    with pytest.raises(ValueError, match="index_k_cache device"):
        pf.run_fp8_prefill_fused(
            q_fp8=q_pf,
            weights=w,
            index_k_cache=_FakeCudaTensor(
                torch.zeros((4, 64 * 132), dtype=torch.uint8), dev0
            ),
            real_page_table=pt_pf,
            seqlens=seqlens,
            carry_pairs=carry_pf,
            out_indices=out_i,
            out_scores=out_s,
            topk=2048,
            num_ctas=16,
            launcher=SimpleNamespace(),
        )
    with pytest.raises(ValueError, match="carry_pairs device"):
        pf.run_fp8_prefill_fused(
            q_fp8=q_pf,
            weights=w,
            index_k_cache=k_cache_pf,
            real_page_table=pt_pf,
            seqlens=seqlens,
            carry_pairs=_FakeCudaTensor(
                torch.zeros((16, qt, ccap), dtype=torch.uint64), dev0
            ),
            out_indices=out_i,
            out_scores=out_s,
            topk=2048,
            num_ctas=16,
            launcher=SimpleNamespace(),
        )
    with pytest.raises(ValueError, match="out_scores device"):
        pf.run_fp8_prefill_fused(
            q_fp8=q_pf,
            weights=w,
            index_k_cache=k_cache_pf,
            real_page_table=pt_pf,
            seqlens=seqlens,
            carry_pairs=carry_pf,
            out_indices=out_i,
            out_scores=_FakeCudaTensor(
                torch.zeros((1, 2048), dtype=torch.float32), dev0
            ),
            topk=2048,
            num_ctas=16,
            launcher=SimpleNamespace(),
        )
    assert len(pf_runs) == 1


def test_qsa_score_cute_launch_scopes_device_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.attention.qsa._score_cute as mod

    active, streams = _install_two_ordinal_env(monkeypatch, mod)
    seen_runs: list[tuple[int, int]] = []

    monkeypatch.setattr(mod, "_pointer", lambda tensor, _dt: tensor.data_ptr())
    monkeypatch.setattr(mod, "compile_only_launches_enabled", lambda: False)

    def fake_raw(*args):
        seen_runs.append((active[0], args[-1]))

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)

    def mk_kw(dev):
        return dict(
            prepared_query=_FakeCudaTensor(
                torch.zeros((2, 64), dtype=torch.bfloat16), dev
            ),
            query_positions=_FakeCudaTensor(torch.zeros((2,), dtype=torch.int32), dev),
            request_ids=_FakeCudaTensor(torch.zeros((2,), dtype=torch.int32), dev),
            sequence_lengths=_FakeCudaTensor(torch.zeros((2,), dtype=torch.int32), dev),
            compressed_cache=_FakeCudaTensor(
                torch.zeros((2, 4, 64), dtype=torch.bfloat16), dev
            ),
            compressed_block_table=_FakeCudaTensor(
                torch.zeros((2, 4), dtype=torch.int32), dev
            ),
            scores=_FakeCudaTensor(torch.zeros((2, 4), dtype=torch.float32), dev),
            eligible_counts=_FakeCudaTensor(torch.zeros((2,), dtype=torch.int32), dev),
            merge_lengths=_FakeCudaTensor(torch.zeros((2,), dtype=torch.int32), dev),
            group_offset=0,
            group_count=1,
            caps=SimpleNamespace(),
            _prepared=fake_raw,
        )

    mod.launch_score_representatives(**mk_kw(dev1))
    assert seen_runs == [(1, streams[1])]
    assert active[0] == 0

    bad = mk_kw(dev1)
    bad["scores"] = _FakeCudaTensor(torch.zeros((2, 4), dtype=torch.float32), dev0)
    with pytest.raises(ValueError, match="must be on one device"):
        mod.launch_score_representatives(**bad)

    # Validation must reject CPU and mixed-device inputs BEFORE compiling when _prepared=None.
    compile_called = [False]

    def fail_if_compiled(**_kw):
        compile_called[0] = True
        raise AssertionError("compile_score_representatives must not run on bad inputs")

    monkeypatch.setattr(mod, "compile_score_representatives", fail_if_compiled)
    cpu_kw = mk_kw(dev1)
    cpu_kw["prepared_query"] = torch.zeros((2, 64), dtype=torch.bfloat16)
    cpu_kw["_prepared"] = None
    with pytest.raises(ValueError, match="requires CUDA tensors"):
        mod.launch_score_representatives(**cpu_kw)
    mixed_kw = mk_kw(dev1)
    mixed_kw["scores"] = _FakeCudaTensor(torch.zeros((2, 4), dtype=torch.float32), dev0)
    mixed_kw["_prepared"] = None
    with pytest.raises(ValueError, match="must be on one device"):
        mod.launch_score_representatives(**mixed_kw)
    assert compile_called == [False]


def test_gdp_decode_cute_kernels_scope_compile_and_launch_per_ordinal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b12x.sequence.gdp_decode._cute_kernels as mod

    saved = (
        dict(mod._DECODE_CACHE),
        dict(mod._COMMIT_CACHE),
        dict(mod._MULTI_COMMIT_CACHE),
    )
    mod.clear_caches()
    try:
        active, streams = _install_two_ordinal_env(monkeypatch, mod)
        compile_events: list[tuple[int, int]] = []
        launch_events: list[tuple[int, int]] = []

        def fake_compile(_kernel, *args, compile_spec=None):
            compile_events.append((active[0], args[-1]))

            def raw(*call_args):
                launch_events.append((active[0], call_args[-1]))

            return raw

        monkeypatch.setattr(mod, "b12x_compile", fake_compile)
        monkeypatch.setattr(mod, "get_sm_version", lambda _ord=None: 121)
        monkeypatch.setattr(mod, "_pointer", lambda t, _dt: t.data_ptr())
        monkeypatch.setattr(mod, "_fake_pointer", lambda _dt: 16)

        query = SimpleNamespace(
            heads=4,
            num_householder=1,
            max_width=2,
            qk_l2norm=True,
            fused_gate=True,
            recover_speculative_state=True,
            null_state_index=-1,
            a_dtype="float32",
            b_dtype="float32",
            a_log_dtype="float32",
            dt_bias_dtype="float32",
            state_indices_dtype="int32",
        )
        config = SimpleNamespace(block_v=32, rows_per_thread=2, use_pdl=False)

        with pytest.raises(ValueError, match="non-negative int"):
            mod.compile_decode_kernels(query, config, -1)

        # GPU 0 is current; compile for ordinal 1 must scope all 3 compiles to GPU 1.
        launchers = mod.compile_decode_kernels(query, config, 1)
        assert active[0] == 0
        assert compile_events == [(1, streams[1])] * 3

        dev0 = torch.device("cuda", 0)
        dev1 = torch.device("cuda", 1)

        def mk_t(dev, shape=(2, 4), dtype=torch.float32):
            return _FakeCudaTensor(torch.zeros(shape, dtype=dtype), dev)

        def mk_binding(dev):
            t32 = mk_t(dev, (2, 4, 4), torch.float32)
            tbf = mk_t(dev, (2, 4), torch.bfloat16)
            ti = mk_t(dev, (2, 2), torch.int32)
            ti64 = mk_t(dev, (2,), torch.int64)
            return SimpleNamespace(
                q=tbf,
                k=tbf,
                v=tbf,
                a=t32,
                b=t32,
                A_log=None,
                dt_bias=None,
                recurrent_state=t32,
                query_start_loc=ti,
                state_indices=ti,
                final_state_indices=ti,
                num_seqs=ti,
                output=tbf,
                delta_cache=t32,
                k_cache=t32,
                decay_cache=t32,
                source_state_indices=ti,
                accepted_lens=ti,
                boundary_state_indices=None,
                boundary_lens=None,
                state_base_addrs=ti64,
                state_slot_strides=ti64,
                batch=2,
                layers=2,
            )

        b1 = mk_binding(dev1)
        launchers["decode"](b1, scale=1.0, eps=1e-6, decay_lower_bound=None)
        launchers["commit"](b1)
        launchers["multi_commit"](b1)
        assert launch_events == [(1, streams[1])] * 3
        assert active[0] == 0

        # Mismatched device bindings rejected on all 3 launchers.
        b0 = mk_binding(dev0)
        with pytest.raises(ValueError, match="must be on cuda:1"):
            launchers["decode"](b0, scale=1.0, eps=1e-6, decay_lower_bound=None)
        with pytest.raises(ValueError, match="must be on cuda:1"):
            launchers["commit"](b0)
        with pytest.raises(ValueError, match="must be on cuda:1"):
            launchers["multi_commit"](b0)
    finally:
        mod._DECODE_CACHE.clear()
        mod._DECODE_CACHE.update(saved[0])
        mod._COMMIT_CACHE.clear()
        mod._COMMIT_CACHE.update(saved[1])
        mod._MULTI_COMMIT_CACHE.clear()
        mod._MULTI_COMMIT_CACHE.update(saved[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_bf16_to_fp6_small_m_explicit_device_and_side_stream() -> None:
    """Real CUDA smoke test: explicit device compile + non-default stream execution."""
    from b12x.quantization.mxfp6 import allocate_bf16_to_fp6_tma_outputs
    from b12x.quantization.mxfp6.bf16_to_fp6_small_m import compile_bf16_to_fp6_small_m

    device = torch.device("cuda", torch.cuda.current_device())
    m, k = 2, 256
    launch = compile_bf16_to_fp6_small_m(m, k, fmt="e3m2", per_row=True, device=device)
    side = torch.cuda.Stream(device=device)
    with torch.cuda.stream(side):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.25
        w_gscale = torch.ones((1,), dtype=torch.float32, device=device)
        out = allocate_bf16_to_fp6_tma_outputs(128, k, device=device, emit="bytes")
        alpha = torch.zeros((1,), dtype=torch.float32, device=device)
        inv_gs = torch.zeros((m,), dtype=torch.bfloat16, device=device)
        launch(x, w_gscale, out.packed_a_flat, out.scale_flat, alpha, inv_gs)
    side.synchronize()
    assert torch.isfinite(alpha).all()
    assert torch.isfinite(inv_gs).all()
    assert torch.all(inv_gs > 0)
