"""CPU and multi-GPU SM120 regressions for sparse_mla and _shared/mla device/stream scoping."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import cuda.bindings.driver as cuda
import pytest
import torch

from b12x._lib.utils import device as device_utils
from b12x.attention import sparse_mla
from b12x.attention._shared.mla import (
    api as mla_api,
    bitmask_union,
    bitmask_verify,
    h24_decode,
    h24_prefill,
    kernel as mla_kernel,
    kv_cache as mla_kv_cache,
    merge as mla_merge,
    prefill_mg as mla_prefill_mg,
)
from b12x.attention.sparse_mla import (
    _ops as sparse_ops,
    _paged_index_remap as remap_mod,
    _preparation as sparse_prep,
    pooled_selection as pooled_mod,
)


def _install_device_stream_spy(
    monkeypatch: pytest.MonkeyPatch, *, ambient_dev: int = 0
):
    state = {
        "current": ambient_dev,
        "entered": [],
        "stream_devs": [],
        "sm_queries": [],
    }

    @contextmanager
    def _fake_device(dev):
        idx = int(dev.index) if isinstance(dev, torch.device) else int(dev)
        prev = state["current"]
        state["entered"].append(idx)
        state["current"] = idx
        try:
            yield
        finally:
            state["current"] = prev

    def _fake_current_stream(dev=None):
        idx = (
            state["current"]
            if dev is None
            else (int(dev.index) if isinstance(dev, torch.device) else int(dev))
        )
        state["stream_devs"].append(idx)
        return SimpleNamespace(cuda_stream=0x2000 + idx)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: state["current"])
    monkeypatch.setattr(torch.cuda, "current_stream", _fake_current_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return state


def _fake_tensor(shape: tuple[int, ...], dtype: torch.dtype, ordinal: int = 1):
    base = torch.zeros(shape, dtype=dtype)
    return SimpleNamespace(
        shape=base.shape,
        ndim=base.ndim,
        dtype=base.dtype,
        device=torch.device("cuda", ordinal),
        is_cuda=True,
        data_ptr=lambda: 0x200000,
        numel=base.numel,
        element_size=base.element_size,
        is_contiguous=lambda: True,
        stride=base.stride,
        storage_offset=lambda: 0,
        view=base.view,
        reshape=base.reshape,
        as_strided=base.as_strided,
    )


def test_current_cuda_stream_forwards_target_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_device_stream_spy(monkeypatch, ambient_dev=0)

    s1 = device_utils.current_cuda_stream(torch.device("cuda", 1))
    assert int(s1) == 0x2001
    assert state["stream_devs"] == [1]

    s_cpu = device_utils.current_cuda_stream(torch.device("cpu"))
    assert int(s_cpu) == 0x2000
    assert state["stream_devs"] == [1, 0]

    for non_cuda_dev in ("cpu", "meta"):
        s_non_cuda = device_utils.current_cuda_stream(non_cuda_dev)
        assert int(s_non_cuda) == 0x2000
    s_cuda_str = device_utils.current_cuda_stream("cuda:1")
    assert int(s_cuda_str) == 0x2001

    s_from_none = device_utils.cuda_stream_from_int_or_current(
        None, torch.device("cuda", 1)
    )
    assert int(s_from_none) == 0x2001
    assert state["stream_devs"] == [1, 0, 0, 0, 1, 1]

    # cuda_device_context handles torch.device, int, str, None, and non-CUDA strings.
    for non_cuda_dev in (None, "cpu", "meta", torch.device("cpu"), -1, False):
        with device_utils.cuda_device_context(non_cuda_dev):
            assert state["current"] == 0
    for cuda_dev in (1, "cuda:1", torch.device("cuda", 1)):
        with device_utils.cuda_device_context(cuda_dev):
            assert state["current"] == 1
        assert state["current"] == 0


def test_shared_mla_stream_sm_and_capture_queries_use_operand_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_device_stream_spy(monkeypatch, ambient_dev=0)
    dev1 = torch.device("cuda", 1)

    # 1. h24_decode.should_use_cw32 queries SM count on explicit device=cuda:1.
    seen_sm_calls: list[tuple[object, object]] = []
    monkeypatch.setattr(
        device_utils,
        "get_active_sm_count",
        lambda dev=None, *, stream=None, available_sms=None: (
            seen_sm_calls.append((dev, int(stream) if stream is not None else None)),
            188,
        )[1],
    )
    enabled, _main, _splits = h24_decode.should_use_cw32(
        64,
        has_extra=False,
        topk=256,
        extra_topk=0,
        num_splits=3,
        chunks_per_split=2,
        max_chunks_per_row=32,
        device=dev1,
    )
    assert enabled is True
    assert seen_sm_calls == [(dev1, 0x2001)]

    # 2. mla.api._is_cuda_graph_capture_active enters target device before capture query.
    capture_devs: list[int] = []
    monkeypatch.setattr(
        torch.cuda,
        "is_current_stream_capturing",
        lambda: (capture_devs.append(state["current"]), True)[1],
    )
    assert mla_api._is_cuda_graph_capture_active(dev1) is True
    assert capture_devs == [1]
    assert state["current"] == 0
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 3. kv_cache writer args bind stream from kv_cache.device (cuda:1), not ambient device 0.
    monkeypatch.setattr(mla_kv_cache, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    kv_c = _fake_tensor((4, 512), torch.bfloat16, ordinal=1)
    k_pe = _fake_tensor((4, 64), torch.bfloat16, ordinal=1)
    kv_cache_528 = _fake_tensor((2, 64, 528), torch.uint8, ordinal=1)
    kv_cache_656 = _fake_tensor((2, 64, 656), torch.uint8, ordinal=1)
    kv_cache_flat = _fake_tensor((2, 64 * 528), torch.uint8, ordinal=1)
    slots = _fake_tensor((4,), torch.int64, ordinal=1)
    history = _fake_tensor((2, 64 * 528), torch.uint8, ordinal=1)
    history_rows = _fake_tensor((2,), torch.int64, ordinal=1)

    for args in (
        mla_kv_cache._glm_next_cache_writer_args(kv_c, kv_cache_528, slots),
        mla_kv_cache._glm_nsa_cache_writer_args(kv_c, k_pe, kv_cache_656, slots),
        mla_kv_cache._nvfp4_mla_writer_args(kv_c, k_pe, kv_cache_528, slots),
        mla_kv_cache._compressed_cache_writer_args(
            kv_c, kv_cache_flat, slots, 64, "swa", "deepseek_v4"
        ),
        mla_kv_cache._snapshot_cache_writer_args(
            kv_c, kv_cache_flat, slots, history, history_rows, 64
        ),
    ):
        assert int(args[-1]) == 0x2001

    # 4. kv_cache flat launches enter torch.cuda.device(kv_cache.device) for run_compiled.
    run_devs: list[int] = []
    monkeypatch.setattr(
        mla_kv_cache,
        "run_compiled",
        lambda _prog, _args: run_devs.append(state["current"]),
    )
    monkeypatch.setattr(
        mla_kv_cache, "_cache_writer_pdl_enabled", lambda *_a, **_kw: False
    )
    monkeypatch.setattr(
        mla_kv_cache, "_compile_glm_next_mla_cache_writer", lambda *_a, **_kw: object()
    )
    monkeypatch.setattr(
        mla_kv_cache, "_compile_glm_nsa_mla_cache_writer", lambda *_a, **_kw: object()
    )
    monkeypatch.setattr(
        mla_kv_cache, "_compile_nvfp4_mla_writer", lambda *_a, **_kw: object()
    )
    mla_kv_cache._concat_and_cache_glm_next_mla_flat_launch(kv_c, kv_cache_528, slots)
    mla_kv_cache._concat_and_cache_glm_nsa_mla_flat_launch(
        kv_c, k_pe, kv_cache_656, slots
    )
    mla_kv_cache._concat_and_cache_nvfp4_mla_fp8_rope_flat_launch(
        kv_c, k_pe, kv_cache_528, slots
    )
    assert run_devs == [1, 1, 1]

    # 5. _paged_index_remap scopes compile and run to logical_indices.device and stream.
    monkeypatch.setattr(remap_mod, "_flat_i32", lambda t: t)
    remap_seen: list[tuple[str, int, int]] = []
    monkeypatch.setattr(
        remap_mod,
        "compile_cute",
        lambda _entry, *args, **_kw: (
            remap_seen.append(("compile", state["current"], int(args[-1]))),
            object(),
        )[1],
    )
    monkeypatch.setattr(
        remap_mod,
        "run_compiled",
        lambda _compiled, args: remap_seen.append(
            ("run", state["current"], int(args[-1]))
        ),
    )
    i32_2d = _fake_tensor((2, remap_mod.TOPK), torch.int32, ordinal=1)
    i32_1d = _fake_tensor((2,), torch.int32, ordinal=1)
    binding = remap_mod.Binding(
        request_ids=i32_1d,
        block_table=i32_2d,
        logical_indices=i32_2d,
        physical_indices=i32_2d,
        input_counts=i32_1d,
        selected_counts=i32_1d,
        max_q_rows=2,
        num_cache_blocks=4,
        block_stride_records=64,
        token_stride_records=1,
        request_relative=False,
    )
    remap_mod.clear_caches()
    launcher = remap_mod._resolve_launcher(binding=binding)
    launcher.run(binding)
    remap_mod.clear_caches()
    assert remap_seen == [("compile", 1, 0x2001), ("run", 1, 0x2001)]

    # Opaque/stub bindings without logical_indices still work for cache-eviction tests.
    with monkeypatch.context() as mp:
        mp.setattr(remap_mod, "_signature", lambda _b: (2, 16, False))
        mp.setattr(remap_mod, "_launch", lambda _b: ("entry", (0x2000,), "spec"))
        remap_mod._compile(binding=object())
        remap_mod.clear_caches()

    # 6. merge flat launch enters output.device and binds output.device stream.
    merge_seen: list[tuple[int, int]] = []
    monkeypatch.setattr(mla_merge, "_to_kernel_tensor", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(
        mla_merge,
        "run_compiled",
        lambda _prog, args: merge_seen.append((state["current"], int(args[-1]))),
    )
    tmp_out = _fake_tensor((2, 16, 2, 512), torch.bfloat16, ordinal=1)
    tmp_lse = _fake_tensor((2, 16, 2), torch.float32, ordinal=1)
    nchunks = _fake_tensor((1,), torch.int32, ordinal=1)
    out = _fake_tensor((2, 16, 512), torch.bfloat16, ordinal=1)
    sink = _fake_tensor((16,), torch.float32, ordinal=1)
    mla_merge._sparse_mla_split_decode_merge_flat_launch(
        tmp_out,
        tmp_lse,
        nchunks,
        out,
        sink,
        tmp_out,
        tmp_lse,
        out,
        2,
        False,
        _prepared=object(),
    )
    assert merge_seen == [(1, 0x2001)]

    # 7. sparse_mla._preparation writer states enter kv_cache.device on run.
    writer_run_devs: list[int] = []
    monkeypatch.setattr(
        mla_kv_cache,
        "_validate_glm_next_mla_cache_writer_args",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        mla_kv_cache,
        "_validate_glm_nsa_mla_cache_writer_args",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        mla_kv_cache,
        "run_compiled",
        lambda _prog, args: writer_run_devs.append((state["current"], int(args[-1]))),
    )
    w_state = sparse_prep._WriterState(kv_cache_528, slots, object(), nvfp4=False)
    w_state.run(kv_c, kv_cache_528, slots)
    nsa_state = sparse_prep._GlmNsaWriterState(kv_cache_656, slots, object())
    nsa_state.run(kv_c, k_pe, kv_cache_656, slots)
    assert writer_run_devs == [(1, 0x2001), (1, 0x2001)]

    # 8. sparse_mla._ops custom ops enter operand CUDA device context.
    ops_devs: list[int] = []
    monkeypatch.setattr(sparse_ops, "plan_from_handle", lambda _h: object())
    monkeypatch.setattr(
        sparse_prep,
        "writer_state",
        lambda _p, device=None: SimpleNamespace(
            run=lambda *_a: ops_devs.append(state["current"])
        ),
    )
    monkeypatch.setattr(
        sparse_prep,
        "glm_nsa_writer_state",
        lambda _p, device=None: SimpleNamespace(
            run=lambda *_a: ops_devs.append(state["current"])
        ),
    )
    sparse_ops.cache_write._init_fn(kv_c, kv_cache_528, slots, 0)
    sparse_ops.glm_nsa_cache_write._init_fn(kv_c, k_pe, kv_cache_656, slots, 0)
    assert ops_devs == [1, 1]
    assert state["current"] == 0

    # 8b. compressed_sparse_mla/cache_writer scopes materialize and write to cache.device.
    from b12x.attention.compressed_sparse_mla import cache_writer as csm_writer

    csm_events: list[tuple[str, int, int | None]] = []
    monkeypatch.setattr(
        csm_writer,
        "compile_cache_writer",
        lambda _payload, _ord: (
            csm_events.append(("compile", state["current"], None)),
            SimpleNamespace(__b12x_programs__=()),
        )[1],
    )
    monkeypatch.setattr(
        csm_writer,
        "load_programs",
        lambda _prog: csm_events.append(("load", state["current"], None)),
    )
    monkeypatch.setattr(
        mla_kv_cache,
        "_validate_compressed_cache_writer",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        mla_kv_cache,
        "_validate_cache_snapshot",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        mla_kv_cache,
        "run_compiled",
        lambda _prog, args: csm_events.append(("run", state["current"], int(args[-1]))),
    )
    csm_plan = csm_writer.plan(
        csm_writer.CacheWriterQuery(
            max_rows=4, page_size=64, cache_kind="swa", cache_format="deepseek_v4"
        ),
        device=dev1,
    )
    csm_state = csm_plan._materialize(None, SimpleNamespace(ordinal=1))
    csm_state.write(
        kv_c,
        kv_cache_flat,
        slots,
        page_size=64,
        cache_kind="swa",
        cache_format="deepseek_v4",
    )
    csm_snap_state = csm_writer._CacheWriterState(
        csm_writer.CacheWriterQuery(
            max_rows=4,
            page_size=192,
            cache_kind="swa",
            cache_format="deepseek_v41",
            snapshot_tokens=128,
            max_requests=2,
        ),
        object(),
    )
    csm_snap_state.write(
        kv_c,
        kv_cache_flat,
        slots,
        page_size=192,
        cache_kind="swa",
        cache_format="deepseek_v41",
        history=history,
        history_rows=history_rows,
    )
    assert csm_events == [
        ("compile", 1, None),
        ("load", 1, None),
        ("run", 1, 0x2001),
        ("run", 1, 0x2001),
    ]
    assert state["current"] == 0

    # 8c. mla.api._final_lse_from_split_workspace scopes Triton launches to chunk_lse.device.
    triton_devs: list[tuple[str, int]] = []
    if mla_api.triton is not None:
        monkeypatch.setattr(
            mla_api,
            "launch_triton",
            lambda _k, _grid, *_a: (
                triton_devs.append(("eager", state["current"])),
                object(),
            )[1],
        )

        class _FakePrepared:
            def __getitem__(self, _grid):
                return lambda *_a: triton_devs.append(("prepared", state["current"]))

        fake_prepared = _FakePrepared()
        ws_lse = SimpleNamespace(
            final_lse=_fake_tensor((2, 16), torch.float32, ordinal=1),
            tmp_lse=_fake_tensor((2, 16, 2), torch.float32, ordinal=1),
        )
        ws_lse.final_lse.as_strided = lambda _shape, _stride: ws_lse.final_lse
        ws_lse.tmp_lse.as_strided = lambda _shape, _stride: ws_lse.tmp_lse
        monkeypatch.setattr(
            mla_api, "_validate_tensor_storage_bounds", lambda *_a, **_kw: None
        )
        mla_api._final_lse_from_split_workspace(
            workspace=ws_lse,
            q_rows=2,
            num_heads=16,
            launch_num_chunks=2,
            scale="natural",
        )
        mla_api._final_lse_from_split_workspace(
            workspace=ws_lse,
            q_rows=2,
            num_heads=16,
            launch_num_chunks=2,
            scale="natural",
            _prepared=fake_prepared,
        )
        assert triton_devs == [("eager", 1), ("prepared", 1)]
        assert state["current"] == 0

    # 9. Verify h24_decode, h24_prefill, kernel, and prefill_mg runtime builders use operand device stream.
    monkeypatch.setattr(mla_kernel, "_to_cute", lambda t, *_a, **_kw: t)
    monkeypatch.setattr(mla_prefill_mg, "_to_cute", lambda t, *_a, **_kw: t)
    q1 = _fake_tensor((2, 24, 576), torch.bfloat16, ordinal=1)
    kv1 = _fake_tensor((64 * 528,), torch.uint8, ordinal=1)
    idx1 = _fake_tensor((2, 64), torch.int32, ordinal=1)
    len1 = _fake_tensor((2,), torch.int32, ordinal=1)
    mid_out1 = _fake_tensor((2, 24, 2, 512), torch.bfloat16, ordinal=1)
    mid_lse1 = _fake_tensor((2, 24, 2), torch.float32, ordinal=1)
    out1 = _fake_tensor((2, 24, 512), torch.bfloat16, ordinal=1)
    lse1 = _fake_tensor((2, 24), torch.float32, ordinal=1)
    sink1 = _fake_tensor((24,), torch.float32, ordinal=1)

    h24_dec_args = h24_decode._decode_runtime_args(
        q1,
        kv1,
        idx1,
        mid_out1,
        mid_lse1,
        len1,
        kv1,
        idx1,
        len1,
        1.0,
        1.0,
        1,
        64,
        64,
        None,
        1,
        has_extra=False,
        output=out1,
        attn_sink=sink1,
    )
    assert int(h24_dec_args[-1]) == 0x2001

    h24_pf_args = h24_prefill._prefill_runtime_args(
        q1,
        kv1,
        idx1,
        len1,
        sink1,
        out1,
        lse1,
        kv1,
        idx1,
        len1,
        1.0,
        1.0,
        64,
        False,
        0,
    )
    assert int(h24_pf_args[-1]) == 0x2001

    k_seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        mla_kernel,
        "run_compiled",
        lambda _prog, args: k_seen.append((state["current"], int(args[-1]))),
    )
    mla_kernel._sparse_mla_decode_grid_flat_launch(
        q1,
        kv1,
        idx1,
        mid_out1,
        mid_lse1,
        len1,
        kv1,
        idx1,
        len1,
        1.0,
        1.0,
        1,
        0,
        1,
        False,
        64,
        64,
        0,
        1,
        1,
        1,
        64,
        64,
        0,
        1,
        16,
        0,
        False,
        True,
        _prepared=object(),
    )
    assert k_seen == [(1, 0x2001)]
    assert state["current"] == 0


@torch.no_grad()
def test_sparse_mla_and_cache_writers_non_current_device_cuda() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() < 2
        or torch.cuda.get_device_capability(0)[0] != 12
        or torch.cuda.get_device_capability(1)[0] != 12
    ):
        pytest.skip("requires >= 2 SM120/SM121 CUDA GPUs")

    from b12x.preparation import PreparationSession, PreparedCall

    # Keep ambient current device pinned to cuda:0 while compiling and running on cuda:1!
    torch.cuda.set_device(0)
    dev1 = torch.device("cuda", 1)
    stream1 = torch.cuda.Stream(device=dev1)

    rows = 4
    heads = 16
    page_size = 64
    width = 128
    num_pages = 4

    gen = torch.Generator(device=dev1).manual_seed(2026)
    kv_c = (
        torch.randn((rows, 512), generator=gen, device=dev1, dtype=torch.bfloat16) * 0.1
    )
    k_pe = (
        torch.randn((rows, 64), generator=gen, device=dev1, dtype=torch.bfloat16) * 0.1
    )
    q = (
        torch.randn(
            (rows, heads, 512), generator=gen, device=dev1, dtype=torch.bfloat16
        )
        * 0.1
    )
    cache_528 = torch.zeros((num_pages, page_size, 528), device=dev1, dtype=torch.uint8)
    cache_656 = torch.zeros((num_pages, page_size, 656), device=dev1, dtype=torch.uint8)
    slots = torch.arange(rows, device=dev1, dtype=torch.int64)
    selected = torch.full((rows, width), -1, device=dev1, dtype=torch.int32)
    selected[:, :rows] = torch.arange(rows, device=dev1, dtype=torch.int32)
    lengths = torch.full((rows,), rows, device=dev1, dtype=torch.int32)

    writer_528 = sparse_mla.plan_cache_writer(kv_c, cache_528, slots)
    writer_656 = sparse_mla.plan_glm_nsa_cache_writer(kv_c, k_pe, cache_656, slots)
    attn_plan = sparse_mla.plan(
        sparse_mla.Caps(
            device=dev1,
            num_q_heads=heads,
            max_q_rows=rows,
            max_width=width,
            softmax_scale=256**-0.5,
            max_batch=rows,
            max_kv_rows=num_pages * page_size,
            kv_dtype=torch.uint8,
            head_dim=512,
            v_head_dim=512,
            page_size=page_size,
            model_type=sparse_mla.ModelType.GLM_NEXT,
            cache_record_bytes=528,
            mode="decode",
        )
    )
    (spec,) = attn_plan.scratch_specs()
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=dev1)

    with PreparationSession(device=dev1, autotune=False, compile_workers=0) as session:
        session.prepare(
            (
                writer_528.request(
                    name="w528",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv_c, cache_528, slots)
                    ),
                ),
                writer_656.request(
                    name="w656",
                    prepare_call=lambda st: PreparedCall(
                        run=lambda: st.run(kv_c, k_pe, cache_656, slots)
                    ),
                ),
                attn_plan.request(
                    name="attn",
                    prepare_call=lambda st: (
                        lambda rt: PreparedCall(
                            run=lambda: st.run(rt, kv_cache=cache_528), owners=(rt,)
                        )
                    )(
                        st.bind(
                            scratch=scratch,
                            q=q,
                            selected_indices=selected,
                            cache_seqlens_int32=lengths,
                            nsa_cache_seqlens_int32=lengths,
                            kv_cache=cache_528,
                        )
                    ),
                ),
            )
        )
        assert torch.cuda.current_device() == 0

        binding = sparse_mla.bind(
            attn_plan,
            scratch=scratch,
            q=q,
            kv_cache=cache_528,
            selected_indices=selected,
            cache_lengths=lengths,
            selected_lengths=lengths,
        )
        with torch.cuda.stream(stream1):
            sparse_mla.concat_and_cache_glm_next_mla(
                kv_c, cache_528, slots, plan=writer_528
            )
            sparse_mla.concat_and_cache_glm_nsa_mla(
                kv_c, k_pe, cache_656, slots, plan=writer_656
            )
            out = sparse_mla.run(binding)
        stream1.synchronize()

    assert torch.cuda.current_device() == 0
    assert cache_528[0, :rows].any()
    assert cache_656[0, :rows].any()
    assert out.device == dev1
    assert torch.isfinite(out).all()
