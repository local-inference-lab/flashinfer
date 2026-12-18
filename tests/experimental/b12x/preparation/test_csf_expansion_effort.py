"""Host-only compact scale expansion search and compilation metadata checks."""

from contextlib import nullcontext
from dataclasses import asdict, replace

import pytest

from b12x._lib.quant import csf_blocks_tuning as expansion


def query(routes, effort="default", experts=384):
    first = (4608, 160, 1, 9, 160, 4608, experts, 1, 1)
    second = (5120, 72, 1, 9, 72, 5120, experts, 1, 1)
    return expansion.CsfExpansionQuery(
        first, second, routes, "int32", autotune_effort=effort
    )


@pytest.mark.parametrize("routes", (6, 63, 64, 384, 390, 1536, 6138, 6144))
def test_nested_candidates_and_heuristic_default(routes):
    candidates = []
    for effort in ("off", "default", "audit"):
        q = query(routes, effort)
        configuration = expansion.TUNING.configure(q, device=None)
        default = configuration.default
        payload = expansion.TUNING.config_payload(default)
        configuration.space.validate(payload)
        configs = {config for _, config in expansion.TUNING.iterate(configuration)}
        assert default in configs
        assert not any(c.direct_routes and c.bitmap_routes for c in configs)
        if effort == "off":
            assert configs == {default}
        candidates.append(configs)
    assert candidates[0] <= candidates[1] < candidates[2]
    if routes >= 16 * 384:
        assert {c.groups_per_task for c in candidates[2] - candidates[1]} == {
            1,
            2,
            4,
            64,
        }
        assert (len(candidates[1]), len(candidates[2])) == (6, 14)
    else:
        assert {c.groups_per_task for c in candidates[2] - candidates[1]} == {1, 64}
        if 384 < routes < 6144:
            assert (len(candidates[1]), len(candidates[2])) == (20, 28)
        elif 64 <= routes <= 384:
            assert (len(candidates[1]), len(candidates[2])) == (30, 42)
        else:
            assert (len(candidates[1]), len(candidates[2])) == (10, 14)


def test_above_expert_count_direct_routes_are_never_raced_but_can_be_pinned():
    config = expansion.CsfExpansionConfig(direct_routes=True)
    payload = asdict(config)
    for effort in ("off", "default", "audit"):
        q = query(390, effort)
        expansion.TUNING.validate_config(q, config, None)
        with pytest.raises(ValueError, match="correctness"):
            expansion.TUNING.parameter_space(q, None).validate(payload)
        assert expansion.TUNING.configure(q, device=None, override=config).pinned == (
            config
        )


@pytest.mark.parametrize("routes", (63, 6144))
@pytest.mark.parametrize("switch", ("direct_routes", "bitmap_routes"))
def test_audit_preserves_fixed_route_policy(routes, switch):
    q = query(routes, "audit")
    config = expansion.CsfExpansionConfig(**{switch: True})
    with pytest.raises(ValueError, match="presence-routed"):
        expansion.TUNING.validate_config(q, config, None)
    with pytest.raises(ValueError):
        expansion.TUNING.lower(q, None, asdict(config))


def test_audit_rejects_direct_bitmap_combination():
    q = query(390, "audit")
    config = expansion.CsfExpansionConfig(direct_routes=True, bitmap_routes=True)
    with pytest.raises(ValueError, match="do not use"):
        expansion.TUNING.validate_config(q, config, None)
    with pytest.raises(ValueError, match="eligible values"):
        expansion.TUNING.parameter_space(q, None).validate(asdict(config))


def test_effort_captured_by_query_and_excluded_from_program_metadata(monkeypatch):
    base = query(390)
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "audit")
    captured = expansion.CsfExpansionQuery(
        base.first, base.second, base.routes, base.ids_dtype
    )
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    assert captured.autotune_effort == "audit"
    assert len(expansion.TUNING.eligible_plan(captured, None).candidates) == 28
    assert len(expansion.TUNING.eligible_plan(base, None).candidates) == 20
    assert expansion.TUNING.encode_query(captured) != expansion.TUNING.encode_query(
        base
    )
    program_payload = expansion._program_query_payload(base)
    assert "autotune_effort" not in program_payload
    assert program_payload == expansion._program_query_payload(captured)

    calls = []
    monkeypatch.setattr(expansion.torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(
        expansion,
        "compile_nvfp4_csf_pair",
        lambda *args, **kwargs: calls.append(args),
    )
    monkeypatch.setattr(
        expansion,
        "compile_csf_active_experts",
        lambda *args, **kwargs: calls.append(args),
    )
    config = asdict(expansion.CsfExpansionConfig())
    for effort in ("off", "default", "audit"):
        expansion.compile_expansion._function(
            expansion._program_query_payload(replace(base, autotune_effort=effort)),
            config,
            0,
        )
    assert len(calls) == 30
    assert calls[:10] == calls[10:20] == calls[20:]


def _device(cc: tuple[int, int]):
    from b12x.preparation import DeviceIdentity

    sm_count = 48 if cc == (12, 1) else 188 if cc == (12, 0) else 148
    return DeviceIdentity("nvidia", cc, sm_count, f"SM{cc[0]}{cc[1]}")


def test_sm121_default_config_bounds_and_non_sm121_isolation():
    sm121 = _device((12, 1))
    sm120 = _device((12, 0))
    sm103 = _device((10, 3))

    # 4-bit (NVFP4) Qwen4-35B TP2-sized planes: 96 KiB/expert (24 MiB at E=256).
    nv_small_first = (512, 128, 4, 9, 512, 128, 256, 0, 1)
    nv_small_second = (2048, 16, 4, 9, 2048, 16, 256, 0, 1)
    # 4-bit (NVFP4) DSV4.1 TP2-sized planes: 1080 KiB/expert (>24 MiB once routes >= 23).
    nv_large_first = (2304, 320, 4, 9, 2304, 320, 384, 0, 1)
    nv_large_second = (5120, 72, 4, 9, 5120, 72, 384, 0, 1)
    # 1-bit (MXFP4) DSV4.1 TP2-sized planes.
    mx_first = (2304, 160, 1, 9, 1152, 160, 384, 2, 2)
    mx_second = (5120, 36, 1, 9, 5120, 36, 384, 2, 1)

    cases = [
        # (first, second, routes, want_sh, want_direct, want_bitmap)
        # Small-footprint NVFP4 (<64 routes): shared_exceptions=True, direct=False, bitmap=False
        (nv_small_first, nv_small_second, 8, True, False, False),
        (nv_small_first, nv_small_second, 63, True, False, False),
        # Presence-routed NVFP4 <= min(E//2, 192) and <= 24 MiB: shared=True, direct=True
        (nv_small_first, nv_small_second, 64, True, True, False),
        (nv_small_first, nv_small_second, 128, True, True, False),
        # Above E//2 (=128): bitmap_routes=True, shared_exceptions still True (256 * 96 KiB == 24 MiB)
        (nv_small_first, nv_small_second, 129, True, False, True),
        (nv_small_first, nv_small_second, 4096, True, False, False),
        # Large NVFP4: M=1 (6 routes = 6.3 MiB <= 24 MiB) uses shared_exceptions=True
        (nv_large_first, nv_large_second, 6, True, False, False),
        # Large NVFP4: 24 routes = 25.3 MiB > 24 MiB disables shared_exceptions
        (nv_large_first, nv_large_second, 24, False, False, False),
        # Large NVFP4: 64..192 routes (<= E//2=192) uses direct_routes=True, shared_exceptions=False
        (nv_large_first, nv_large_second, 72, False, True, False),
        (nv_large_first, nv_large_second, 192, False, True, False),
        # Above 192 routes: reverts to bitmap_routes=True
        (nv_large_first, nv_large_second, 193, False, False, True),
        # MXFP4 (1-bit): never enables shared_exceptions; enables direct_routes in 64..min(E//2, 192)
        (mx_first, mx_second, 6, False, False, False),
        (mx_first, mx_second, 64, False, True, False),
        (mx_first, mx_second, 192, False, True, False),
        (mx_first, mx_second, 193, False, False, True),
        (mx_first, mx_second, 6144, False, False, False),
    ]
    for first, second, routes, want_sh, want_direct, want_bitmap in cases:
        q = expansion.CsfExpansionQuery(first, second, routes, "int32")
        sm121_cfg = expansion.TUNING.default_config(q, sm121)
        assert sm121_cfg == expansion.CsfExpansionConfig(
            groups_per_task=16
            if (want_direct and first[2] == 1 and second[2] == 1)
            else 8,
            shared_exceptions=want_sh,
            bitmap_routes=want_bitmap,
            direct_routes=want_direct,
        ), (routes, sm121_cfg)
        assert sm121_cfg in {c for _, c in expansion.TUNING.choices(q, sm121)}
        baseline = expansion.CsfExpansionConfig(
            groups_per_task=8,
            shared_exceptions=False,
            bitmap_routes=expansion._uses_presence(q),
            direct_routes=False,
        )
        for non_sm121 in (None, sm120, sm103):
            assert expansion.TUNING.default_config(q, non_sm121) == baseline

    # Exact E=128 vs E=126 boundary at routes=64 and E=512 at routes=192 vs 193.
    g128 = (512, 128, 4, 9, 512, 128, 128, 0, 1)
    g126 = (512, 128, 4, 9, 512, 128, 126, 0, 1)
    g512 = (1280, 160, 4, 9, 1280, 160, 512, 0, 1)
    assert (
        expansion.TUNING.default_config(
            expansion.CsfExpansionQuery(g128, g128, 64, "int32"), sm121
        ).direct_routes
        is True
    )
    assert (
        expansion.TUNING.default_config(
            expansion.CsfExpansionQuery(g126, g126, 64, "int32"), sm121
        ).direct_routes
        is False
    )
    assert (
        expansion.TUNING.default_config(
            expansion.CsfExpansionQuery(g512, g512, 192, "int64"), sm121
        ).direct_routes
        is True
    )
    assert (
        expansion.TUNING.default_config(
            expansion.CsfExpansionQuery(g512, g512, 193, "int64"), sm121
        ).direct_routes
        is False
    )

    # Exact 24 MiB boundary: 24 MiB inclusive enables shared_exceptions; +4 KiB disables it.
    exact_24m = (
        128,
        128,
        4,
        9,
        128,
        128,
        1024,
        0,
        1,
    )  # 16 KiB per plane -> 32 KiB/expert
    assert (
        expansion.TUNING.default_config(
            expansion.CsfExpansionQuery(exact_24m, exact_24m, 768, "int32"), sm121
        ).shared_exceptions
        is True
    )  # 768 * 32 KiB == 24 MiB
    assert (
        expansion.TUNING.default_config(
            expansion.CsfExpansionQuery(exact_24m, exact_24m, 769, "int32"), sm121
        ).shared_exceptions
        is False
    )  # 769 * 32 KiB > 24 MiB


def test_default_config_valid_and_reachable_across_devices_and_efforts():
    devices = (None, _device((10, 3)), _device((12, 0)), _device((12, 1)))
    for dev in devices:
        for bits, dest in ((4, 0), (4, 1), (1, 1), (1, 2)):
            for experts in (8, 64, 128, 256, 384, 512):
                first = (512, 128, bits, 9, 512, 128, experts, dest, 1)
                second = (1024, 32, bits, 9, 1024, 32, experts, dest, 1)
                for routes in (1, 8, 63, 64, 80, 128, 192, 193, 256, 16 * experts):
                    for ids_dtype in ("int32", "int64"):
                        for effort in ("off", "default", "audit"):
                            q = expansion.CsfExpansionQuery(
                                first,
                                second,
                                routes,
                                ids_dtype,
                                autotune_effort=effort,
                            )
                            configuration = expansion.TUNING.configure(q, device=dev)
                            default = configuration.default
                            expansion.TUNING.validate_config(q, default, dev)
                            configuration.space.validate(
                                expansion.TUNING.config_payload(default)
                            )
                            configs = {
                                cfg
                                for _, cfg in expansion.TUNING.iterate(configuration)
                            }
                            assert default in configs
                            if effort == "off":
                                assert configs == {default}
