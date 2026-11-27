"""Bit-exact lossless TP4-to-TP2 pair merging for P8 TrellisMX sidecars.

Each TP2 rank owns two contiguous TP4 rank slices along the intermediate axis:

* TP2 rank 0 merges TP4 ranks ``(0, 1)``;
* TP2 rank 1 merges TP4 ranks ``(2, 3)``.

All replicated tensors and rate-assignment tables are verified byte-identical
across the pair before merging. Intermediate scale planes, procedural-NPK
trellis streams, and expanded UE8M0 weight-scale planes are concatenated along
the intermediate axis with zero requantization and zero loss.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .p8_coupled_scales import (
    COUPLED_SCHEMA as P8_COUPLED_SCHEMA,
    rank_local_coupled_signs,
    tensor_sha256,
)
from .rates import (
    CSF_ROW_BASE_ACCEPTED,
    PER_EXPERT_SCHEMAS,
    RATE_CODE,
    RATE_TILE_U32,
    decode_row_base_csf_plane,
    normalize_rate_set,
)

__all__ = [
    "merge_tp4_pair_to_tp2",
    "merge_tp4_pair_tensors",
    "merge_tp4_pair_to_safetensors",
    "open_tp2_pair",
]

_SHARED_METADATA_KEYS = (
    "schema",
    "model_name",
    "layer",
    "num_experts",
    "hidden_size",
    "global_intermediate",
    "local_intermediate_size",
    "law",
    "alphabet",
    "scale",
    "ldlq",
    "compander_scale",
    "pair_mix_multiplier",
    "pair_mix_increment",
    "rate_set",
    "rate_assignment_sha256",
    "bits",
    "boundary",
    "activation",
    "component",
    "composition_target",
    "cast_order",
    "codec_v2",
    "full_coupled",
    "h512",
    "h128",
    "transform_id",
    "coupled_scale_order",
    "fc1_scale_plane_order",
    "fc1_trellis_slot_order",
    "fc1_interleave",
    "quantized_input_order",
    "quantized_down_order",
    "sign_generator",
    "sign_draw",
    "sign_pre_axis",
    "sign_post_axis",
    "tp_slice",
    "gate_up_suh_shared",
    "down_svh_shared",
    "coupled_signs_shared",
    "signed_scales",
    "source_design_sha256",
    "encoder_transform_sha256",
    "mtp_capture_sha256",
    "mtp_scale_policy",
    "mtp_scale_source_sha256",
    "experts_k2",
    "experts_p25",
    "experts_k3",
    "experts_k4",
    "experts_k5",
)

_REPLICATED_TENSORS = (
    "gate_up_suh_fp16",
    "down_svh_fp16",
    "coupled_sign_draw_u8",
    "expert_rate_u8",
    "expert_slot_u16",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expand_rank_scales(
    tensors: Mapping[str, torch.Tensor],
    metadata: Mapping[str, str],
    *,
    experts: int,
    hidden: int,
    local: int,
    verify_sha256: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "w13_scale_ue8m0" in tensors and "w2_scale_ue8m0" in tensors:
        w13_scale = tensors["w13_scale_ue8m0"].detach().cpu().contiguous()
        w2_scale = tensors["w2_scale_ue8m0"].detach().cpu().contiguous()
    elif "w13_scale_csf_base" in tensors and "w2_scale_csf_base" in tensors:
        encoding = metadata.get("csf_encoding")
        if encoding not in CSF_ROW_BASE_ACCEPTED:
            raise RuntimeError(f"unsupported row-base CSF encoding: {encoding!r}")
        w13_scale = decode_row_base_csf_plane(
            tensors["w13_scale_csf_base"],
            tensors["w13_scale_csf_bitplane"],
            tensors["w13_scale_csf_exceptions"],
            tensors["w13_scale_csf_exc_index"],
            shape=(experts, 2 * local, hidden // 32),
        )
        w2_scale = decode_row_base_csf_plane(
            tensors["w2_scale_csf_base"],
            tensors["w2_scale_csf_bitplane"],
            tensors["w2_scale_csf_exceptions"],
            tensors["w2_scale_csf_exc_index"],
            shape=(experts, hidden, local // 32),
        )
    else:
        raise RuntimeError(
            "TP4 sidecar is missing UE8M0 or row-base CSF weight scale tensors"
        )

    expected_w13 = (experts, 2 * local, hidden // 32)
    expected_w2 = (experts, hidden, local // 32)
    if w13_scale.dtype != torch.uint8 or tuple(w13_scale.shape) != expected_w13:
        raise RuntimeError(
            f"unexpected w13_scale shape {tuple(w13_scale.shape)} dtype {w13_scale.dtype}; "
            f"expected uint8 {expected_w13}"
        )
    if w2_scale.dtype != torch.uint8 or tuple(w2_scale.shape) != expected_w2:
        raise RuntimeError(
            f"unexpected w2_scale shape {tuple(w2_scale.shape)} dtype {w2_scale.dtype}; "
            f"expected uint8 {expected_w2}"
        )
    if verify_sha256:
        for name, tensor in (
            ("w13_scale_ue8m0", w13_scale),
            ("w2_scale_ue8m0", w2_scale),
        ):
            expected_hash = metadata.get(f"sha256_{name}")
            if expected_hash is not None and tensor_sha256(tensor) != expected_hash:
                raise RuntimeError(f"TP4 source scale hash mismatch for {name}")
    return w13_scale, w2_scale


def merge_tp4_pair_to_tp2(
    tensors_a: Mapping[str, torch.Tensor],
    meta_a: Mapping[str, str],
    tensors_b: Mapping[str, torch.Tensor],
    meta_b: Mapping[str, str],
    layer: int,
    tp2_rank: int,
    *,
    verify_input_sha256: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Merge an adjacent TP4 sidecar pair into one lossless TP2 rank payload.

    ``tp2_rank=0`` merges TP4 ranks ``(0, 1)``; ``tp2_rank=1`` merges ``(2, 3)``.
    Raises ``RuntimeError`` on any schema, geometry, hash, or replication
    mismatch between the two source ranks.
    """

    tp2_rank = int(tp2_rank)
    layer = int(layer)
    if tp2_rank not in (0, 1):
        raise ValueError(f"tp2_rank must be 0 or 1; got {tp2_rank}")

    expected_rank_a = 2 * tp2_rank
    expected_rank_b = 2 * tp2_rank + 1
    for label, meta, expected_rank in (
        ("rank_a", meta_a, expected_rank_a),
        ("rank_b", meta_b, expected_rank_b),
    ):
        tp_text = meta.get("tp_size", meta.get("world_size"))
        if tp_text != "4":
            raise RuntimeError(
                f"TP4->TP2 merge requires TP4 source metadata for {label}; got {tp_text!r}"
            )
        if meta.get("layer") != str(layer):
            raise RuntimeError(
                f"TP4->TP2 merge layer mismatch for {label}: "
                f"expected {layer}, got {meta.get('layer')!r}"
            )
        if meta.get("rank") != str(expected_rank):
            raise RuntimeError(
                f"TP4->TP2 merge rank mismatch for {label}: "
                f"expected {expected_rank}, got {meta.get('rank')!r}"
            )

    for key in _SHARED_METADATA_KEYS:
        if key in meta_a or key in meta_b:
            if meta_a.get(key) != meta_b.get(key):
                raise RuntimeError(
                    f"TP4->TP2 merge metadata mismatch on {key!r}: "
                    f"{meta_a.get(key)!r} != {meta_b.get(key)!r}"
                )

    schema = meta_a.get("schema", "")
    per_expert = schema in PER_EXPERT_SCHEMAS
    if not per_expert and schema != P8_COUPLED_SCHEMA:
        raise RuntimeError(
            f"TP4->TP2 merge supports per-expert or full-coupled TP4 schemas; got {schema!r}"
        )

    for name in _REPLICATED_TENSORS:
        in_a = name in tensors_a
        in_b = name in tensors_b
        if in_a != in_b:
            raise RuntimeError(f"TP4->TP2 pair disagrees on presence of {name!r}")
        if not in_a:
            continue
        ta = tensors_a[name].detach().cpu().contiguous()
        tb = tensors_b[name].detach().cpu().contiguous()
        if ta.dtype != tb.dtype or ta.shape != tb.shape or not torch.equal(ta, tb):
            raise RuntimeError(f"replicated tensor {name!r} is not byte-identical across TP4 pair")
        if verify_input_sha256:
            exp_a = meta_a.get(f"sha256_{name}")
            if exp_a is not None and tensor_sha256(ta) != exp_a:
                raise RuntimeError(f"TP4 source hash mismatch for {name!r}")

    gate_up_suh = tensors_a["gate_up_suh_fp16"].detach().cpu().contiguous()
    down_svh = tensors_a["down_svh_fp16"].detach().cpu().contiguous()
    hidden = int(gate_up_suh.shape[0])
    if tuple(down_svh.shape) != (hidden,):
        raise RuntimeError(
            f"down_svh_fp16 shape {tuple(down_svh.shape)} disagrees with hidden={hidden}"
        )

    inter_a = tensors_a["intermediate_scales_fp16"].detach().cpu().contiguous()
    inter_b = tensors_b["intermediate_scales_fp16"].detach().cpu().contiguous()
    if (
        inter_a.dtype != torch.float16
        or inter_b.dtype != torch.float16
        or inter_a.ndim != 2
        or inter_a.shape != inter_b.shape
        or inter_a.shape[1] % 3 != 0
    ):
        raise RuntimeError(
            f"invalid intermediate_scales_fp16 pair shapes: "
            f"{tuple(inter_a.shape)} vs {tuple(inter_b.shape)}"
        )
    if verify_input_sha256:
        for meta, tensor in ((meta_a, inter_a), (meta_b, inter_b)):
            exp = meta.get("sha256_intermediate_scales_fp16")
            if exp is not None and tensor_sha256(tensor) != exp:
                raise RuntimeError("TP4 source hash mismatch for intermediate_scales_fp16")

    experts = int(inter_a.shape[0])
    local_tp4 = int(inter_a.shape[1]) // 3
    if local_tp4 % 32 != 0:
        raise RuntimeError(
            f"TP4 local intermediate {local_tp4} must be divisible by 32"
        )
    local_tp2 = 2 * local_tp4

    # intermediate_scales_fp16 stores [gate_svh(I), up_svh(I), down_suh(I)].
    # Reshaping [E, 3, local_tp4] and concatenating along dim 2 produces
    # [gate_a, gate_b, up_a, up_b, down_a, down_b] -> [E, 3 * local_tp2].
    merged_intermediate = (
        torch.cat(
            (
                inter_a.reshape(experts, 3, local_tp4),
                inter_b.reshape(experts, 3, local_tp4),
            ),
            dim=2,
        )
        .reshape(experts, 3 * local_tp2)
        .contiguous()
    )

    w13_sa, w2_sa = _expand_rank_scales(
        tensors_a,
        meta_a,
        experts=experts,
        hidden=hidden,
        local=local_tp4,
        verify_sha256=verify_input_sha256,
    )
    w13_sb, w2_sb = _expand_rank_scales(
        tensors_b,
        meta_b,
        experts=experts,
        hidden=hidden,
        local=local_tp4,
        verify_sha256=verify_input_sha256,
    )
    merged_w13_scale = (
        torch.cat(
            (
                w13_sa.reshape(experts, 2, local_tp4, hidden // 32),
                w13_sb.reshape(experts, 2, local_tp4, hidden // 32),
            ),
            dim=2,
        )
        .reshape(experts, 2 * local_tp2, hidden // 32)
        .contiguous()
    )
    merged_w2_scale = torch.cat((w2_sa, w2_sb), dim=2).contiguous()

    merged_tensors: dict[str, torch.Tensor] = {
        "gate_up_suh_fp16": gate_up_suh,
        "intermediate_scales_fp16": merged_intermediate,
        "down_svh_fp16": down_svh,
        "w13_scale_ue8m0": merged_w13_scale,
        "w2_scale_ue8m0": merged_w2_scale,
    }
    if "coupled_sign_draw_u8" in tensors_a:
        merged_tensors["coupled_sign_draw_u8"] = (
            tensors_a["coupled_sign_draw_u8"].detach().cpu().contiguous()
        )

    hidden_tiles = hidden // 16
    local_tiles_tp4 = local_tp4 // 16
    if per_expert:
        expert_rate_u8 = tensors_a["expert_rate_u8"].detach().cpu().contiguous()
        expert_slot_u16 = tensors_a["expert_slot_u16"].detach().cpu().contiguous()
        merged_tensors["expert_rate_u8"] = expert_rate_u8
        merged_tensors["expert_slot_u16"] = expert_slot_u16
        rate_set = normalize_rate_set(meta_a.get("rate_set", ""))
        for rate in rate_set:
            count = int((expert_rate_u8 == RATE_CODE[rate]).sum().item())
            w13_key = f"w13_trellis_{rate}"
            w2_key = f"w2_trellis_{rate}"
            if count == 0:
                if (
                    w13_key in tensors_a
                    or w13_key in tensors_b
                    or w2_key in tensors_a
                    or w2_key in tensors_b
                ):
                    raise RuntimeError(f"empty rate bank {rate!r} carries trellis tensors")
                continue
            words = 2 * RATE_TILE_U32[rate]
            expected_w13 = (2, count, hidden_tiles, local_tiles_tp4, words)
            expected_w2 = (count, local_tiles_tp4, hidden_tiles, words)
            w13_a = tensors_a[w13_key].detach().cpu().contiguous()
            w13_b = tensors_b[w13_key].detach().cpu().contiguous()
            w2_a = tensors_a[w2_key].detach().cpu().contiguous()
            w2_b = tensors_b[w2_key].detach().cpu().contiguous()
            for label, tensor, exp_shape in (
                (f"{w13_key}[a]", w13_a, expected_w13),
                (f"{w13_key}[b]", w13_b, expected_w13),
                (f"{w2_key}[a]", w2_a, expected_w2),
                (f"{w2_key}[b]", w2_b, expected_w2),
            ):
                if tensor.dtype != torch.int16 or tuple(tensor.shape) != exp_shape:
                    raise RuntimeError(
                        f"unexpected {label}: {tensor.dtype} {tuple(tensor.shape)}, "
                        f"expected int16 {exp_shape}"
                    )
            if verify_input_sha256:
                for key, ta, tb in ((w13_key, w13_a, w13_b), (w2_key, w2_a, w2_b)):
                    for meta, tensor in ((meta_a, ta), (meta_b, tb)):
                        exp_h = meta.get(f"sha256_{key}")
                        if exp_h is not None and tensor_sha256(tensor) != exp_h:
                            raise RuntimeError(f"TP4 source hash mismatch for {key!r}")
            merged_tensors[w13_key] = torch.cat((w13_a, w13_b), dim=3).contiguous()
            merged_tensors[w2_key] = torch.cat((w2_a, w2_b), dim=1).contiguous()
    else:
        for label, meta, expected_rank in (
            ("rank_a", meta_a, expected_rank_a),
            ("rank_b", meta_b, expected_rank_b),
        ):
            expected_atom = str(expected_rank * (local_tp4 // 32))
            if meta.get("local_atom_begin") != expected_atom:
                raise RuntimeError(
                    f"TP4->TP2 merge local_atom_begin mismatch for {label}: "
                    f"expected {expected_atom}, got {meta.get('local_atom_begin')!r}"
                )
        bits = int(meta_a["bits"])
        words = 16 * bits
        expected_w13 = (2, experts, hidden_tiles, local_tiles_tp4, words)
        expected_w2 = (experts, local_tiles_tp4, hidden_tiles, words)
        w13_a = tensors_a["w13_trellis"].detach().cpu().contiguous()
        w13_b = tensors_b["w13_trellis"].detach().cpu().contiguous()
        w2_a = tensors_a["w2_trellis"].detach().cpu().contiguous()
        w2_b = tensors_b["w2_trellis"].detach().cpu().contiguous()
        for label, tensor, exp_shape in (
            ("w13_trellis[a]", w13_a, expected_w13),
            ("w13_trellis[b]", w13_b, expected_w13),
            ("w2_trellis[a]", w2_a, expected_w2),
            ("w2_trellis[b]", w2_b, expected_w2),
        ):
            if tensor.dtype != torch.int16 or tuple(tensor.shape) != exp_shape:
                raise RuntimeError(
                    f"unexpected {label}: {tensor.dtype} {tuple(tensor.shape)}, "
                    f"expected int16 {exp_shape}"
                )
        if verify_input_sha256:
            for key, ta, tb in (
                ("w13_trellis", w13_a, w13_b),
                ("w2_trellis", w2_a, w2_b),
            ):
                for meta, tensor in ((meta_a, ta), (meta_b, tb)):
                    exp_h = meta.get(f"sha256_{key}")
                    if exp_h is not None and tensor_sha256(tensor) != exp_h:
                        raise RuntimeError(f"TP4 source hash mismatch for {key!r}")
        merged_tensors["w13_trellis"] = torch.cat((w13_a, w13_b), dim=3).contiguous()
        merged_tensors["w2_trellis"] = torch.cat((w2_a, w2_b), dim=1).contiguous()

    merged_meta: dict[str, str] = {}
    for key, value in meta_a.items():
        if key.startswith("sha256_") or key in ("csf_encoding",):
            continue
        merged_meta[key] = str(value)

    if schema == P8_COUPLED_SCHEMA:
        merged_meta["schema"] = P8_COUPLED_SCHEMA.replace("tp4", "tp2")
        merged_meta["world_size"] = "2"
        merged_meta["local_atom_begin"] = str(tp2_rank * (local_tp2 // 32))
        signs = rank_local_coupled_signs(
            intermediate=local_tp2, rank=tp2_rank, world_size=2
        )
        merged_meta["sha256_coupled_signs_fp16"] = tensor_sha256(signs)
        codec_names = (
            "w13_trellis",
            "w2_trellis",
            "w13_scale_ue8m0",
            "w2_scale_ue8m0",
        )
        logical_elements = 32 * (
            merged_w13_scale.numel() + merged_w2_scale.numel()
        )
        weight_bytes = sum(
            merged_tensors[n].numel() * merged_tensors[n].element_size()
            for n in codec_names
        )
        stored_meta_bytes = sum(
            tensor.numel() * tensor.element_size()
            for name, tensor in merged_tensors.items()
            if name not in codec_names
        )
        sign_bytes = signs.numel() * signs.element_size()
        if "runtime_regenerated_sign_bytes" in meta_a:
            merged_meta["runtime_regenerated_sign_bytes"] = str(sign_bytes)
        if "stored_metadata_bytes" in meta_a:
            merged_meta["stored_metadata_bytes"] = str(stored_meta_bytes)
        if "weight_payload_bpw" in meta_a:
            merged_meta["weight_payload_bpw"] = repr(
                8 * weight_bytes / logical_elements
            )
        if "metadata_bpw" in meta_a:
            merged_meta["metadata_bpw"] = format(
                8 * stored_meta_bytes / logical_elements, ".17g"
            )
        if "full_coupled_accounted_metadata_bpw" in meta_a:
            merged_meta["full_coupled_accounted_metadata_bpw"] = format(
                8 * (stored_meta_bytes + sign_bytes) / logical_elements, ".17g"
            )
        if "full_coupled_accounted_bpw" in meta_a:
            merged_meta["full_coupled_accounted_bpw"] = repr(
                8 * weight_bytes / logical_elements
                + 8 * (stored_meta_bytes + sign_bytes) / logical_elements
            )
    else:
        merged_meta["tp_size"] = "2"
        merged_meta["world_size"] = "2"
        merged_meta["scale_storage"] = "ue8m0"

    merged_meta["rank"] = str(tp2_rank)
    merged_meta["local_intermediate_size"] = str(local_tp2)
    if "weight_payload_bits" in meta_a:
        merged_meta["weight_payload_bits"] = str(int(meta_a["weight_payload_bits"]) * 2)

    for name, tensor in merged_tensors.items():
        merged_meta[f"sha256_{name}"] = tensor_sha256(tensor)

    return merged_tensors, merged_meta


merge_tp4_pair_tensors = merge_tp4_pair_to_tp2


def open_tp2_pair(
    sidecars: tuple[Path | str, Path | str],
    tp4_parent_sha256: tuple[str, str] | None = None,
    *,
    layer: int,
    rank: int,
    verify_input_sha256: bool = True,
):
    """Load and losslessly merge an adjacent TP4 sidecar pair into a ``P8TensorSource``."""

    from .p8_native_kernel import P8TensorSource

    if not isinstance(sidecars, (tuple, list)) or len(sidecars) != 2:
        raise ValueError("open_tp2_pair requires a (rank_a, rank_b) sidecar path pair")
    path_a, path_b = Path(sidecars[0]), Path(sidecars[1])
    if tp4_parent_sha256 is not None:
        if len(tp4_parent_sha256) != 2:
            raise ValueError("tp4_parent_sha256 must be a pair of hex digests")
        for path, expected in ((path_a, tp4_parent_sha256[0]), (path_b, tp4_parent_sha256[1])):
            actual = _file_sha256(path)
            if actual != expected:
                raise RuntimeError(
                    f"TP4 parent sidecar SHA-256 mismatch for {path}: "
                    f"expected {expected}, got {actual}"
                )

    with (
        safe_open(str(path_a), framework="pt", device="cpu") as src_a,
        safe_open(str(path_b), framework="pt", device="cpu") as src_b,
    ):
        meta_a = src_a.metadata() or {}
        meta_b = src_b.metadata() or {}
        tensors_a = {k: src_a.get_tensor(k) for k in src_a.keys()}
        tensors_b = {k: src_b.get_tensor(k) for k in src_b.keys()}

    merged_tensors, merged_meta = merge_tp4_pair_tensors(
        tensors_a,
        meta_a,
        tensors_b,
        meta_b,
        layer=layer,
        tp2_rank=rank,
        verify_input_sha256=verify_input_sha256,
    )
    return P8TensorSource(merged_tensors, merged_meta)


def merge_tp4_pair_to_safetensors(
    path_a: Path | str,
    path_b: Path | str,
    out_path: Path | str,
    *,
    layer: int,
    tp2_rank: int,
    verify_input_sha256: bool = True,
) -> dict[str, str]:
    """Merge an adjacent TP4 sidecar pair and write the TP2 sidecar safetensors file."""

    source = open_tp2_pair(
        (path_a, path_b),
        layer=layer,
        rank=tp2_rank,
        verify_input_sha256=verify_input_sha256,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with source as src:
        tensors = {k: src.get_tensor(k) for k in src.keys()}
        metadata = dict(src.metadata() or {})
    save_file(tensors, str(out), metadata=metadata)
    return metadata
