"""CPU SM120 PTX verification for safe consumer PDL on route_topk."""

from __future__ import annotations

import re

import pytest
import triton
from triton.backends.compiler import GPUTarget

from b12x.moe._shared import routing


def _compile_route_topk_sm120(
    *,
    score_func: str,
    block_e: int = 512,
    top_k: int = 6,
    topk_block: int = 8,
    renormalize: bool = True,
    has_bias: bool = True,
    has_image_bias: bool = False,
    has_valid_tokens: bool = True,
    logits_dtype: str = "*fp32",
    use_pdl: bool = True,
    consume_pdl: bool = False,
):
    src = triton.compiler.ASTSource(
        fn=routing._route_topk_triton_kernel,
        signature={
            "logits_ptr": logits_dtype,
            "topk_logits_ptr": "*fp32",
            "topk_ids_ptr": "*i32",
            "topk_weights_ptr": "*fp32",
            "correction_bias_ptr": "*fp32",
            "image_correction_bias_ptr": "*fp32",
            "image_mask_ptr": "*i1" if has_image_bias else "*fp32",
            "logits_row_stride": "i64",
            "topk_row_stride": "i64",
            "ids_row_stride": "i64",
            "weights_row_stride": "i64",
            "correction_bias_stride": "i64",
            "image_correction_bias_stride": "i64",
            "image_mask_stride": "i64",
            "routed_scaling_factor": "fp32",
            "num_experts": "i32",
            "num_valid_tokens_ptr": "*i32",
        },
        constexprs={
            "BLOCK_E": block_e,
            "TOP_K": top_k,
            "TOPK_BLOCK": topk_block,
            "RENORMALIZE": renormalize,
            "SCORE_FUNC": score_func,
            "HAS_CORRECTION_BIAS": has_bias,
            "HAS_IMAGE_BIAS": has_image_bias,
            "HAS_VALID_TOKENS": has_valid_tokens,
            "USE_PDL": use_pdl,
            "CONSUME_PDL": consume_pdl,
        },
    )
    return triton.compile(
        src,
        target=GPUTarget("cuda", 120, 32),
        options={
            "num_warps": 4 if block_e <= 512 else 8,
            "launch_pdl": consume_pdl,
        },
    )


@pytest.mark.parametrize(
    "score_func,block_e,top_k,topk_block,has_bias,has_image_bias,renormalize,has_valid_tokens,logits_dtype,use_pdl,consume_pdl",
    [
        ("sqrtsoftplus", 512, 6, 8, True, False, True, True, "*fp32", True, True),
        ("sqrtsoftplus", 512, 6, 8, True, False, True, False, "*bf16", True, True),
        ("sqrtsoftplus", 512, 6, 8, True, False, True, True, "*fp16", True, True),
        ("sqrtsoftplus", 512, 6, 8, True, False, True, True, "*fp32", True, False),
        ("sqrtsoftplus", 512, 6, 8, True, False, True, True, "*fp32", False, False),
        ("sqrtsoftplus", 512, 6, 8, True, True, True, True, "*fp32", True, True),
        ("sqrtsoftplus", 128, 3, 4, True, False, True, True, "*fp32", True, True),
        ("sigmoid", 512, 8, 8, True, False, True, False, "*bf16", True, True),
        ("sigmoid", 1024, 8, 8, True, False, True, True, "*fp32", True, True),
        ("sigmoid", 512, 16, 16, True, False, True, True, "*fp16", True, True),
        ("sigmoid", 512, 22, 32, True, False, True, True, "*bf16", True, True),
        ("softmax", 512, 6, 8, True, False, True, True, "*fp32", True, True),
        ("softmax", 512, 6, 8, False, False, True, True, "*fp32", True, False),
    ],
)
def test_route_topk_consumer_pdl_sm120_ptx_ordering_cpu(
    score_func: str,
    block_e: int,
    top_k: int,
    topk_block: int,
    has_bias: bool,
    has_image_bias: bool,
    renormalize: bool,
    has_valid_tokens: bool,
    logits_dtype: str,
    use_pdl: bool,
    consume_pdl: bool,
) -> None:
    """When CONSUME_PDL=True on SM120, griddepcontrol.wait must precede every branch,
    global load, global store, and griddepcontrol.launch_dependents."""
    compiled = _compile_route_topk_sm120(
        score_func=score_func,
        block_e=block_e,
        top_k=top_k,
        topk_block=topk_block,
        has_bias=has_bias,
        has_image_bias=has_image_bias,
        renormalize=renormalize,
        has_valid_tokens=has_valid_tokens,
        logits_dtype=logits_dtype,
        use_pdl=use_pdl,
        consume_pdl=consume_pdl,
    )
    ptx = compiled.asm["ptx"]
    assert compiled.metadata.launch_pdl is consume_pdl
    assert ("griddepcontrol.wait" in ptx) is consume_pdl
    assert ("griddepcontrol.launch_dependents" in ptx) is use_pdl
    if consume_pdl:
        routing._verify_compiled_route_topk_pdl_launcher(compiled)
        wait_pos = ptx.find("griddepcontrol.wait")
        first_ld = ptx.find("ld.global")
        first_st = ptx.find("st.global")
        assert 0 < wait_pos < first_ld
        assert 0 < wait_pos < first_st
        assert not re.search(r"\bbra(?:\.uni)?\b", ptx[:wait_pos])
        if use_pdl:
            assert wait_pos < ptx.find("griddepcontrol.launch_dependents")
