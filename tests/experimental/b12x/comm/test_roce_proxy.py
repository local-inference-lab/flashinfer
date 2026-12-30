"""Transport configuration must preserve the fabric's DSCP/ECN marking."""

import pytest

from b12x.comm.roce._proxy import _traffic_class


@pytest.mark.parametrize(
    "override,nccl,expected",
    [
        (None, None, 0),
        (None, "106", 106),
        ("194", "106", 194),
        ("0", "106", 0),
        ("0x6a", None, 106),
        ("255", None, 255),
    ],
)
def test_traffic_class_precedence(monkeypatch, override, nccl, expected):
    for name, value in (("B12X_ROCE_TRAFFIC_CLASS", override), ("NCCL_IB_TC", nccl)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert _traffic_class() == expected


@pytest.mark.parametrize("name", ["B12X_ROCE_TRAFFIC_CLASS", "NCCL_IB_TC"])
@pytest.mark.parametrize("value", ["", "-1", "256", "106x", "1.5"])
def test_invalid_traffic_class_rejected(monkeypatch, name, value):
    monkeypatch.delenv("B12X_ROCE_TRAFFIC_CLASS", raising=False)
    monkeypatch.setenv("NCCL_IB_TC", "106")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        _traffic_class()


def test_route_table_matches_native_peer_rail_pair_order():
    from b12x.comm.roce._proxy import Proxy

    class Native:
        def roce_blob_bytes(self):
            return 4

        def roce_connect(self, ctx, blobs, size, table, rails):
            assert ctx == 123
            assert blobs.raw == b"aaaabbbbcccc"
            assert size == 12 and rails == 2
            assert list(table) == [0, 0, 0, 0, 0, 1, 2, 3, 1, 0, 3, 2]
            return 0

    proxy = Proxy.__new__(Proxy)
    proxy._ctx = 123
    proxy._lib = Native()
    proxy.world_size, proxy.rank = 3, 0
    try:
        proxy.connect(
            [b"aaaa", b"bbbb", b"cccc"], [[], [(0, 1), (2, 3)], [(1, 0), (3, 2)]]
        )
        with pytest.raises(RuntimeError, match="rails"):
            proxy.connect([b"aaaa", b"bbbb", b"cccc"], [[], [(0, 1)], [(1, 0), (3, 2)]])
    finally:
        proxy._ctx = None


def test_ring_route_table_leaves_non_neighbors_unconnected():
    from b12x.comm.roce._proxy import Proxy

    class Native:
        def roce_blob_bytes(self):
            return 4

        def roce_connect(self, ctx, blobs, size, table, rails):
            assert ctx == 123 and size == 16 and rails == 2
            assert list(table) == [0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 1, 0, 3, 2]
            return 0

    proxy = Proxy.__new__(Proxy)
    proxy._ctx, proxy._lib = 123, Native()
    proxy.world_size, proxy.rank, proxy.ring = 4, 0, True
    blobs = [b"aaaa", b"bbbb", b"cccc", b"dddd"]
    routes = [[], [(0, 1), (2, 3)], [], [(1, 0), (3, 2)]]
    try:
        proxy.connect(blobs, routes)
        routes[2] = [(0, 0), (1, 1)]
        with pytest.raises(RuntimeError, match="non-neighbors"):
            proxy.connect(blobs, routes)
    finally:
        proxy._ctx = None


def test_layout_places_two_shot_area_after_control():
    """The two-shot area follows the control record; without one the region is unchanged."""
    from b12x.comm.roce._proxy import Layout, load

    try:
        load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    plain = Layout(4, 2 << 20)
    assert plain.pipe_bytes == 0 and plain.total_bytes == plain.pipe_send_off
    piped = Layout(4, 2 << 20, 64 << 20)
    assert piped.ctrl_off == plain.ctrl_off
    assert piped.pipe_send_off == piped.ctrl_off + 8192
    assert piped.pipe_recv_off == piped.pipe_send_off + (64 << 20)
    assert piped.shard_cap == 16 << 20
    assert piped.pipe_flag_off == piped.pipe_recv_off + 4 * 2 * piped.shard_cap
    flags = 2 * 4 * piped.max_chunks * 2 * piped.flag_stride
    assert piped.total_bytes == piped.pipe_flag_off + flags
    # Uneven shards round up to whole pages.
    assert Layout(3, 2 << 20, 4096 * 5).shard_cap == 8192
    with pytest.raises(ValueError):
        Layout(4, 2 << 20, 1000)


def test_layout_places_variable_length_area_after_two_shot():
    """Two receive rows per rank and slot, then per-slot chunk flags; without one, nothing changes."""
    from b12x.comm.roce._proxy import ABI_VERSION, Layout, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    assert lib.roce_abi_version() == ABI_VERSION == 15
    piped = Layout(4, 2 << 20, 64 << 20)
    assert piped.varlen_bytes == 0
    assert piped.varlen_recv_off == piped.varlen_flag_off == piped.total_bytes
    varlen = Layout(4, 2 << 20, 64 << 20, 8 << 20)
    assert varlen.pipe_flag_off == piped.pipe_flag_off
    assert varlen.varlen_recv_off == piped.total_bytes
    assert varlen.varlen_flag_off == varlen.varlen_recv_off + 2 * 4 * (8 << 20)
    flags = 2 * 4 * varlen.varlen_max_chunks * 2 * varlen.flag_stride
    assert varlen.total_bytes == varlen.varlen_flag_off + flags
    # Without a two-shot area the variable-length one follows the control record.
    alone = Layout(2, 4096, 0, 4096)
    assert alone.varlen_recv_off == alone.pipe_send_off == alone.ctrl_off + 8192
    for bad in (1000, (1 << 32) + 4096):
        with pytest.raises(ValueError):
            Layout(4, 2 << 20, 0, bad)


def test_roce_create_with_gids_validates_inputs():
    """``roce_create_with_gids`` rejects NULL or out-of-range GID indices before opening HCAs."""
    import ctypes

    from b12x.comm.roce._proxy import Layout, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))
    layout = Layout(2, 4096)
    names = (ctypes.c_char_p * 2)(b"roce0", b"roce1")
    err = ctypes.create_string_buffer(512)

    ctx = lib.roce_create_with_gids(
        2, 0, names, 2, None, 0, 1, None, layout.total_bytes, 4096, 0, 0, err, len(err)
    )
    assert not ctx
    assert b"invalid roce runtime geometry" in err.value

    for bad in (-1, 256):
        gids = (ctypes.c_int * 2)(3, bad)
        ctx = lib.roce_create_with_gids(
            2,
            0,
            names,
            2,
            gids,
            0,
            1,
            None,
            layout.total_bytes,
            4096,
            0,
            0,
            err,
            len(err),
        )
        assert not ctx
        assert f"invalid roce gid index {bad} for HCA 1".encode() in err.value

        # The uniform ``roce_create`` wrapper delegates to ``roce_create_with_gids``.
        ctx = lib.roce_create(
            2,
            0,
            names,
            2,
            bad,
            0,
            1,
            None,
            layout.total_bytes,
            4096,
            0,
            0,
            err,
            len(err),
        )
        assert not ctx
        assert f"invalid roce gid index {bad} for HCA 0".encode() in err.value


def test_proxy_rejects_mismatched_gid_index_sequence():
    from b12x.comm.roce._proxy import Proxy

    with pytest.raises(ValueError, match="gid_index has 1 entries for 2 HCAs"):
        Proxy(
            world_size=2,
            rank=0,
            hca_names=("roce0", "roce1"),
            gid_index=(3,),
            region_ptr=0,
            region_bytes=4096,
            slot_bytes=4096,
        )


def test_ring_bidir_opcodes_credits_bounds_and_fault_guards(tmp_path):
    """Real C proxy checks: ABI 15, full 10x10 credits, W=3..16 bounds, arrival, and guards."""
    import shutil
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _ring_scatter_gather_cute as rsg
    from b12x.comm.roce._proxy import ABI_VERSION

    assert ABI_VERSION == 15
    assert rsg.KIND_RING_RS == 7
    assert rsg.KIND_RING_AG == 8
    assert rsg.KIND_RING_RSAG == 9

    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("RoCE proxy C checks require a C compiler")
    proxy_src = Path(rsg.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_ring_bidir.c"
    binary = tmp_path / "check_ring_bidir"
    harness.write_text(
        r"""
#include ROCE_PROXY_SOURCE
#include <assert.h>

static int empty_cq(struct ibv_cq* cq, int count, struct ibv_wc* completions) {
  (void)cq;
  (void)count;
  (void)completions;
  return 0;
}

static unsigned rejected_mailbox_posts;
static int count_mailbox_post(struct ibv_qp* qp, struct ibv_send_wr* wr,
                              struct ibv_send_wr** bad) {
  (void)qp;
  (void)wr;
  (void)bad;
  rejected_mailbox_posts++;
  return 0;
}

static unsigned credit_posts;
static int record_credit_post(struct ibv_qp* qp, struct ibv_send_wr* wr,
                               struct ibv_send_wr** bad) {
  (void)qp;
  (void)wr;
  (void)bad;
  credit_posts++;
  return 0;
}

static void check_relayed_credit_rail(void) {
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t ctx = {0};
  ctx.region = control;
  ctx.world = 4;
  ctx.rank = 0;
  ctx.n_rail = 2;
  ctx.n_lane = 1;
  ctx.ring = calloc(1, ring_bytes(ctx.world));
  assert(ctx.ring != NULL);
  struct ibv_context verbs = {0};
  verbs.ops.post_send = record_credit_post;
  struct ibv_qp qp = {.context = &verbs};
  struct ibv_mr mr = {0};
  ctx.hca[0].mr = &mr;
  ctx.ring_mr[0] = &mr;
  ctx.hca[0].qp[1][0] = &qp;
  ctx.hca[0].qp[3][0] = &qp;
  const uint64_t seq = (UINT64_C(1) << 32) | 5u;
  const uint64_t credit_off = ctx.ctrl_off + CTRL_CREDIT + 8ull * ctx.rank;
  assert(ring_relayed(&ctx, 2));
  assert(post_credits(&ctx, seq) == 0);
  assert(credit_posts == 3);
  assert(ctx.ring_serial[0] == 1);
  assert(ctx.ring_serial[1] == 0);
  const ring_descriptor_t* d = ring_outgoing(&ctx, 0, 0, 0);
  assert(d->target == 2 && d->nbytes == 0);
  assert(d->flag_offset == credit_off && d->flag_value == seq);
  free(ctx.ring);
}

static void check_u64_credits_and_release(void) {
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t ctx = {0};
  ctx.region = control;
  ctx.world = 4;
  ctx.n_lane = 1;
  ctx.pipe_bytes = 4096;
  const uint64_t seq = (UINT64_C(1) << 32) | 1u;
  volatile uint64_t* rail0 = ctrl_u64(control, CTRL_CREDIT);
  volatile uint64_t* rail1 = ctrl_u64(control, CTRL_CREDIT + ROCE_FLAG_STRIDE);
  const uint32_t credits[] = {CREDIT_RS, CREDIT_AG};
  for (size_t i = 0; i < sizeof(credits) / sizeof(credits[0]); i++) {
    uint32_t credit = credits[i];
    uint32_t phase = credit == CREDIT_RS ? PIPE_PHASE_RS : PIPE_PHASE_AG;
    *ctrl_u64(control, CTRL_READY_RS) = seq;
    *ctrl_u64(control, CTRL_READY_AG) = seq;
    for (int peer = 1; peer < ctx.world; peer++) {
      rail0[peer] = UINT64_C(0xFFFFFFFF);
      rail1[peer] = seq;
    }
    // Only rail 0 releases either hazardous phase; rail 1 must not alias it.
    assert(!credits_arrived(&ctx, seq));
    atomic_init(&ctx.running, 0);
    uint64_t posted = ctx.ops_posted;
    assert(run_pipe_op(&ctx, seq, 4096, 64, 1, phase, credit) == -1);
    assert(ctx.ops_posted == posted);
    rail0[1] = seq;
    rail0[2] = seq + 1;
    assert(!credits_arrived(&ctx, seq));
    rail0[3] = seq;
    for (int peer = 1; peer < ctx.world; peer++) rail1[peer] = UINT64_C(0xFFFFFFFF);
    assert(credits_arrived(&ctx, seq));
    assert(run_pipe_op(&ctx, seq, 4096, 64, 1, phase, credit) == 0);
    assert(ctx.ops_posted == posted + 1);
    assert(*ctrl_u64(control, CTRL_PIPE_DONE) == seq);
  }

  // A pending write keeps pipe_send owned until the full-width error is reported.
  struct ibv_context verbs = {0};
  verbs.ops.poll_cq = empty_cq;
  struct ibv_cq cq = {.context = &verbs};
  ctx.n_hca = 1;
  ctx.n_lane = 1;
  ctx.hca[0].cq = &cq;
  ctx.hca[0].outstanding[1][0] = 1;
  const uint64_t failed = (UINT64_C(1) << 32) | 5u;
  *ctrl_u64(control, CTRL_ERROR) = failed;
  *ctrl_u64(control, CTRL_PIPE_DONE) = 0;
  char expected[256];
  snprintf(expected, sizeof(expected),
           "ring_bidir op %" PRIu64 " abandoned: kernel timed out at seq %" PRIu64,
           seq, failed);
  assert(pipe_op_release(&ctx, seq, "ring_bidir") == -1);
  assert(strcmp(ctx.err, expected) == 0);
  assert(*ctrl_u64(control, CTRL_PIPE_DONE) == 0);
}

static void check_ring_flag_bounds(void) {
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t ctx = {0};
  ctx.region = control;
  ctx.region_bytes = sizeof(control);
  ctx.world = 4;
  ctx.rank = 1;
  ctx.ring = calloc(1, ring_bytes(ctx.world));
  assert(ctx.ring != NULL);
  struct ibv_context verbs = {0};
  verbs.ops.post_send = count_mailbox_post;
  struct ibv_qp qp = {.context = &verbs};
  struct ibv_mr mr = {0};
  ctx.hca[0].qp[2][0] = &qp;
  ctx.ring_mr[0] = &mr;
  ring_descriptor_t* d = &ring_inbox(&ctx, 0, 0, 0)->descriptor;
  *d = (ring_descriptor_t){.serial = 1, .target = 2, .previous = 0,
                          .flag_offset = ctx.region_bytes - 4,
                          .flag_value = (UINT64_C(1) << 32) | 5u};
  assert(ring_service_slot(&ctx, 0, 0, 0) == -1);
  assert(strstr(ctx.err, "invalid ring mailbox") != NULL);
  d->flag_offset = ctx.region_bytes - 8;
  d->flag_value = (uint64_t)INT64_MAX + 1;
  assert(ring_service_slot(&ctx, 0, 0, 0) == -1);
  assert(strstr(ctx.err, "invalid ring mailbox") != NULL);
  assert(rejected_mailbox_posts == 0);
  assert(ctx.ring_pending[0][0][0] == 0);
  assert(ctx.hca[0].outstanding[2][0] == 0);
  assert(ctx.hca[0].bytes_posted == 0);
  free(ctx.ring);
}

static void check_unknown_kind(uint32_t kind) {
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t ctx = {0};
  ctx.world = 4;
  ctx.rank = 0;
  ctx.region = (uint8_t*)control;
  ctx.last_seq = 0;
  *ctrl_u64(control, CTRL_SEQ) = 1;
  ctrl_u32(control, CTRL_SLOT_KIND)[1] = kind;
  atomic_init(&ctx.running, 1);
  atomic_init(&ctx.failed, 0);
  proxy_main(&ctx);
  assert(roce_failed(&ctx));
  assert(strstr(roce_error(&ctx), "unknown op kind") != NULL);
}

int main(void) {
  assert(ROCE_ABI_VERSION == 15);
  check_relayed_credit_rail();
  check_u64_credits_and_release();
  check_ring_flag_bounds();
  assert(RING_WINDOW == 16);
  assert(sizeof(roce_blob_t) == 1176);
  assert(ROCE_RESERVE_OPS < ROCE_RELAY_OPS);
  assert(ROCE_RELAY_OPS * 3u + ROCE_MAX_PEERS * RING_WINDOW <= ROCE_SEND_DEPTH);
  assert(RING2_MAX_OUTSTANDING * RING2_SIGNAL_STRIDE * 2u + (RING2_SIGNAL_STRIDE - 1u) * 2u +
             ROCE_RELAY_OPS * 3u + 4u * RING_WINDOW <=
         ROCE_SEND_DEPTH);
  // 1-hop ring ops distribute at most ROCE_MAX_CHUNKS ops across ROCE_MAX_LANES per phase
  // (up to 32 ops/lane for fused RS+AG), well under ROCE_RESERVE_OPS on default 4-lane QPs.
  assert(2u * (ROCE_MAX_CHUNKS / ROCE_MAX_LANES) < ROCE_RESERVE_OPS);
  assert(KIND_ONESHOT == 0);
  assert(KIND_TWOSHOT == 1);
  assert(KIND_VARLEN == 2);
  assert(KIND_REDUCE_SCATTER == 3);
  assert(KIND_GATHER_SHARDS == 4);
  assert(KIND_RING2_STEP1 == 5u);
  assert(KIND_RING2_STEP2 == 6u);
  assert(KIND_RING_RS == 7);
  assert(KIND_RING_AG == 8);
  assert(KIND_RING_RSAG == 9);

  // kind_phases() and kind_1hop() cover all valid opcodes and reject unknown kind 10.
  assert(kind_phases(KIND_ONESHOT) == 0u);
  assert(kind_phases(KIND_TWOSHOT) == (PIPE_PHASE_RS | PIPE_PHASE_AG));
  assert(kind_phases(KIND_VARLEN) == 0u);
  assert(kind_phases(KIND_REDUCE_SCATTER) == PIPE_PHASE_RS);
  assert(kind_phases(KIND_GATHER_SHARDS) == PIPE_PHASE_AG);
  assert(kind_phases(KIND_RING2_STEP1) == 0u);
  assert(kind_phases(KIND_RING2_STEP2) == 0u);
  assert(kind_phases(KIND_RING_RS) == PIPE_PHASE_RS);
  assert(kind_phases(KIND_RING_AG) == PIPE_PHASE_AG);
  assert(kind_phases(KIND_RING_RSAG) == (PIPE_PHASE_RS | PIPE_PHASE_AG));
  assert(kind_phases(10u) == 0u);
  for (uint32_t k = 0; k <= 10u; k++) {
    assert(kind_1hop(k) == (k >= KIND_RING_RS && k <= KIND_RING_RSAG));
  }
  check_unknown_kind(10u);

  // Full 10x10 credit_phases(prev, kind) truth table across opcodes 0..9.
  const uint32_t R = CREDIT_RS;
  const uint32_t A = CREDIT_AG;
  const uint32_t expect_credit[10][10] = {
      /* 0 ONESHOT       */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 1 TWOSHOT       */ {0, 0, 0, 0, A, 0, 0, R, A, R},
      /* 2 VARLEN        */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 3 REDUCE_SCATTER*/ {0, R, 0, R, 0, 0, 0, R, A, R},
      /* 4 GATHER_SHARDS */ {0, 0, 0, 0, A, 0, 0, R, A, R},
      /* 5 RING2_STEP1   */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 6 RING2_STEP2   */ {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      /* 7 RING_RS       */ {0, R, 0, R, A, 0, 0, R, 0, R},
      /* 8 RING_AG       */ {0, R, 0, R, A, 0, 0, 0, A, 0},
      /* 9 RING_RSAG     */ {0, R, 0, R, A, 0, 0, 0, A, 0},
  };
  for (uint32_t p = 0; p < 10u; p++) {
    for (uint32_t k = 0; k < 10u; k++) {
      assert(credit_phases(p, k) == expect_credit[p][k]);
    }
  }
  // Explicit spot checks on key same-family, cross-family, and ring2 transitions.
  assert(credit_phases(KIND_RING_RS, KIND_RING_RS) == CREDIT_RS);
  assert(credit_phases(KIND_RING_RS, KIND_RING_RSAG) == CREDIT_RS);
  assert(credit_phases(KIND_RING_AG, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_AG) == CREDIT_AG);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_RSAG) == 0u);
  assert(credit_phases(KIND_RING_RSAG, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING_RSAG) == 0u);
  assert(credit_phases(KIND_RING2_STEP1, KIND_RING_RS) == 0u);
  assert(credit_phases(KIND_RING2_STEP2, KIND_RING_RSAG) == 0u);
  assert(credit_phases(KIND_RING_RS, KIND_RING2_STEP1) == 0u);
  assert(credit_phases(KIND_RING_AG, KIND_RING2_STEP2) == 0u);

  // ring_dir_shard_bounds() contiguous, non-overlapping coverage across W = 3..16,
  // including odd W, non-divisible pack counts, and degenerate nbytes == 16 (total == 1).
  for (int W = 3; W <= 16; W++) {
    roce_ctx_t ctx = {0};
    ctx.world = W;
    uint32_t totals[] = {1u, (uint32_t)W, (uint32_t)(2 * W * 3 + 5), (uint32_t)(2 * W * 17)};
    for (size_t ti = 0; ti < sizeof(totals) / sizeof(totals[0]); ti++) {
      uint32_t total = totals[ti];
      uint32_t half_p = total / 2u;
      for (int dir = 0; dir < 2; dir++) {
        uint32_t expect = dir == 0 ? 0u : half_p;
        for (int sh = 0; sh < W; sh++) {
          uint32_t first = 0, end = 0;
          ring_dir_shard_bounds(&ctx, dir, sh, total, &first, &end);
          assert(first == expect);
          assert(end >= first);
          if (total == 1u && dir == 0) {
            assert(first == 0u && end == 0u);
          }
          if (total == (uint32_t)(2 * W * 17)) {
            assert(end - first == 17u);
          }
          expect = end;
        }
        assert(expect == (dir == 0 ? half_p : total));
      }
    }
  }

  // pipe_chunk_arrived() checks all rails for ring AG rows (world + dir).
  {
    const size_t flag_bytes = (size_t)(2 * 4 * ROCE_MAX_CHUNKS * 2) * ROCE_FLAG_STRIDE;
    uint8_t* flags = (uint8_t*)calloc(1, flag_bytes);
    assert(flags != NULL);
    roce_ctx_t fctx = {0};
    fctx.region = flags;
    fctx.world = 4;
    fctx.n_rail = 2;
    fctx.pipe_flag_off = 0;
    uint32_t slot_idx = 5u;
    int dir = 1;
    uint64_t base = (((uint64_t)fctx.world + (uint64_t)dir) * ROCE_MAX_CHUNKS + slot_idx) *
                    (uint64_t)fctx.n_rail * ROCE_FLAG_STRIDE;
    assert(pipe_chunk_arrived(&fctx, 42u, dir, slot_idx) == 0);
    *(uint64_t*)(flags + base) = 42u;
    assert(pipe_chunk_arrived(&fctx, 42u, dir, slot_idx) == 0);
    *(uint64_t*)(flags + base + ROCE_FLAG_STRIDE) = 42u;
    assert(pipe_chunk_arrived(&fctx, 42u, dir, slot_idx) == 1);
    *(uint64_t*)(flags + base) = UINT64_C(0xFFFFFFFF);
    *(uint64_t*)(flags + base + ROCE_FLAG_STRIDE) = UINT64_C(0xFFFFFFFF);
    assert(pipe_chunk_arrived(&fctx, UINT64_C(1) << 32, dir, slot_idx) == 0);
    const uint64_t seq = (UINT64_C(1) << 32) | 5u;
    // Matching low words cannot stand in for the full 64-bit generation.
    *(uint64_t*)(flags + base) = 5u;
    *(uint64_t*)(flags + base + ROCE_FLAG_STRIDE) = 5u;
    assert(pipe_chunk_arrived(&fctx, seq, dir, slot_idx) == 0);
    *(uint64_t*)(flags + base) = seq;
    assert(pipe_chunk_arrived(&fctx, seq, dir, slot_idx) == 0);
    *(uint64_t*)(flags + base + ROCE_FLAG_STRIDE) = seq;
    assert(pipe_chunk_arrived(&fctx, seq, dir, slot_idx) == 1);
    free(flags);
  }

  // run_ring_bidir_op() negative bounds and abort guards.
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  uint8_t dummy_ring = 1;
  roce_ctx_t ctx = {0};
  ctx.region = (uint8_t*)control;
  ctx.world = 4;
  ctx.rank = 0;
  ctx.pipe_bytes = 64u << 20;
  ctx.shard_cap = 16u << 20;
  atomic_init(&ctx.running, 1);

  // ring == NULL rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);

  // ring_open rejected.
  ctx.ring = &dummy_ring;
  ctx.ring_open = 1;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);
  ctx.ring_open = 0;

  // world < 3 rejected.
  ctx.world = 2;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);
  ctx.world = 4;

  // Zero, misaligned, and over-capacity nbytes rejected.
  assert(run_ring_bidir_op(&ctx, 1, 0, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(run_ring_bidir_op(&ctx, 1, 24, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(run_ring_bidir_op(&ctx, 1, (64u << 20) + 16u, 32, 1, PIPE_PHASE_RS, 0) == -1);

  // (W - 1) * chunks > ROCE_MAX_CHUNKS rejected.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 22, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "invalid ring_bidir") != NULL);

  // Zero chunks / chunk_packs and insufficient chunk coverage rejected cleanly.
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 0, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);
  assert(run_ring_bidir_op(&ctx, 1, 4096, 0, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);
  assert(run_ring_bidir_op(&ctx, 1, 4096, 4, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "chunk coverage") != NULL);

  // Half-shard capacity overflow rejected with dedicated message when coverage passes.
  ctx.shard_cap = 256;
  assert(run_ring_bidir_op(&ctx, 1, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "half-shard") != NULL);
  assert(strstr(ctx.err, "half_cap") != NULL);
  assert(strstr(ctx.err, "chunk coverage") == NULL);
  ctx.shard_cap = 16u << 20;

  // CTRL_ERROR abort inside run_ring_bidir_op() idle poll.
  *ctrl_u64(control, CTRL_ERROR) = 7u;
  atomic_store(&ctx.running, 1);
  assert(run_ring_bidir_op(&ctx, 3, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "kernel timed out at seq 7") != NULL);
  const uint64_t seq = (UINT64_C(1) << 32) | 1u;
  const uint64_t failed = (UINT64_C(1) << 32) | 5u;
  *ctrl_u64(control, CTRL_ERROR) = failed;
  assert(run_ring_bidir_op(&ctx, seq, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  char expected[256];
  snprintf(expected, sizeof(expected),
           "ring_bidir op %" PRIu64 " abandoned: kernel timed out at seq %" PRIu64,
           seq, failed);
  assert(strcmp(ctx.err, expected) == 0);
  *ctrl_u64(control, CTRL_ERROR) = 0u;

  // c->running == 0 abort inside run_ring_bidir_op() idle poll.
  atomic_store(&ctx.running, 0);
  assert(run_ring_bidir_op(&ctx, 4, 4096, 32, 1, PIPE_PHASE_RS, 0) == -1);
  assert(strstr(ctx.err, "stopped inside ring_bidir op 4") != NULL);

  // Shared pipe_op_release() publishes CTRL_PIPE_DONE when drained.
  atomic_store(&ctx.running, 1);
  ctx.ops_posted = 0;
  ctx.n_hca = 0;
  *ctrl_u64(control, CTRL_PIPE_DONE) = 0u;
  assert(pipe_op_release(&ctx, 9u, "ring_bidir") == 0);
  assert(ctx.ops_posted == 1u);
  assert(*ctrl_u64(control, CTRL_PIPE_DONE) == 9u);

  // rail_stripe_packs preserves pack total across rails.
  assert(rail_stripe_packs(7u, 0, 1) == 7u);
  assert(rail_stripe_packs(7u, 0, 2) == 4u);
  assert(rail_stripe_packs(7u, 1, 2) == 3u);
  assert(rail_stripe_packs(0u, 0, 2) == 0u);

  // roce_set_hairpin_peers validation and order-independent ring mutual exclusion.
  assert(roce_set_hairpin_peers(NULL, NULL, 0) == -1);
  roce_ctx_t hp;
  memset(&hp, 0, sizeof(hp));
  hp.world = 4;
  hp.rank = 0;
  hp.n_hca = 2;
  hp.n_rail = 2;
  hp.n_lane = 4;

  hp.started = 1;
  uint8_t mask4[4] = {1, 0, 1, 0};
  assert(roce_set_hairpin_peers(&hp, mask4, 4) == -1);
  assert(strstr(hp.err, "non-ring transport before start") != NULL);
  hp.started = 0;

  hp.ring = (uint8_t*)0x1;
  assert(roce_set_hairpin_peers(&hp, mask4, 4) == -1);
  assert(strstr(hp.err, "non-ring transport before start") != NULL);
  hp.ring = NULL;

  assert(roce_set_hairpin_peers(&hp, NULL, 4) == -1);
  assert(strstr(hp.err, "non-null") != NULL);

  assert(roce_set_hairpin_peers(&hp, mask4, 3) == -1);
  assert(strstr(hp.err, "requires 4 entries, got 3") != NULL);

  // Masks out self (rank 0) and enables pacing for peer 2.
  assert(roce_set_hairpin_peers(&hp, mask4, 4) == 0);
  assert(hp.hairpin_pacing == 1);
  assert(hp.hairpin_peer[0] == 0);
  assert(hp.hairpin_peer[1] == 0);
  assert(hp.hairpin_peer[2] == 1);
  assert(hp.hairpin_peer[3] == 0);

  // Reverse call order: roce_enable_ring rejects when hairpin_pacing is enabled.
  assert(roce_enable_ring(&hp) == -1);
  assert(strstr(hp.err, "without hairpin pacing") != NULL);

  // Clearing mask disables pacing.
  uint8_t zero4[4] = {1, 0, 0, 0};
  assert(roce_set_hairpin_peers(&hp, zero4, 4) == 0);
  assert(hp.hairpin_pacing == 0);

  // hairpin_hca_outstanding sums across multiple multi-hop peers and lanes on one HCA,
  // ignoring 1-hop non-hairpin peers and other HCAs.
  roce_ctx_t chain8;
  memset(&chain8, 0, sizeof(chain8));
  chain8.world = 8;
  chain8.rank = 0;
  chain8.n_hca = 2;
  chain8.n_rail = 2;
  chain8.n_lane = 4;
  uint8_t mask8[8] = {0, 0, 1, 1, 1, 1, 1, 1};
  assert(roce_set_hairpin_peers(&chain8, mask8, 8) == 0);
  for (int p = 2; p < 8; p++) {
    chain8.rail_hca[p][0] = 0;
    chain8.rail_hca[p][1] = 1;
  }
  chain8.hca[0].outstanding[1][0] = 5;  // 1-hop peer: ignored
  chain8.hca[0].outstanding[2][0] = 1;
  chain8.hca[0].outstanding[5][3] = 2;
  chain8.hca[1].outstanding[3][1] = 4;  // different HCA: ignored for h=0
  assert(hairpin_hca_outstanding(&chain8, 0) == 3u);
  assert(hairpin_hca_outstanding(&chain8, 1) == 4u);

  // hairpin_oneshot_needs_pacing accounts for aggregate multi-peer per-HCA bytes and
  // already-in-flight hairpin writes on the same egress HCA.
  memset(chain8.hca[0].outstanding, 0, sizeof(chain8.hca[0].outstanding));
  memset(chain8.hca[1].outstanding, 0, sizeof(chain8.hca[1].outstanding));
  // 6 multi-hop peers on HCA 0/1: 16 KiB -> 8 KiB/rail * 6 = 48 KiB <= 128 KiB (unpaced).
  assert(hairpin_oneshot_needs_pacing(&chain8, 16u * 1024u) == 0);
  // 64 KiB -> 32 KiB/rail * 6 = 192 KiB > 128 KiB (must pace!).
  assert(hairpin_oneshot_needs_pacing(&chain8, 64u * 1024u) == 1);
  // 256 KiB -> 128 KiB/rail * 6 = 768 KiB > 128 KiB (must pace!).
  assert(hairpin_oneshot_needs_pacing(&chain8, 256u * 1024u) == 1);

  // 4-node ring (1 multi-hop peer per HCA): 256 KiB -> 128 KiB/rail * 1 <= 128 KiB (unpaced)
  // when idle, but paces when > 256 KiB or when a prior hairpin segment is still in flight.
  assert(roce_set_hairpin_peers(&hp, mask4, 4) == 0);
  hp.rail_hca[2][0] = 0;
  hp.rail_hca[2][1] = 1;
  assert(hairpin_oneshot_needs_pacing(&hp, 256u * 1024u) == 0);
  assert(hairpin_oneshot_needs_pacing(&hp, 256u * 1024u + 16u) == 1);
  hp.hca[0].outstanding[2][0] = 1;  // 64 KiB already in flight on HCA 0
  assert(hairpin_oneshot_needs_pacing(&hp, 128u * 1024u) == 0);
  assert(hairpin_oneshot_needs_pacing(&hp, 128u * 1024u + 16u) == 1);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"


_UNUSABLE_HCA_ERROR_PREFIXES = (
    "RoCE proxy setup failed: ibv_get_device_list",
    "RoCE proxy setup failed: ibv_open_device",
    "RoCE proxy setup failed: ibv_query_port",
    "RoCE proxy setup failed: ibv_query_gid",
    "RoCE proxy setup failed: ibv_alloc_pd",
    "RoCE proxy setup failed: ibv_reg_mr",
    "RoCE proxy setup failed: ibv_create_cq",
    "RoCE proxy setup failed: ibv_create_qp",
    "RoCE proxy setup failed: ibv_modify_qp",
    "RoCE proxy setup failed: RDMA device ",
    "RoCE ring setup failed: register ring mailboxes",
)


def _is_unusable_hca_error(message: str) -> bool:
    """True when ``Proxy(..., ring=True)`` failed due to host RDMA device/verbs setup."""
    return message.startswith(_UNUSABLE_HCA_ERROR_PREFIXES) or (
        message.startswith("RoCE proxy setup failed: HCA ")
        and " granted max_inline_data=" in message
    )


def _open_test_ring_proxy(proxy_cls, *, candidates, layout, region_ptr):
    """Open the first discovered HCA that supports live RDMA ring verbs setup.

    Returns ``(proxy, None)`` on success, or ``(None, last_error_message)`` when
    every candidate fails host RDMA device/verbs setup. Takes ``region_ptr``
    rather than the ctypes buffer view so exception tracebacks never retain an
    exported mmap pointer across ``finally`` cleanup.
    """
    last_err: str | None = None
    for hca_name, gid_index in candidates:
        try:
            proxy = proxy_cls(
                world_size=2,
                rank=0,
                hca_names=(hca_name,),
                gid_index=gid_index,
                region_ptr=region_ptr,
                region_bytes=layout.total_bytes,
                slot_bytes=4096,
                ring=True,
            )
            return proxy, None
        except RuntimeError as exc:
            message = str(exc)
            if _is_unusable_hca_error(message):
                last_err = message
                continue
            raise
    return None, last_err


def test_ring_blob_handshake_rejects_window_and_size_mismatch():
    """Ring connect rejects mismatched RING_WINDOW or ring region sizes while keeping ABI 15."""
    import ctypes
    import mmap
    import struct

    from b12x.comm.roce._proxy import ABI_VERSION, BLOB_STRUCT_ERR, Layout, Proxy, load

    try:
        lib = load()
    except RuntimeError as exc:  # no C compiler or libibverbs headers
        pytest.skip(str(exc))

    assert lib.roce_abi_version() == ABI_VERSION == 15
    blob_bytes = int(lib.roce_blob_bytes())
    assert blob_bytes == 1176

    from b12x.comm.roce.roce_oneshot import _discover_hcas_with_gids

    candidates = _discover_hcas_with_gids()
    if not candidates:
        pytest.skip("no active port-1 RoCE HCA with a usable GID")

    layout = Layout(2, 4096)
    memory = mmap.mmap(-1, layout.total_bytes)
    buf = (ctypes.c_char * layout.total_bytes).from_buffer(memory)
    region_ptr = ctypes.addressof(buf)
    proxy = None
    try:
        proxy, last_err = _open_test_ring_proxy(
            Proxy, candidates=candidates, layout=layout, region_ptr=region_ptr
        )
        if proxy is None:
            pytest.skip(f"no candidate HCA supports live ring verbs setup: {last_err}")
        local = proxy.local_blob()
        assert len(local) == blob_bytes
        ring_window, ring_bytes = struct.unpack_from("<IQ", local, blob_bytes - 12)
        assert ring_window == 16
        assert ring_bytes == 2 * 2 * 16 * (128 + 65536 + 8 + 128)

        with pytest.raises(RuntimeError, match=BLOB_STRUCT_ERR):
            proxy.connect([local, local[:-8]], [[], [(0, 0)]])

        bad_window = local[:-12] + struct.pack("<IQ", 8, ring_bytes)
        with pytest.raises(RuntimeError, match="uses ring window 8"):
            proxy.connect([local, bad_window], [[], [(0, 0)]])

        bad_bytes = local[:-12] + struct.pack("<IQ", ring_window, ring_bytes // 2)
        with pytest.raises(RuntimeError, match="uses ring window 16"):
            proxy.connect([local, bad_bytes], [[], [(0, 0)]])
    finally:
        if proxy is not None:
            proxy.close()
        del buf
        memory.close()


def test_discover_roce_hcas_skips_unusable_vf_and_selects_rocev2_gid(
    tmp_path, monkeypatch
):
    """Production sysfs discovery skips unusable VFs, selects RoCE v2 GIDs, and ring-proxy probe filters verbs errors."""
    import ctypes

    from b12x.comm.roce import _proxy, roce_oneshot

    def add_device(name, state, gids=None, types=None):
        port = tmp_path / name / "ports" / "1"
        port.mkdir(parents=True)
        (port / "state").write_text(state, encoding="utf-8")
        if gids is not None:
            gids_dir = port / "gids"
            gids_dir.mkdir()
            for idx, value in gids.items():
                (gids_dir / str(idx)).write_text(f"{value}\n", encoding="utf-8")
        if types is not None:
            types_dir = port / "gid_attrs" / "types"
            types_dir.mkdir(parents=True)
            for idx, value in types.items():
                (types_dir / str(idx)).write_text(f"{value}\n", encoding="utf-8")

    # Azure MANA / accelerated-networking VF: port 1 ACTIVE, empty GID table.
    add_device("mana_0", "4: ACTIVE\n")
    # Non-ACTIVE states (including substring match ACTIVE_DEFER) must be ignored.
    add_device(
        "mlx5_defer",
        "5: ACTIVE_DEFER\n",
        gids={3: "0000:0000:0000:0000:0000:ffff:c0a8:0101"},
        types={3: "RoCE v2"},
    )
    add_device(
        "mlx5_down",
        "1: DOWN\n",
        gids={3: "0000:0000:0000:0000:0000:ffff:c0a8:0102"},
        types={3: "RoCE v2"},
    )
    # Active device with only zeroed GID entries must be skipped.
    add_device(
        "mlx5_zero",
        "4: ACTIVE\n",
        gids={
            0: "0000:0000:0000:0000:0000:0000:0000:0000",
            3: "0000:0000:0000:0000:0000:0000:0000:0000",
        },
        types={0: "RoCE v2", 3: "RoCE v2"},
    )
    # Active device with only a link-local GID at index 0 (no IPv4 RoCE v2, no GID 3).
    add_device(
        "mlx5_ll_only",
        "4: ACTIVE\n",
        gids={0: "fe80:0000:0000:0000:6efe:54ff:fedb:7208"},
        types={0: "RoCE v2"},
    )
    assert roce_oneshot._discover_hcas_with_gids(root=tmp_path) == ()

    # Real RoCE v2 HCAs: select non-zero IPv4-mapped RoCE v2 index (preferring 3).
    add_device(
        "roce_idx2",
        "4: ACTIVE\n",
        gids={
            0: "fe80:0000:0000:0000:6efe:54ff:fedb:7208",
            2: "0000:0000:0000:0000:0000:ffff:c0a8:2a91",
        },
        types={0: "RoCE v2", 2: "RoCE v2"},
    )
    add_device(
        "roce_idx3",
        "4: ACTIVE\n",
        gids={
            1: "0000:0000:0000:0000:0000:ffff:c0a8:2a01",
            3: "0000:0000:0000:0000:0000:ffff:c0a8:2a03",
        },
        types={1: "RoCE v2", 3: "RoCE v2"},
    )
    assert roce_oneshot._discover_hcas_with_gids(root=tmp_path) == (
        ("roce_idx2", 2),
        ("roce_idx3", 3),
    )

    # Fallback when no RoCE v2 IPv4 GID exists: populated non-zero GID at preferred index 3.
    fallback_root = tmp_path / "fallback"
    port = fallback_root / "mlx5_ipv6" / "ports" / "1"
    (port / "gids").mkdir(parents=True)
    (port / "state").write_text("4: ACTIVE\n", encoding="utf-8")
    (port / "gids" / "3").write_text(
        "fdc7:a883:95cf:41ca:0015:9ce1:b1d9:667a\n", encoding="utf-8"
    )
    assert roce_oneshot._discover_hcas_with_gids(root=fallback_root) == (
        ("mlx5_ipv6", 3),
    )

    # _open_test_ring_proxy skips HCAs failing host RDMA verbs/capability setup and preserves real bugs.
    layout = type("_Layout", (), {"total_bytes": 4096})()
    buf = (ctypes.c_char * 4096)()
    region_ptr = ctypes.addressof(buf)
    attempted = []
    sentinel = object()
    skippable_errors = {
        ("mana_0",): "RoCE proxy setup failed: ibv_query_gid: Invalid argument",
        ("no_uverbs",): (
            "RoCE proxy setup failed: ibv_get_device_list: No such file or directory"
        ),
        ("tiny_inline",): (
            "RoCE proxy setup failed: HCA 0 granted max_inline_data=0, need at least 8 bytes"
        ),
    }

    def fake_proxy(**kwargs):
        attempted.append((kwargs["hca_names"], kwargs["gid_index"]))
        if kwargs["hca_names"] in skippable_errors:
            raise RuntimeError(skippable_errors[kwargs["hca_names"]])
        return sentinel

    proxy, last_err = _open_test_ring_proxy(
        fake_proxy,
        candidates=(
            ("mana_0", 3),
            ("no_uverbs", 3),
            ("tiny_inline", 3),
            ("roce_idx2", 2),
        ),
        layout=layout,
        region_ptr=region_ptr,
    )
    assert proxy is sentinel
    assert last_err is None
    assert attempted == [
        (("mana_0",), 3),
        (("no_uverbs",), 3),
        (("tiny_inline",), 3),
        (("roce_idx2",), 2),
    ]

    def always_unusable(**_kwargs):
        raise RuntimeError(
            "RoCE proxy setup failed: ibv_create_qp: Operation not supported"
        )

    proxy, last_err = _open_test_ring_proxy(
        always_unusable,
        candidates=(("mana_0", 3),),
        layout=layout,
        region_ptr=region_ptr,
    )
    assert proxy is None
    assert last_err == "RoCE proxy setup failed: ibv_create_qp: Operation not supported"

    def geometry_bug(**_kwargs):
        raise RuntimeError("RoCE proxy setup failed: invalid roce runtime geometry")

    with pytest.raises(RuntimeError, match="invalid roce runtime geometry"):
        _open_test_ring_proxy(
            geometry_bug,
            candidates=(("roce_idx2", 2),),
            layout=layout,
            region_ptr=region_ptr,
        )

    def host_oom(**_kwargs):
        raise RuntimeError(
            "RoCE ring setup failed: ring mailbox allocation: Cannot allocate memory"
        )

    with pytest.raises(RuntimeError, match="ring mailbox allocation"):
        _open_test_ring_proxy(
            host_oom,
            candidates=(("roce_idx2", 2),),
            layout=layout,
            region_ptr=region_ptr,
        )

    # Verify the live handshake test skips explicitly when no HCA is usable and
    # propagates real setup errors without BufferError during mmap teardown.
    try:
        _proxy.load()
    except RuntimeError:
        return

    monkeypatch.setattr(roce_oneshot, "_discover_hcas_with_gids", lambda: ())
    with pytest.raises(pytest.skip.Exception, match="no active port-1 RoCE HCA"):
        test_ring_blob_handshake_rejects_window_and_size_mismatch()

    monkeypatch.setattr(
        roce_oneshot, "_discover_hcas_with_gids", lambda: (("tiny_inline", 3),)
    )
    monkeypatch.setattr(
        _proxy,
        "Proxy",
        lambda **_kwargs: (_ for _ in ()).throw(
            RuntimeError(
                "RoCE proxy setup failed: HCA 0 granted max_inline_data=0, need at least 8 bytes"
            )
        ),
    )
    with pytest.raises(
        pytest.skip.Exception,
        match="no candidate HCA supports live ring verbs setup.*max_inline_data=0",
    ):
        test_ring_blob_handshake_rejects_window_and_size_mismatch()

    monkeypatch.setattr(_proxy, "Proxy", geometry_bug)
    with pytest.raises(RuntimeError, match="invalid roce runtime geometry"):
        test_ring_blob_handshake_rejects_window_and_size_mismatch()


def test_ring_blob_handshake_c_validation_without_hca(tmp_path):
    """C-level roce_local_blob and roce_connect reject mismatched ring geometry without a live HCA."""
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _proxy

    try:
        compiler = _proxy._compiler()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    proxy_src = Path(_proxy.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_ring_blob_handshake.c"
    binary = tmp_path / "check_ring_blob_handshake"
    harness.write_text(
        r"""
#include ROCE_PROXY_SOURCE
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  uint8_t region[4096] = {0};
  uint8_t ring_buf[4096] = {0};
  struct ibv_mr region_mr = {0};
  struct ibv_mr ring_mr = {0};
  struct ibv_qp peer_qp = {0};
  region_mr.rkey = 0x1111u;
  ring_mr.rkey = 0x2222u;
  peer_qp.qp_num = 0x3333u;

  roce_ctx_t ctx = {0};
  ctx.world = 2;
  ctx.rank = 0;
  ctx.n_hca = 1;
  ctx.n_lane = 1;
  ctx.region = region;
  ctx.ring = ring_buf;
  ctx.hca[0].mr = &region_mr;
  ctx.hca[0].lid = 7;
  ctx.hca[0].mtu = IBV_MTU_4096;
  ctx.hca[0].qp[1][0] = &peer_qp;
  ctx.ring_mr[0] = &ring_mr;

  roce_blob_t local;
  assert(roce_local_blob(&ctx, &local, sizeof(local)) == 0);
  assert(local.ring_addr == (uint64_t)(uintptr_t)ring_buf);
  assert(local.ring_window == (uint32_t)RING_WINDOW);
  assert(local.ring_bytes == (uint64_t)ring_bytes(2));

  int32_t routes[4] = {0, 0, 0, 0};
  roce_blob_t peers[2] = {local, local};

  // Truncated blob buffer.
  assert(roce_connect(&ctx, peers, sizeof(peers) - 8u, routes, 1) == -1);
  assert(strstr(ctx.err, "peer blob buffer too small") != NULL);

  // Mismatched ring enablement.
  peers[1] = local;
  peers[1].ring_addr = 0;
  assert(roce_connect(&ctx, peers, sizeof(peers), routes, 1) == -1);
  assert(strstr(ctx.err, "ranks disagree on experimental ring transport") != NULL);

  // Mismatched ring window.
  peers[1] = local;
  assert(local.ring_window >= 2u);
  peers[1].ring_window = local.ring_window / 2u;
  assert(roce_connect(&ctx, peers, sizeof(peers), routes, 1) == -1);
  char expected[256];
  snprintf(expected, sizeof(expected), "uses ring window %u (%llu bytes)",
           (unsigned)peers[1].ring_window, (unsigned long long)peers[1].ring_bytes);
  assert(strstr(ctx.err, expected) != NULL);

  // Mismatched ring region byte size.
  peers[1] = local;
  peers[1].ring_bytes = local.ring_bytes / 2u;
  assert(roce_connect(&ctx, peers, sizeof(peers), routes, 1) == -1);
  snprintf(expected, sizeof(expected),
           "uses ring window %u (%llu bytes) where this rank uses %u (%llu bytes)",
           (unsigned)peers[1].ring_window, (unsigned long long)peers[1].ring_bytes,
           (unsigned)local.ring_window, (unsigned long long)local.ring_bytes);
  assert(strstr(ctx.err, expected) != NULL);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"


def test_roce_enable_ring_rolls_back_on_partial_mr_failure(tmp_path):
    """Partial ibv_reg_mr failure in roce_enable_ring rolls back MRs and clears c->ring."""
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _proxy

    try:
        compiler = _proxy._compiler()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    proxy_src = Path(_proxy.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_ring_mr_rollback.c"
    binary = tmp_path / "check_ring_mr_rollback"
    harness.write_text(
        r"""
#define _GNU_SOURCE
#include <errno.h>
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static struct ibv_mr fake_ring_mrs[4];
static int reg_calls = 0;
static int dereg_calls = 0;
static int fail_on_call = 2;

static struct ibv_mr* test_ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access) {
  (void)pd;
  (void)addr;
  (void)length;
  (void)access;
  reg_calls++;
  if (reg_calls == fail_on_call) {
    errno = ENOMEM;
    return NULL;
  }
  int idx = (reg_calls - 1) & 3;
  fake_ring_mrs[idx].rkey = (uint32_t)(0x4000u + reg_calls);
  fake_ring_mrs[idx].lkey = (uint32_t)(0x5000u + reg_calls);
  return &fake_ring_mrs[idx];
}

static int test_ibv_dereg_mr(struct ibv_mr* mr) {
  if (mr != NULL) dereg_calls++;
  return 0;
}

#undef ibv_reg_mr
#define ibv_reg_mr(pd, addr, length, access) test_ibv_reg_mr((pd), (addr), (length), (access))
#undef ibv_dereg_mr
#define ibv_dereg_mr(mr) test_ibv_dereg_mr((mr))

#include ROCE_PROXY_SOURCE
#undef NDEBUG
#include <assert.h>

int main(void) {
  uint8_t region[4096] = {0};
  struct ibv_mr region_mr[2] = {{0}, {0}};
  struct ibv_qp peer_qp[2] = {{0}, {0}};
  region_mr[0].rkey = 0x1111u;
  region_mr[1].rkey = 0x1112u;
  peer_qp[0].qp_num = 0x2221u;
  peer_qp[1].qp_num = 0x2222u;

  roce_ctx_t ctx = {0};
  ctx.world = 2;
  ctx.rank = 0;
  ctx.n_hca = 2;
  ctx.n_lane = 1;
  ctx.region = region;
  for (int h = 0; h < 2; h++) {
    ctx.hca[h].mr = &region_mr[h];
    ctx.hca[h].lid = (uint16_t)(7 + h);
    ctx.hca[h].mtu = IBV_MTU_4096;
    ctx.hca[h].qp[1][0] = &peer_qp[h];
  }

  // Fail ibv_reg_mr on HCA 1 after HCA 0 succeeds.
  assert(roce_enable_ring(&ctx) == -1);
  assert(strstr(ctx.err, "register ring mailboxes") != NULL);
  assert(ctx.ring == NULL);
  assert(ctx.ring_mr[0] == NULL);
  assert(ctx.ring_mr[1] == NULL);
  assert(reg_calls == 2);
  assert(dereg_calls == 1);

  // Fallback to non-ring roce_local_blob must not dereference NULL ring_mr.
  roce_blob_t blob;
  assert(roce_local_blob(&ctx, &blob, sizeof(blob)) == 0);
  assert(blob.ring_addr == 0);
  assert(blob.ring_window == 0);
  assert(blob.ring_bytes == 0);
  assert(blob.ring_rkey[0] == 0);
  assert(blob.ring_rkey[1] == 0);

  // Subsequent retry succeeds cleanly once registration succeeds on both HCAs.
  fail_on_call = 0;
  assert(roce_enable_ring(&ctx) == 0);
  assert(ctx.ring != NULL);
  assert(ctx.ring_mr[0] != NULL);
  assert(ctx.ring_mr[1] != NULL);
  assert(roce_local_blob(&ctx, &blob, sizeof(blob)) == 0);
  assert(blob.ring_addr == (uint64_t)(uintptr_t)ctx.ring);
  assert(blob.ring_rkey[0] == ctx.ring_mr[0]->rkey);
  assert(blob.ring_rkey[1] == ctx.ring_mr[1]->rkey);

  for (int h = 0; h < 2; h++) {
    ibv_dereg_mr(ctx.ring_mr[h]);
    ctx.ring_mr[h] = NULL;
  }
  free(ctx.ring);
  ctx.ring = NULL;
  assert(dereg_calls == 3);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"


def test_roce_build_cleans_up_temp_so_on_failure(tmp_path, monkeypatch):
    """_build() removes its temporary .so when compilation or atomic replace fails."""
    import os
    import subprocess
    from pathlib import Path
    from types import SimpleNamespace

    from b12x.comm.roce import _proxy

    monkeypatch.setattr(_proxy, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(_proxy, "_compiler", lambda: "cc")

    def _run_failing_compiler(cmd, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"partial-elf")
        return SimpleNamespace(returncode=1, stderr="simulated compile error")

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", _run_failing_compiler)
        with pytest.raises(RuntimeError, match="simulated compile error"):
            _proxy._build()
    assert list(tmp_path.iterdir()) == []

    def _run_succeeding_compiler(cmd, **_kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"compiled-elf")
        return SimpleNamespace(returncode=0, stderr="")

    def _fail_replace(_src, _dst):
        raise OSError("simulated replace error")

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", _run_succeeding_compiler)
        patch.setattr(os, "replace", _fail_replace)
        with pytest.raises(OSError, match="simulated replace error"):
            _proxy._build()
    assert list(tmp_path.iterdir()) == []


def test_roce_proxy_methods_reject_closed_instance():
    """Calling Proxy methods after close() raises RuntimeError instead of passing NULL."""
    import ctypes
    from types import SimpleNamespace

    from b12x.comm.roce import _proxy

    destroyed: list[object] = []

    def _forbid(*_args, **_kwargs):
        raise AssertionError("C proxy ABI must not be called after close()")

    lib = SimpleNamespace(
        roce_destroy=lambda ctx: destroyed.append(ctx),
        roce_blob_bytes=_forbid,
        roce_local_blob=_forbid,
        roce_connect=_forbid,
        roce_set_relay=_forbid,
        roce_start=_forbid,
        roce_stop=_forbid,
        roce_failed=_forbid,
        roce_error=_forbid,
        roce_stat=_forbid,
        roce_hca_stat=_forbid,
    )

    proxy = _proxy.Proxy.__new__(_proxy.Proxy)
    proxy._lib = lib
    sentinel = ctypes.c_void_p(0x1234)
    proxy._ctx = sentinel
    proxy.world_size = 2
    proxy.rank = 0
    proxy.hca_names = ("mlx5_0",)
    proxy.gid_indices = (0,)
    proxy.lanes = 1
    proxy.ring = False
    proxy.ring_open = False

    proxy.close()
    proxy.close()
    assert destroyed == [sentinel]

    for fn in (
        proxy.local_blob,
        lambda: proxy.connect([], []),
        lambda: proxy.set_relay([-1, -1, -1, -1]),
        proxy.start,
        proxy.stop,
        proxy.failed,
        proxy.error,
        proxy.stats,
    ):
        with pytest.raises(RuntimeError, match="closed"):
            fn()


def test_roce_start_restarts_after_proxy_main_error_and_null_guards(tmp_path):
    """roce_start joins a failed proxy_main thread before restarting and C ABI guards NULL."""
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _proxy

    try:
        compiler = _proxy._compiler()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    proxy_src = Path(_proxy.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_restart_and_null.c"
    binary = tmp_path / "check_restart_and_null"
    harness.write_text(
        r"""
#define _GNU_SOURCE
#include <infiniband/verbs.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include ROCE_PROXY_SOURCE
#undef NDEBUG
#include <assert.h>

static int wait_failed(roce_ctx_t* ctx, int timeout_ms) {
  struct timespec ts = {0, 1000000};  // 1 ms
  for (int i = 0; i < timeout_ms; i++) {
    if (roce_failed(ctx)) return 1;
    nanosleep(&ts, NULL);
  }
  return 0;
}

int main(void) {
  // 1. Defensive NULL guards across C ABI entry points.
  uint8_t blob_buf[sizeof(roce_blob_t)] = {0};
  int32_t dummy_routes[4] = {0};
  assert(roce_enable_ring(NULL) == -1);
  assert(roce_enable_ring_open(NULL) == -1);
  assert(roce_local_blob(NULL, blob_buf, sizeof(blob_buf)) == -1);
  assert(roce_connect(NULL, blob_buf, sizeof(blob_buf), dummy_routes, 1) == -1);
  assert(roce_set_relay(NULL, dummy_routes, 4) == -1);
  assert(roce_start(NULL) == -1);
  roce_stop(NULL);
  assert(roce_failed(NULL) == 0);
  assert(strcmp(roce_error(NULL), "") == 0);
  assert(roce_stat(NULL, 0) == 0);
  assert(roce_hca_stat(NULL, 0, 0) == (uint64_t)-1);

  // 2. proxy_main exits on unknown op kind; roce_start must join and respawn.
  // Keep n_hca == 0 so idle drain_cqs() never dereferences a NULL ibv_cq*.
  _Alignas(8) uint8_t region[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t ctx = {0};
  ctx.world = 2;
  ctx.rank = 0;
  ctx.region = region;
  ctx.ctrl_off = 0;
  ctx.slot_bytes = 4096;

  assert(roce_start(&ctx) == 0);

  // Trigger an unknown op kind at seq 1 so proxy_main sets failed=1 and exits.
  volatile uint8_t* ctrl = region;
  uint32_t slot = 1u & 1u;
  *(ctrl_u32(ctrl, CTRL_SLOT_KIND) + slot) = 0xFFu;
  *(ctrl_u32(ctrl, CTRL_SLOT_NBYTES) + slot) = 64u;
  __atomic_store_n(ctrl_u64(ctrl, CTRL_SEQ), 1ull, __ATOMIC_RELEASE);

  assert(wait_failed(&ctx, 2000) == 1);
  assert(strstr(roce_error(&ctx), "unknown op kind") != NULL);
  // Prior bug: running stayed 1, so roce_start() returned 0 without joining or
  // respawning a new thread, leaving failed == 1.
  assert(atomic_load(&ctx.running) == 1);

  // Switch slot 1 to a distinct unknown kind and restart without calling roce_stop.
  *(ctrl_u32(ctrl, CTRL_SLOT_KIND) + slot) = 0xFEu;
  assert(roce_start(&ctx) == 0);
  assert(wait_failed(&ctx, 2000) == 1);
  assert(strstr(roce_error(&ctx), "unknown op kind 254") != NULL);

  roce_stop(&ctx);
  assert(atomic_load(&ctx.running) == 0);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"


def test_roce_proxy_ibv_error_reporting_uses_rc_and_avoids_stale_errno(tmp_path):
    """open_hca and drain_cq report libibverbs return codes without leaking stale errno."""
    import subprocess
    from pathlib import Path

    from b12x.comm.roce import _proxy

    try:
        compiler = _proxy._compiler()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    proxy_src = Path(_proxy.__file__).with_name("_roce_proxy.c")
    harness = tmp_path / "check_ibv_errors.c"
    binary = tmp_path / "check_ibv_errors"
    harness.write_text(
        r"""
#define _GNU_SOURCE
#include <errno.h>
#include <infiniband/verbs.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static struct ibv_device fake_dev;
static struct ibv_device* fake_list[2] = {&fake_dev, NULL};
static struct ibv_context fake_ctx;
static int fake_port_rc = 0;
static int fake_port_errno = 0;
static int fake_gid_rc = 0;
static int fake_gid_errno = 0;
static int fake_poll_rc = 0;
static int fake_poll_errno = 0;

static struct ibv_device** fake_ibv_get_device_list(int* num_devices) {
  if (num_devices != NULL) *num_devices = 1;
  return fake_list;
}
static const char* fake_ibv_get_device_name(struct ibv_device* dev) {
  (void)dev;
  return "mlx5_test0";
}
static void fake_ibv_free_device_list(struct ibv_device** list) { (void)list; }
static struct ibv_context* fake_ibv_open_device(struct ibv_device* dev) {
  (void)dev;
  return &fake_ctx;
}
static int fake_ibv_query_port(struct ibv_context* ctx, uint8_t port_num,
                               struct ibv_port_attr* port_attr) {
  (void)ctx;
  (void)port_num;
  memset(port_attr, 0, sizeof(*port_attr));
  port_attr->state = IBV_PORT_ACTIVE;
  port_attr->lid = 1;
  port_attr->active_mtu = IBV_MTU_4096;
  if (fake_port_errno != 0) errno = fake_port_errno;
  return fake_port_rc;
}
static int fake_ibv_query_gid(struct ibv_context* ctx, uint8_t port_num, int index,
                              union ibv_gid* gid) {
  (void)ctx;
  (void)port_num;
  (void)index;
  memset(gid, 0, sizeof(*gid));
  if (fake_gid_errno != 0) errno = fake_gid_errno;
  return fake_gid_rc;
}
static int fake_poll_cq(struct ibv_cq* cq, int num_entries, struct ibv_wc* wc) {
  (void)cq;
  (void)num_entries;
  (void)wc;
  if (fake_poll_errno != 0) errno = fake_poll_errno;
  return fake_poll_rc;
}

#undef ibv_query_port
#define ibv_query_port fake_ibv_query_port
#define ibv_query_gid fake_ibv_query_gid
#define ibv_get_device_list fake_ibv_get_device_list
#define ibv_get_device_name fake_ibv_get_device_name
#define ibv_free_device_list fake_ibv_free_device_list
#define ibv_open_device fake_ibv_open_device

#include ROCE_PROXY_SOURCE
#undef NDEBUG
#include <assert.h>

int main(void) {
  roce_ctx_t c = {0};

  // 1. ibv_query_port returns positive errno directly without touching thread errno.
  fake_port_rc = EACCES;
  fake_port_errno = 0;
  errno = ENOENT;
  assert(open_hca(&c, 0, "mlx5_test0", 0) == -1);
  assert(strstr(c.err, "ibv_query_port") != NULL);
  assert(strstr(c.err, strerror(EACCES)) != NULL);
  assert(strstr(c.err, strerror(ENOENT)) == NULL);

  // 2. ibv_query_port returns -1 without setting errno: must not report stale errno.
  memset(&c, 0, sizeof(c));
  fake_port_rc = -1;
  fake_port_errno = 0;
  errno = ENOENT;
  assert(open_hca(&c, 0, "mlx5_test0", 0) == -1);
  assert(strcmp(c.err, "ibv_query_port failed (rc=-1)") == 0);

  // 3. ibv_query_gid returns positive errno directly without touching thread errno.
  memset(&c, 0, sizeof(c));
  fake_port_rc = 0;
  fake_gid_rc = EINVAL;
  fake_gid_errno = 0;
  errno = ENOENT;
  assert(open_hca(&c, 0, "mlx5_test0", 0) == -1);
  assert(strstr(c.err, "ibv_query_gid") != NULL);
  assert(strstr(c.err, strerror(EINVAL)) != NULL);
  assert(strstr(c.err, strerror(ENOENT)) == NULL);

  // 4. ibv_query_gid returns -1 without setting errno: must not report stale errno.
  memset(&c, 0, sizeof(c));
  fake_gid_rc = -1;
  fake_gid_errno = 0;
  errno = ENOENT;
  assert(open_hca(&c, 0, "mlx5_test0", 0) == -1);
  assert(strcmp(c.err, "ibv_query_gid failed (rc=-1)") == 0);

  // 5. ibv_query_gid returns -1 and sets errno.
  memset(&c, 0, sizeof(c));
  fake_gid_rc = -1;
  fake_gid_errno = ENOMEM;
  errno = ENOENT;
  assert(open_hca(&c, 0, "mlx5_test0", 0) == -1);
  assert(strstr(c.err, "ibv_query_gid") != NULL);
  assert(strstr(c.err, strerror(ENOMEM)) != NULL);

  // 6. drain_cq with ibv_poll_cq returning -1 without setting errno.
  memset(&c, 0, sizeof(c));
  struct ibv_context cq_ctx = {0};
  cq_ctx.ops.poll_cq = fake_poll_cq;
  struct ibv_cq cq = {.context = &cq_ctx};
  c.hca[0].cq = &cq;
  fake_poll_rc = -1;
  fake_poll_errno = 0;
  errno = ENOENT;
  assert(drain_cq(&c, 0) == -1);
  assert(strcmp(c.err, "ibv_poll_cq failed (rc=-1)") == 0);

  // 7. drain_cq with ibv_poll_cq returning -EIO without setting errno.
  fake_poll_rc = -EIO;
  fake_poll_errno = 0;
  errno = ENOENT;
  assert(drain_cq(&c, 0) == -1);
  assert(strstr(c.err, "ibv_poll_cq") != NULL);
  assert(strstr(c.err, strerror(EIO)) != NULL);
  assert(strstr(c.err, strerror(ENOENT)) == NULL);

  // 8. drain_cq with ibv_poll_cq returning -1 and setting errno = EPIPE.
  fake_poll_rc = -1;
  fake_poll_errno = EPIPE;
  errno = ENOENT;
  assert(drain_cq(&c, 0) == -1);
  assert(strstr(c.err, "ibv_poll_cq") != NULL);
  assert(strstr(c.err, strerror(EPIPE)) != NULL);

  // 9. drain_cq with ibv_poll_cq returning INT_MIN avoids signed negation UB.
  fake_poll_rc = INT_MIN;
  fake_poll_errno = 0;
  errno = 0;
  assert(drain_cq(&c, 0) == -1);
  assert(strstr(c.err, "ibv_poll_cq failed (rc=") != NULL);

  printf("OK\n");
  return 0;
}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            compiler,
            "-std=gnu11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pthread",
            f'-DROCE_PROXY_SOURCE="{proxy_src}"',
            str(harness),
            "-libverbs",
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 and "infiniband/verbs.h" in proc.stderr:
        pytest.skip("libibverbs headers not available")
    assert proc.returncode == 0, proc.stderr
    run = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert run.stdout.strip() == "OK"
