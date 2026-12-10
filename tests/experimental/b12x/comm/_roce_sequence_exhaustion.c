// Exercise the actual proxy doorbell loop without opening devices or posting RDMA.
#include ROCE_PROXY_SOURCE
#include <assert.h>

static uint64_t expected_flag;
static unsigned flag_writes;

static int capture_flag(struct ibv_qp* qp, struct ibv_send_wr* wr, struct ibv_send_wr** bad) {
  (void)qp;
  (void)bad;
  assert(wr->next == NULL && wr->num_sge == 1);
  assert(wr->send_flags & IBV_SEND_INLINE);
  assert(wr->sg_list->length == sizeof(uint64_t));
  uint64_t value;
  memcpy(&value, (void*)(uintptr_t)wr->sg_list->addr, sizeof(value));
  assert(value == expected_flag);
  flag_writes++;
  return 0;
}

static void check_sequence_flags(uint64_t seq) {
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t c = {0};
  c.region = control;
  c.region_bytes = sizeof(control);
  c.world = 2;
  c.n_rail = 1;
  c.n_lane = 1;
  struct ibv_context verbs = {0};
  verbs.ops.post_send = capture_flag;
  struct ibv_qp qp = {.context = &verbs};
  struct ibv_mr mr = {0};
  c.hca[0].qp[1][0] = &qp;
  expected_flag = seq;
  assert(post_rail_wr(&c, &c.hca[0], 1, 0, 0, control, 0, 0, 0, seq, 1, 1,
                      "test flag") == 0);
  assert(post_credits(&c, seq) == 0);
  assert(flag_writes == 2);
  assert(!credits_arrived(&c, seq));
  ctrl_u64(control, CTRL_CREDIT)[1] = seq;
  assert(credits_arrived(&c, seq));
  ctrl_u64(control, CTRL_CREDIT)[1] = seq - 1;
  assert(!credits_arrived(&c, seq));

  // A dormant varlen ready word must not admit unstaged payload at any valid sequence.
  c.n_rail = 0;
  c.varlen_bytes = 4096;
  atomic_init(&c.running, 0);
  assert(run_varlen_op(&c, seq, 0, 1, 1) == -1);
  assert(strstr(c.err, "stopped inside variable-length") != NULL);
  *ctrl_u64(control, CTRL_READY_VL) = seq;
  assert(run_varlen_op(&c, seq, 0, 1, 1) == 0);
  assert(c.ops_posted == 1);

  // Rank 1 forwards the final hop from rank 0 to rank 2 in a four-rank ring.
  c.world = 4;
  c.rank = 1;
  c.ring = calloc(1, ring_bytes(c.world));
  assert(c.ring != NULL);
  c.ring_mr[0] = &mr;
  c.hca[0].qp[2][0] = &qp;
  ring_descriptor_t* d = &ring_inbox(&c, 0, 0, 0)->descriptor;
  *d = (ring_descriptor_t){.serial = 1, .target = 2, .previous = 0,
                          .flag_offset = c.region_bytes - 8, .flag_value = seq};
  assert(ring_service_slot(&c, 0, 0, 0) == 0);
  assert(flag_writes == 3);
  c.ring_pending[0][0][0] = 0;
  d->flag_offset = c.region_bytes - 4;
  assert(ring_service_slot(&c, 0, 0, 0) == -1);
  d->flag_offset = c.region_bytes - 8;
  d->flag_value = (uint64_t)INT64_MAX + 1;
  assert(ring_service_slot(&c, 0, 0, 0) == -1);
  free(c.ring);
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  uint64_t sequence = (uint64_t)strtoull(argv[1], NULL, 0);
  int exhausted = atoi(argv[2]);
  _Alignas(8) uint8_t control[ROCE_CTRL_BYTES] = {0};
  roce_ctx_t context = {0};
  context.world = 2;
  context.region = (uint8_t*)control;
  context.last_seq = sequence - 1;
  *ctrl_u64(control, CTRL_SEQ) = sequence;
  // An invalid kind stops admitted sequences at dispatch before any NIC access.
  ctrl_u32(control, CTRL_SLOT_KIND)[sequence & 1] = UINT32_MAX;
  atomic_init(&context.running, 1);
  atomic_init(&context.failed, 0);
  proxy_main(&context);
  if (!roce_failed(&context) || context.last_seq != sequence - 1 || context.ops_posted != 0)
    return 3;
  const char* error = roce_error(&context);
  if (exhausted) {
    if (!strstr(error, "sequence space exhausted") || !strstr(error, "recreate the transport"))
      return 4;
  } else if (!strstr(error, "unknown op kind")) {
    return 5;
  }
  if (!exhausted) check_sequence_flags(sequence);
  printf("%" PRIu64 ": %s\n", sequence, error);
  return 0;
}
