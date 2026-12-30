"""Fault-injection tests for b12x loader io_uring wait and poisoned-ring handling."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

_LOADER_DIR = (
    Path(__file__).resolve().parents[4]
    / "flashinfer"
    / "experimental"
    / "b12x"
    / "loader"
)

_LIBURING_STUB_H = r"""
#ifndef FAKE_LIBURING_H
#define FAKE_LIBURING_H

#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <sys/uio.h>

#define IOSQE_FIXED_FILE (1U << 0)

struct io_uring_sq {
  size_t ring_sz;
  void* ring_ptr;
  unsigned ring_entries;
};

struct io_uring_cq {
  size_t ring_sz;
  void* ring_ptr;
};

struct io_uring {
  int ring_fd;
  struct io_uring_sq sq;
  struct io_uring_cq cq;
};

struct io_uring_sqe {
  uint8_t flags;
  uint64_t user_data;
  int fd;
  void* buf;
  unsigned nbytes;
  uint64_t offset;
  int buf_index;
};

struct io_uring_cqe {
  uint64_t user_data;
  int32_t res;
};

static struct io_uring_sqe g_sqes[64];
static unsigned g_sqe_alloc = 0;
static struct io_uring_cqe g_cqes[64];
static unsigned g_cqe_count = 0;
static unsigned g_cqe_head = 0;

static int g_wait_results[16];
static int g_wait_result_count = 0;
static int g_wait_calls = 0;
static int g_max_wait_calls = 8;
static int g_exit_calls = 0;
static int g_register_files_calls = 0;
static int g_unregister_files_calls = 0;
static int g_register_files_rc = 0;
static int g_unregister_files_rc = 0;
static int g_cqe_res = 4096;

static void stub_reset(void) {
  g_sqe_alloc = 0;
  g_cqe_count = 0;
  g_cqe_head = 0;
  g_wait_result_count = 0;
  g_wait_calls = 0;
  g_max_wait_calls = 8;
  g_exit_calls = 0;
  g_register_files_calls = 0;
  g_unregister_files_calls = 0;
  g_register_files_rc = 0;
  g_unregister_files_rc = 0;
  g_cqe_res = 4096;
}

static inline int io_uring_queue_init(unsigned entries, struct io_uring* ring, unsigned flags) {
  (void)entries;
  (void)flags;
  ring->ring_fd = 42;
  return 0;
}

static inline void io_uring_queue_exit(struct io_uring* ring) {
  g_exit_calls++;
  ring->ring_fd = -1;
}

static inline int io_uring_register_buffers(struct io_uring* ring, const struct iovec* iovecs,
                                            unsigned nr_iovecs) {
  (void)ring;
  (void)iovecs;
  (void)nr_iovecs;
  return 0;
}

static inline int io_uring_register_files(struct io_uring* ring, const int* files,
                                          unsigned nr_files) {
  (void)ring;
  (void)files;
  (void)nr_files;
  g_register_files_calls++;
  return g_register_files_rc;
}

static inline int io_uring_unregister_files(struct io_uring* ring) {
  (void)ring;
  g_unregister_files_calls++;
  return g_unregister_files_rc;
}

static inline struct io_uring_sqe* io_uring_get_sqe(struct io_uring* ring) {
  (void)ring;
  if (g_sqe_alloc >= 64) return NULL;
  struct io_uring_sqe* sqe = &g_sqes[g_sqe_alloc++];
  sqe->flags = 0;
  sqe->user_data = 0;
  return sqe;
}

static inline void io_uring_prep_read_fixed(struct io_uring_sqe* sqe, int fd, void* buf,
                                            unsigned nbytes, uint64_t offset, int buf_index) {
  sqe->fd = fd;
  sqe->buf = buf;
  sqe->nbytes = nbytes;
  sqe->offset = offset;
  sqe->buf_index = buf_index;
}

static inline void io_uring_sqe_set_data64(struct io_uring_sqe* sqe, uint64_t data) {
  sqe->user_data = data;
}

static inline int io_uring_submit(struct io_uring* ring) {
  (void)ring;
  unsigned n = g_sqe_alloc;
  for (unsigned i = 0; i < n; i++) {
    g_cqes[g_cqe_count].user_data = g_sqes[i].user_data;
    g_cqes[g_cqe_count].res = g_cqe_res;
    g_cqe_count++;
  }
  g_sqe_alloc = 0;
  return (int)n;
}

static inline int io_uring_wait_cqe(struct io_uring* ring, struct io_uring_cqe** cqe_ptr) {
  (void)ring;
  if (g_wait_calls >= g_max_wait_calls) {
    /* Fail fast if the caller spins indefinitely on a fatal error. */
    _exit(99);
  }
  int idx = g_wait_calls++;
  if (idx < g_wait_result_count && g_wait_results[idx] < 0) {
    *cqe_ptr = NULL;
    return g_wait_results[idx];
  }
  if (g_cqe_head >= g_cqe_count) {
    *cqe_ptr = NULL;
    return -EIO;
  }
  *cqe_ptr = &g_cqes[g_cqe_head];
  return 0;
}

static inline uint64_t io_uring_cqe_get_data64(const struct io_uring_cqe* cqe) {
  return cqe->user_data;
}

static inline void io_uring_cqe_seen(struct io_uring* ring, struct io_uring_cqe* cqe) {
  (void)ring;
  (void)cqe;
  if (g_cqe_head < g_cqe_count) g_cqe_head++;
}

static inline void io_uring_cq_advance(struct io_uring* ring, unsigned nr) {
  (void)ring;
  g_cqe_head += nr;
}

#define io_uring_for_each_cqe(ring, head, cqe)                                    \
  for ((head) = g_cqe_head; (head) < g_cqe_count && (((cqe) = &g_cqes[(head)]), 1); \
       (head)++)

#endif
"""

_BOUNCE_HARNESS_C = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define IO_ALIGNMENT 4096

typedef int cudaError_t;
typedef void* cudaStream_t;
#define cudaSuccess 0
#define cudaErrorInitializationError 3
#define cudaMemcpyHostToDevice 1
#define cudaStreamNonBlocking 1
#define cudaHostRegisterDefault 0

static pthread_mutex_t g_cuda_stub_mu = PTHREAD_MUTEX_INITIALIZER;
static __thread int g_current_device = 0;
static int g_set_device_calls = 0;
static int g_set_device_history[32];
static cudaError_t g_set_device_rc = cudaSuccess;
static int g_stream_sync_calls = 0;
static int g_stream_sync_fail_call = 0;
static cudaError_t g_stream_sync_rc = cudaSuccess;
static int g_stream_destroy_calls = 0;
static int g_host_register_calls = 0;
static int g_host_register_device = -1;
static cudaError_t g_host_register_rc = cudaSuccess;
static int g_stream_create_calls = 0;
static int g_stream_create_device = -1;
static cudaError_t g_stream_create_rc = cudaSuccess;
static int g_host_unregister_calls = 0;
static int g_host_unregister_device = -1;
static cudaError_t g_host_unregister_rc = cudaSuccess;

static void cuda_stub_reset(int initial_device) {
  pthread_mutex_lock(&g_cuda_stub_mu);
  g_current_device = initial_device;
  g_set_device_calls = 0;
  memset(g_set_device_history, 0, sizeof(g_set_device_history));
  g_set_device_rc = cudaSuccess;
  g_stream_sync_calls = 0;
  g_stream_sync_fail_call = 0;
  g_stream_sync_rc = cudaSuccess;
  g_stream_destroy_calls = 0;
  g_host_register_calls = 0;
  g_host_register_device = -1;
  g_host_register_rc = cudaSuccess;
  g_stream_create_calls = 0;
  g_stream_create_device = -1;
  g_stream_create_rc = cudaSuccess;
  g_host_unregister_calls = 0;
  g_host_unregister_device = -1;
  g_host_unregister_rc = cudaSuccess;
  pthread_mutex_unlock(&g_cuda_stub_mu);
}

static const char* cudaGetErrorString(cudaError_t s) {
  return s == 0 ? "ok" : "err";
}
static cudaError_t cudaGetDevice(int* d) {
  *d = g_current_device;
  return cudaSuccess;
}
static cudaError_t cudaSetDevice(int d) {
  pthread_mutex_lock(&g_cuda_stub_mu);
  if (g_set_device_calls < 32) g_set_device_history[g_set_device_calls] = d;
  g_set_device_calls++;
  cudaError_t rc = g_set_device_rc;
  pthread_mutex_unlock(&g_cuda_stub_mu);
  if (rc != cudaSuccess) return rc;
  g_current_device = d;
  return cudaSuccess;
}
static cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  (void)s;
  pthread_mutex_lock(&g_cuda_stub_mu);
  g_stream_sync_calls++;
  cudaError_t rc = cudaSuccess;
  if (g_stream_sync_rc != cudaSuccess &&
      (g_stream_sync_fail_call == 0 || g_stream_sync_calls == g_stream_sync_fail_call))
    rc = g_stream_sync_rc;
  pthread_mutex_unlock(&g_cuda_stub_mu);
  return rc;
}
static cudaError_t cudaStreamDestroy(cudaStream_t s) {
  (void)s;
  pthread_mutex_lock(&g_cuda_stub_mu);
  g_stream_destroy_calls++;
  pthread_mutex_unlock(&g_cuda_stub_mu);
  return cudaSuccess;
}
static cudaError_t cudaHostUnregister(void* p) {
  (void)p;
  pthread_mutex_lock(&g_cuda_stub_mu);
  g_host_unregister_calls++;
  g_host_unregister_device = g_current_device;
  cudaError_t rc = g_host_unregister_rc;
  pthread_mutex_unlock(&g_cuda_stub_mu);
  return rc;
}
static cudaError_t cudaHostRegister(void* p, size_t n, unsigned f) {
  (void)p;
  (void)n;
  (void)f;
  pthread_mutex_lock(&g_cuda_stub_mu);
  g_host_register_calls++;
  g_host_register_device = g_current_device;
  cudaError_t rc = g_host_register_rc;
  pthread_mutex_unlock(&g_cuda_stub_mu);
  return rc;
}
static cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned f) {
  (void)f;
  pthread_mutex_lock(&g_cuda_stub_mu);
  g_stream_create_calls++;
  g_stream_create_device = g_current_device;
  cudaError_t rc = g_stream_create_rc;
  pthread_mutex_unlock(&g_cuda_stub_mu);
  if (rc != cudaSuccess) return rc;
  *s = (cudaStream_t)(uintptr_t)0x1;
  return cudaSuccess;
}
static cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, int kind,
                                   cudaStream_t s) {
  (void)dst;
  (void)src;
  (void)n;
  (void)kind;
  (void)s;
  return cudaSuccess;
}
static cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, int kind, cudaStream_t s) {
  (void)dst;
  (void)dpitch;
  (void)src;
  (void)spitch;
  (void)width;
  (void)height;
  (void)kind;
  (void)s;
  return cudaSuccess;
}

typedef struct {
  char message[512];
} failure_t;

static bool cuda_ok(cudaError_t status, const char* operation, failure_t* failure) {
  if (status == cudaSuccess) return true;
  snprintf(failure->message, sizeof(failure->message), "%s: %s", operation,
           cudaGetErrorString(status));
  return false;
}

typedef struct {
  int fd;
  int64_t offset, bytes;
  char* destination;
  bool expand_bf16;
  bool host_copy;
  int64_t rows, source_stride, destination_stride;
} read_job_t;

static bool validate_direct_range(int fd, int64_t offset, int64_t bytes, failure_t* failure) {
  (void)fd;
  (void)offset;
  (void)bytes;
  (void)failure;
  return true;
}

#include "_bounce.c"

static void run_fatal_case(int err_code) {
  stub_reset();
  cuda_stub_reset(0);
  failure_t failure = {{0}};
  bounce_ring_t* ring = bounce_create(0, 4, &failure);
  assert(ring != NULL);
  assert(ring->ring_ready);

  g_wait_results[0] = err_code;
  g_wait_result_count = 1;
  g_max_wait_calls = 3;

  char dst[4096];
  read_job_t job = {
      .fd = 3,
      .offset = 0,
      .bytes = 4096,
      .destination = dst,
      .expand_bf16 = false,
      .host_copy = false,
      .rows = 1,
      .source_stride = 4096,
      .destination_stride = 4096,
  };
  bool ok = bounce_execute(ring, &job, 1, &failure);
  assert(!ok);
  assert(g_wait_calls == 1);
  assert(ring->poisoned);
  assert(ring->unsafe);
  assert(!ring->ring_ready);
  assert(g_exit_calls == 1);
  assert(strstr(failure.message, "io_uring bounce wait:") != NULL);

  /* Subsequent execute rejects the poisoned ring cleanly without touching liburing. */
  failure_t second = {{0}};
  assert(!bounce_execute(ring, &job, 1, &second));
  assert(g_wait_calls == 1);
  assert(g_exit_calls == 1);

  /* Undrained DMA keeps ring->buffers pinned and retained across bounce_release. */
  char* retained_buffers = ring->buffers;
  bounce_release(ring);
  assert(g_exit_calls == 1);
  assert(g_host_unregister_calls == 0);
  free(retained_buffers);
}

static void run_retry_then_succeed_case(void) {
  stub_reset();
  cuda_stub_reset(0);
  failure_t failure = {{0}};
  bounce_ring_t* ring = bounce_create(0, 4, &failure);
  assert(ring != NULL);

  g_wait_results[0] = -EINTR;
  g_wait_results[1] = -EAGAIN;
  g_wait_results[2] = 0;
  g_wait_result_count = 3;
  g_max_wait_calls = 5;

  char dst[4096];
  read_job_t job = {
      .fd = 3,
      .offset = 0,
      .bytes = 4096,
      .destination = dst,
      .expand_bf16 = false,
      .host_copy = false,
      .rows = 1,
      .source_stride = 4096,
      .destination_stride = 4096,
  };
  bool ok = bounce_execute(ring, &job, 1, &failure);
  assert(ok);
  assert(g_wait_calls == 3);
  assert(!ring->poisoned);
  assert(!ring->unsafe);
  assert(ring->ring_ready);
  assert(g_exit_calls == 0);
  bounce_release(ring);
  assert(g_exit_calls == 1);
  assert(g_host_unregister_calls == 1);
}

static void run_bounce_create_device_scoping_cases(void) {
  /* 1. bounce_create on device 1 registers & creates stream on device 1 and restores device 0. */
  stub_reset();
  cuda_stub_reset(0);
  failure_t failure = {{0}};
  bounce_ring_t* ring = bounce_create(1, 4, &failure);
  assert(ring != NULL);
  assert(g_host_register_calls == 1);
  assert(g_host_register_device == 1);
  assert(g_stream_create_calls == 1);
  assert(g_stream_create_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls >= 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  bounce_release(ring);
  assert(g_host_unregister_calls == 1);
  assert(g_host_unregister_device == 1);
  assert(g_current_device == 0);

  /* 2. bounce_create on cudaSetDevice error makes no spurious restore and no CUDA teardown. */
  stub_reset();
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  failure = (failure_t){{0}};
  assert(bounce_create(1, 4, &failure) == NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  assert(g_host_register_calls == 0);
  assert(g_stream_create_calls == 0);
  assert(g_host_unregister_calls == 0);
  assert(g_current_device == 0);

  /* 3. bounce_create on cudaStreamCreateWithFlags error restores device 0 and unregisters host. */
  stub_reset();
  cuda_stub_reset(0);
  g_stream_create_rc = cudaErrorInitializationError;
  failure = (failure_t){{0}};
  assert(bounce_create(1, 4, &failure) == NULL);
  assert(g_host_register_calls == 1);
  assert(g_host_register_device == 1);
  assert(g_stream_create_calls == 1);
  assert(g_host_unregister_calls == 1);
  assert(g_host_unregister_device == 1);
  assert(g_current_device == 0);
}

static void run_bounce_worker_and_execute_sync_failure_cases(void) {
  char dst[4096];
  read_job_t job = {
      .fd = 3,
      .offset = 0,
      .bytes = 4096,
      .destination = dst,
      .expand_bf16 = false,
      .host_copy = false,
      .rows = 1,
      .source_stride = 4096,
      .destination_stride = 4096,
  };

  /* 1. bounce_copy_worker cudaStreamSynchronize failure marks ring->unsafe and retains buffers. */
  stub_reset();
  cuda_stub_reset(0);
  failure_t failure = {{0}};
  bounce_ring_t* ring = bounce_create(0, 4, &failure);
  assert(ring != NULL);
  g_stream_sync_rc = cudaErrorInitializationError;
  g_stream_sync_fail_call = 1; /* fails inside bounce_copy_worker */
  assert(!bounce_execute(ring, &job, 1, &failure));
  assert(ring->poisoned);
  assert(ring->unsafe);
  assert(strstr(failure.message, "complete checkpoint ring copy") != NULL);
  char* retained = ring->buffers;
  bounce_release(ring);
  assert(g_host_unregister_calls == 0);
  free(retained);

  /* 2. bounce_execute final cudaStreamSynchronize failure marks ring->unsafe & retains buffers. */
  stub_reset();
  cuda_stub_reset(0);
  failure = (failure_t){{0}};
  ring = bounce_create(0, 4, &failure);
  assert(ring != NULL);
  g_stream_sync_rc = cudaErrorInitializationError;
  g_stream_sync_fail_call = 2; /* worker sync #1 succeeds; execute final sync #2 fails */
  assert(!bounce_execute(ring, &job, 1, &failure));
  assert(ring->poisoned);
  assert(ring->unsafe);
  assert(strstr(failure.message, "complete checkpoint metadata copies") != NULL);
  retained = ring->buffers;
  bounce_release(ring);
  assert(g_host_unregister_calls == 0);
  free(retained);

  /* 3. bounce_release on cudaSetDevice failure makes no spurious restore and retains buffers. */
  stub_reset();
  cuda_stub_reset(0);
  failure = (failure_t){{0}};
  ring = bounce_create(1, 4, &failure);
  assert(ring != NULL);
  /* Wait for the copier worker's startup cudaSetDevice(1) before resetting counters. */
  for (;;) {
    pthread_mutex_lock(&g_cuda_stub_mu);
    int calls = g_set_device_calls;
    pthread_mutex_unlock(&g_cuda_stub_mu);
    if (calls >= 3) break;
    usleep(1000);
  }
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  retained = ring->buffers;
  bounce_release(ring);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  assert(g_stream_sync_calls == 0);
  assert(g_stream_destroy_calls == 0);
  assert(g_host_unregister_calls == 0);
  free(retained);
}

int main(void) {
  run_fatal_case(-EIO);
  run_fatal_case(-EBADF);
  run_retry_then_succeed_case();
  run_bounce_create_device_scoping_cases();
  run_bounce_worker_and_execute_sync_failure_cases();
  return 0;
}
"""

_PLE_HARNESS_C = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Minimal CPython API stubs so _ple_reader.c compiles standalone with -Werror. */
typedef ssize_t Py_ssize_t;
typedef struct _pyobj {
  void* ptr;
  const char* name;
  Py_ssize_t len;
} PyObject;
#define PY_SSIZE_T_MAX SSIZE_MAX

static PyObject g_none_obj = {NULL, "None", 0};
static PyObject g_exc_runtime = {NULL, "RuntimeError", 0};
static PyObject g_exc_value = {NULL, "ValueError", 0};
static PyObject g_exc_overflow = {NULL, "OverflowError", 0};
#define Py_None (&g_none_obj)
#define PyExc_RuntimeError (&g_exc_runtime)
#define PyExc_ValueError (&g_exc_value)
#define PyExc_OverflowError (&g_exc_overflow)
#define Py_RETURN_NONE return Py_None
#define Py_BEGIN_ALLOW_THREADS {
#define Py_END_ALLOW_THREADS }

typedef struct {
  void* buf;
  Py_ssize_t len;
  PyObject* obj;
} Py_buffer;
#define PyBUF_CONTIG_RO 0
#define PyBUF_CONTIG 1

static char g_last_py_err[512];
static PyObject* g_last_py_exc = NULL;

static PyObject* PyErr_Format(PyObject* exc, const char* fmt, ...) {
  g_last_py_exc = exc;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(g_last_py_err, sizeof(g_last_py_err), fmt, ap);
  va_end(ap);
  return NULL;
}
static PyObject* PyErr_NoMemory(void) {
  return PyErr_Format(PyExc_RuntimeError, "no memory");
}
static void PyErr_SetString(PyObject* exc, const char* msg) {
  g_last_py_exc = exc;
  snprintf(g_last_py_err, sizeof(g_last_py_err), "%s", msg);
}
static PyObject* PyCapsule_New(void* ptr, const char* name, void (*destructor)(PyObject*)) {
  (void)destructor;
  PyObject* cap = calloc(1, sizeof(*cap));
  cap->ptr = ptr;
  cap->name = name;
  return cap;
}
static void* PyCapsule_GetPointer(PyObject* cap, const char* name) {
  (void)name;
  return cap ? cap->ptr : NULL;
}
static int PyObject_GetBuffer(PyObject* obj, Py_buffer* view, int flags) {
  (void)flags;
  if (!obj || !obj->ptr) return -1;
  view->buf = obj->ptr;
  view->len = obj->len;
  view->obj = obj;
  return 0;
}
static int PyBuffer_IsContiguous(const Py_buffer* view, char order) {
  (void)view;
  (void)order;
  return 1;
}
static void PyBuffer_Release(Py_buffer* view) {
  (void)view;
}
static PyObject* Py_BuildValue(const char* fmt, ...) {
  (void)fmt;
  return Py_None;
}

/* Intercept PyArg_ParseTuple for py_ple_reader_add ("OLsLp") and py_ple_reader_run ("OOOOL"). */
static struct {
  PyObject* capsule;
  long long shard;
  const char* path;
  long long offset;
  int scale;
} g_add_args;

static struct {
  PyObject* capsule;
  PyObject* ids;
  PyObject* weights;
  PyObject* scales;
  long long count;
} g_run_args;

static int PyArg_ParseTuple(PyObject* args, const char* fmt, ...) {
  (void)args;
  va_list ap;
  va_start(ap, fmt);
  if (strcmp(fmt, "OLsLp") == 0) {
    *va_arg(ap, PyObject**) = g_add_args.capsule;
    *va_arg(ap, long long*) = g_add_args.shard;
    *va_arg(ap, const char**) = g_add_args.path;
    *va_arg(ap, long long*) = g_add_args.offset;
    *va_arg(ap, int*) = g_add_args.scale;
    va_end(ap);
    return 1;
  }
  if (strcmp(fmt, "OOOOL") == 0) {
    *va_arg(ap, PyObject**) = g_run_args.capsule;
    *va_arg(ap, PyObject**) = g_run_args.ids;
    *va_arg(ap, PyObject**) = g_run_args.weights;
    *va_arg(ap, PyObject**) = g_run_args.scales;
    *va_arg(ap, long long*) = g_run_args.count;
    va_end(ap);
    return 1;
  }
  va_end(ap);
  return 0;
}

typedef struct {
  char message[512];
} failure_t;

static void system_error(failure_t* failure, const char* operation) {
  snprintf(failure->message, sizeof(failure->message), "%s: %s", operation, strerror(errno));
}

#include <fcntl.h>
static int harness_open_compat(const char* path, int flags) {
  int fd = open(path, flags);
  if (fd < 0 && errno == EINVAL && (flags & O_DIRECT)) {
    fd = open(path, flags & ~O_DIRECT);
  }
  return fd;
}
#define open(path, flags) harness_open_compat((path), (flags))

#include "_ple_reader.c"
#undef open

static ple_reader_t* make_reader(void) {
  ple_reader_t* reader = calloc(1, sizeof(*reader));
  assert(reader != NULL);
  assert(pthread_mutex_init(&reader->api_mutex, NULL) == 0);
  reader->plan.shard_rows = 4;
  reader->plan.padded_rows = 8;
  reader->plan.tp_start = 0;
  reader->plan.tp_end = 8;
  reader->plan.weight_bytes = 64;
  reader->plan.scale_bytes = 0;
  reader->plan.max_lookups = 4;
  reader->plan.capacity = 16;
  reader->slots_count = 4;
  reader->slots = calloc(4, sizeof(*reader->slots));
  reader->plan.fragments = calloc(16, sizeof(*reader->plan.fragments));
  reader->plan.jobs = calloc(16, sizeof(*reader->plan.jobs));
  assert(posix_memalign((void**)&reader->buffers, PLE_BLOCK, 4 * PLE_READ_MAX) == 0);
  for (unsigned i = 0; i < 4; i++) reader->slots[i].buffer = reader->buffers + i * PLE_READ_MAX;
  assert(io_uring_queue_init(4, &reader->ring, 0) == 0);
  reader->ring_ready = true;
  reader->iovecs = calloc(4, sizeof(*reader->iovecs));
  reader->free_slots = calloc(4, sizeof(*reader->free_slots));
  return reader;
}

static void setup_one_job(ple_reader_t* reader) {
  reader->plan.failure.message[0] = 0;
  reader->plan.fragment_count = 0;
  reader->plan.job_count = 1;
  reader->plan.jobs[0] = (ple_job_t){
      .file = 0,
      .begin = 0,
      .end = 0,
      .offset = 0,
      .length = 4096,
      .expected = 4096,
  };
}

static void test_fatal_wait_and_post_poison_add(const char* source_path, int err_code) {
  stub_reset();
  ple_reader_t* reader = make_reader();
  PyObject* capsule = PyCapsule_New(reader, PLE_CAPSULE, NULL);

  /* Register initial source shard 0 cleanly. */
  g_add_args.capsule = capsule;
  g_add_args.shard = 0;
  g_add_args.path = source_path;
  g_add_args.offset = 0;
  g_add_args.scale = 0;
  assert(py_ple_reader_add(NULL, NULL) == Py_None);
  assert(reader->files_registered);
  assert(g_register_files_calls == 1);
  assert(g_unregister_files_calls == 0);

  /* Trigger fatal io_uring_wait_cqe error during ple_uring_run. */
  setup_one_job(reader);
  g_wait_results[0] = err_code;
  g_wait_result_count = 1;
  g_max_wait_calls = 3;
  ple_uring_run(reader);
  assert(g_wait_calls == 1);
  assert(reader->poisoned);
  assert(reader->unsafe);
  assert(!reader->ring_ready);
  assert(!reader->files_registered);
  assert(g_exit_calls == 1);
  assert(strstr(reader->plan.failure.message, "io_uring completion wait:") != NULL);

  /* Subsequent py_ple_reader_add and py_ple_reader_run MUST fail closed without touching the ring. */
  int reg_before = g_register_files_calls;
  int unreg_before = g_unregister_files_calls;
  g_last_py_exc = NULL;
  g_last_py_err[0] = 0;
  g_add_args.shard = 1;
  assert(py_ple_reader_add(NULL, NULL) == NULL);
  assert(g_last_py_exc == PyExc_RuntimeError);
  assert(strstr(g_last_py_err, "unusable") != NULL);
  assert(g_register_files_calls == reg_before);
  assert(g_unregister_files_calls == unreg_before);
  assert(ple_register_files(&reader->plan, reader) == -EIO);
  assert(g_register_files_calls == reg_before);
  assert(g_unregister_files_calls == unreg_before);

  int64_t ids_buf[1] = {0};
  char weights_buf[64] = {0};
  PyObject ids_obj = {ids_buf, "ids", sizeof(ids_buf)};
  PyObject weights_obj = {weights_buf, "weights", sizeof(weights_buf)};
  g_run_args.capsule = capsule;
  g_run_args.ids = &ids_obj;
  g_run_args.weights = &weights_obj;
  g_run_args.scales = Py_None;
  g_run_args.count = 1;
  g_last_py_exc = NULL;
  g_last_py_err[0] = 0;
  assert(py_ple_reader_run(NULL, NULL) == NULL);
  assert(g_last_py_exc == PyExc_RuntimeError);
  assert(strstr(g_last_py_err, "unusable") != NULL);
  assert(g_wait_calls == 1);

  /* Undrained DMA retains reader->buffers across ple_release; sentinel remains readable. */
  char* retained_buffers = reader->buffers;
  retained_buffers[0] = 0x5A;
  ple_release(reader);
  assert(g_exit_calls == 1);
  assert(retained_buffers[0] == 0x5A);
  free(retained_buffers);
  free(capsule);
}

static void test_register_failure_poisons_subsequent_add(const char* source_path) {
  stub_reset();
  ple_reader_t* reader = make_reader();
  PyObject* capsule = PyCapsule_New(reader, PLE_CAPSULE, NULL);

  g_register_files_rc = -ENOMEM;
  g_add_args.capsule = capsule;
  g_add_args.shard = 0;
  g_add_args.path = source_path;
  g_add_args.offset = 0;
  g_add_args.scale = 0;
  assert(py_ple_reader_add(NULL, NULL) == NULL);
  assert(reader->poisoned);
  assert(!reader->unsafe);
  assert(g_register_files_calls == 1);
  assert(reader->plan.file_count == 0);
  assert(reader->plan.source_count == 0);

  /* A second py_ple_reader_add must NOT retry io_uring_register_files on the poisoned ring. */
  g_register_files_rc = 0;
  g_add_args.shard = 1;
  assert(py_ple_reader_add(NULL, NULL) == NULL);
  assert(g_register_files_calls == 1);
  assert(g_unregister_files_calls == 0);

  ple_release(reader);
  assert(g_exit_calls == 1);
  free(capsule);
}

static void test_retry_eintr_eagain_succeeds(void) {
  stub_reset();
  ple_reader_t* reader = make_reader();
  setup_one_job(reader);
  g_wait_results[0] = -EINTR;
  g_wait_results[1] = -EAGAIN;
  g_wait_results[2] = 0;
  g_wait_result_count = 3;
  g_max_wait_calls = 5;

  ple_uring_run(reader);
  assert(g_wait_calls == 3);
  assert(!reader->poisoned);
  assert(!reader->unsafe);
  assert(reader->ring_ready);
  assert(g_exit_calls == 0);
  assert(reader->plan.failure.message[0] == 0);
  ple_release(reader);
  assert(g_exit_calls == 1);
}

int main(int argc, char** argv) {
  (void)py_ple_reader;
  (void)py_ple_reader_stats;
  assert(argc == 2);
  test_fatal_wait_and_post_poison_add(argv[1], -EIO);
  test_fatal_wait_and_post_poison_add(argv[1], -EBADF);
  test_register_failure_poisons_subsequent_add(argv[1]);
  test_retry_eintr_eagain_succeeds();
  return 0;
}
"""


def _find_c99_compiler() -> list[str]:
    compiler = shlex.split(os.environ.get("CC", "cc"))
    if not compiler or not shutil.which(compiler[0]):
        pytest.skip("C99 compiler (CC or cc) is not available")
    compiler[0] = shutil.which(compiler[0]) or compiler[0]
    return compiler


def _compile_and_run(
    tmp_path: Path, name: str, source: str, run_args: list[str] | None = None
) -> None:
    if os.name == "nt":
        pytest.skip("io_uring loader C sources are Linux-only")
    compiler = _find_c99_compiler()
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir(exist_ok=True)
    (stub_dir / "liburing.h").write_text(_LIBURING_STUB_H, encoding="utf-8")
    src_path = tmp_path / f"{name}.c"
    bin_path = tmp_path / name
    src_path.write_text(source, encoding="utf-8")
    cmd = [
        *compiler,
        "-O2",
        "-std=c99",
        "-pthread",
        "-D_FILE_OFFSET_BITS=64",
        "-DB12X_HAVE_LIBURING=1",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{stub_dir}",
        f"-I{_LOADER_DIR}",
        str(src_path),
        "-o",
        str(bin_path),
    ]
    build = subprocess.run(cmd, capture_output=True, text=True)
    assert build.returncode == 0, f"failed to build {name}:\n{build.stderr}"
    run = subprocess.run(
        [str(bin_path), *(run_args or [])],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert run.returncode == 0, (
        f"{name} failed (rc={run.returncode}):\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


def test_bounce_wait_cqe_fatal_error_breaks_and_poisons(tmp_path: Path) -> None:
    _compile_and_run(tmp_path, "test_bounce_wait", _BOUNCE_HARNESS_C)


def test_ple_reader_wait_cqe_fatal_error_and_poisoned_add(tmp_path: Path) -> None:
    source_file = tmp_path / "ple_shard.bin"
    source_file.write_bytes(bytes(8192))
    _compile_and_run(
        tmp_path, "test_ple_wait_poison", _PLE_HARNESS_C, [str(source_file)]
    )


_ROW_PLAN_ROLLBACK_HARNESS_C = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define PY_SSIZE_T_MAX ((int64_t)(SIZE_MAX >> 1))

typedef struct {
  char message[512];
} failure_t;

static void system_error(failure_t* failure, const char* operation) {
  snprintf(failure->message, sizeof(failure->message), "%s: %s", operation, strerror(errno));
}

static int harness_open_compat(const char* path, int flags) {
  int fd = open(path, flags);
  if (fd < 0 && errno == EINVAL && (flags & O_DIRECT)) {
    fd = open(path, flags & ~O_DIRECT);
  }
  return fd;
}
#define open(path, flags) harness_open_compat((path), (flags))

#include "_row_plan.h"
#undef open

typedef struct {
  int next_rc;
  const char* custom_message;
  int calls;
  int last_fd;
  size_t last_file_count;
} reg_mock_t;

static int mock_register_files(ple_plan_t* plan, void* owner) {
  reg_mock_t* m = (reg_mock_t*)owner;
  m->calls++;
  m->last_file_count = plan->file_count;
  assert(plan->file_count > 0);
  m->last_fd = plan->files[plan->file_count - 1].fd;
  assert(m->last_fd >= 0);
  assert(fcntl(m->last_fd, F_GETFD) >= 0);
  if (m->custom_message) {
    snprintf(plan->failure.message, sizeof(plan->failure.message), "%s", m->custom_message);
  }
  return m->next_rc;
}

static void assert_fd_closed(int fd) {
  errno = 0;
  assert(fcntl(fd, F_GETFD) == -1);
  assert(errno == EBADF);
}

int main(int argc, char** argv) {
  assert(argc == 3);
  const char* path0 = argv[1];
  const char* path1 = argv[2];

  ple_plan_t plan;
  memset(&plan, 0, sizeof(plan));
  assert(ple_plan_init(&plan, 4, 8, 0, 8, 64, 0, 4) == 0);

  /* 1. Failed register_files (-ENOMEM) rolls back file_count, closes fd, and allows retry
   *    on the exact same (st_dev, st_ino) to re-invoke register_files instead of skipping it. */
  reg_mock_t mock = {.next_rc = -ENOMEM, .custom_message = NULL, .calls = 0, .last_fd = -1};
  int rc = ple_add_source(&plan, 0, path0, 0, false, mock_register_files, &mock);
  assert(rc == EIO);
  assert(mock.calls == 1);
  assert(mock.last_file_count == 1);
  assert(plan.file_count == 0);
  assert(plan.source_count == 0);
  assert_fd_closed(mock.last_fd);
  assert(strstr(plan.failure.message, "row file registration failed:") != NULL);

  /* 2. Failed register_files that populates a specific plan->failure.message (as _gds_reader.c
   *    does for cuFileHandleRegister) preserves that message and still rolls back. */
  plan.failure.message[0] = 0;
  mock.next_rc = -EIO;
  mock.custom_message = "cuFileHandleRegister (direct GDS required): mocked error";
  rc = ple_add_source(&plan, 0, path0, 0, false, mock_register_files, &mock);
  assert(rc == EIO);
  assert(mock.calls == 2);
  assert(plan.file_count == 0);
  assert(plan.source_count == 0);
  assert_fd_closed(mock.last_fd);
  assert(strcmp(plan.failure.message,
                "cuFileHandleRegister (direct GDS required): mocked error") == 0);

  /* 3. INT_MIN return from register_files does not invoke signed overflow UB and rolls back. */
  plan.failure.message[0] = 0;
  mock.next_rc = INT_MIN;
  mock.custom_message = NULL;
  rc = ple_add_source(&plan, 0, path0, 0, false, mock_register_files, &mock);
  assert(rc == EIO);
  assert(mock.calls == 3);
  assert(plan.file_count == 0);
  assert_fd_closed(mock.last_fd);

  /* 4. Retry on same path0 now succeeds and invokes register_files again. */
  plan.failure.message[0] = 0;
  mock.next_rc = 0;
  rc = ple_add_source(&plan, 0, path0, 0, false, mock_register_files, &mock);
  assert(rc == 0);
  assert(mock.calls == 4);
  assert(plan.file_count == 1);
  assert(plan.source_count == 1);
  int fd0 = plan.files[0].fd;
  assert(fcntl(fd0, F_GETFD) >= 0);

  /* 5. Adding distinct path1 fails register_files: file 0 stays open & intact, file 1 rolls back
   *    and closes its fd, and subsequent retry on path1 re-invokes register_files and succeeds. */
  mock.next_rc = -ENOMEM;
  rc = ple_add_source(&plan, 1, path1, 0, false, mock_register_files, &mock);
  assert(rc == EIO);
  assert(mock.calls == 5);
  assert(plan.file_count == 1);
  assert(plan.source_count == 1);
  assert(plan.files[0].fd == fd0);
  assert(fcntl(fd0, F_GETFD) >= 0);
  assert_fd_closed(mock.last_fd);

  plan.failure.message[0] = 0;
  mock.next_rc = 0;
  rc = ple_add_source(&plan, 1, path1, 0, false, mock_register_files, &mock);
  assert(rc == 0);
  assert(mock.calls == 6);
  assert(plan.file_count == 2);
  assert(plan.source_count == 2);
  int fd1 = plan.files[1].fd;
  assert(fcntl(fd1, F_GETFD) >= 0);

  ple_plan_release(&plan);
  assert_fd_closed(fd0);
  assert_fd_closed(fd1);
  return 0;
}
"""


def test_ple_add_source_rolls_back_on_register_files_failure(tmp_path: Path) -> None:
    shard0 = tmp_path / "shard0.bin"
    shard1 = tmp_path / "shard1.bin"
    shard0.write_bytes(bytes(8192))
    shard1.write_bytes(bytes(8192))
    _compile_and_run(
        tmp_path,
        "test_row_plan_rollback",
        _ROW_PLAN_ROLLBACK_HARNESS_C,
        [str(shard0), str(shard1)],
    )
