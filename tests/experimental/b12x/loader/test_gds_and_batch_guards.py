"""C99 fault-injection tests for b12x loader GDS/batch device restoration and locking."""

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

_FAKE_HEADERS: dict[str, str] = {
    "Python.h": r"""
#ifndef FAKE_PYTHON_H
#define FAKE_PYTHON_H
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

typedef struct _pyobj {
  void* ptr;
  const char* name;
  long long ival;
  void (*destructor)(struct _pyobj*);
  int heap_owned;
} PyObject;
typedef ssize_t Py_ssize_t;
#define PY_SSIZE_T_MAX SSIZE_MAX
#define METH_VARARGS 1
#define METH_O 2
#define METH_NOARGS 4
#define PyModuleDef_HEAD_INIT 0
#define PyMODINIT_FUNC PyObject*

typedef struct {
  const char* ml_name;
  void* ml_meth;
  int ml_flags;
  const char* ml_doc;
} PyMethodDef;

typedef struct {
  int m_base;
  const char* m_name;
  Py_ssize_t m_size;
  PyMethodDef* m_methods;
} PyModuleDef;

static PyObject g_none_obj = {NULL, "None", 0, NULL, 0};
static PyObject g_exc_runtime = {NULL, "RuntimeError", 0, NULL, 0};
static PyObject g_exc_value = {NULL, "ValueError", 0, NULL, 0};
#define Py_None (&g_none_obj)
#define PyExc_RuntimeError (&g_exc_runtime)
#define PyExc_ValueError (&g_exc_value)
#define PyExc_OverflowError (&g_exc_value)
#define Py_RETURN_NONE return Py_None
#define Py_BEGIN_ALLOW_THREADS {
#define Py_END_ALLOW_THREADS }
static inline void Py_DECREF(PyObject* o) {
  if (!o) return;
  if (o->destructor) o->destructor(o);
  if (o->heap_owned) free(o);
}
static inline void Py_XDECREF(PyObject* o) {
  if (o) Py_DECREF(o);
}

typedef struct {
  void* buf;
  Py_ssize_t len;
  PyObject* obj;
} Py_buffer;
#define PyBUF_CONTIG_RO 0
#define PyBUF_CONTIG 1

static __thread char g_last_py_err[512];
static __thread PyObject* g_last_py_exc = NULL;

static inline PyObject* PyErr_Format(PyObject* exc, const char* fmt, ...) {
  g_last_py_exc = exc;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(g_last_py_err, sizeof(g_last_py_err), fmt, ap);
  va_end(ap);
  return NULL;
}
static inline PyObject* PyErr_NoMemory(void) {
  return PyErr_Format(PyExc_RuntimeError, "no memory");
}
static inline void PyErr_SetString(PyObject* exc, const char* msg) {
  g_last_py_exc = exc;
  snprintf(g_last_py_err, sizeof(g_last_py_err), "%s", msg);
}
static inline void PyErr_Clear(void) {
  g_last_py_exc = NULL;
  g_last_py_err[0] = 0;
}
static inline PyObject* PyCapsule_New(void* ptr, const char* name, void (*destructor)(PyObject*)) {
  PyObject* cap = calloc(1, sizeof(*cap));
  cap->ptr = ptr;
  cap->name = name;
  cap->destructor = destructor;
  cap->heap_owned = 1;
  return cap;
}
static inline void* PyCapsule_GetPointer(PyObject* cap, const char* name) {
  (void)name;
  return cap ? cap->ptr : NULL;
}
static inline PyObject* PyLong_FromSize_t(size_t v) {
  PyObject* o = calloc(1, sizeof(*o));
  o->ival = (long long)v;
  return o;
}
static inline PyObject* PyLong_FromUnsignedLongLong(unsigned long long v) {
  PyObject* o = calloc(1, sizeof(*o));
  o->ival = (long long)v;
  return o;
}
static inline PyObject* Py_BuildValue(const char* fmt, ...) {
  (void)fmt;
  return Py_None;
}
static inline PyObject* PyModule_Create(PyModuleDef* def) {
  (void)def;
  return Py_None;
}
static inline int PyObject_GetBuffer(PyObject* obj, Py_buffer* view, int flags) {
  (void)flags;
  view->buf = obj ? obj->ptr : NULL;
  view->len = obj ? (Py_ssize_t)obj->ival : 0;
  view->obj = obj;
  return 0;
}
static inline void PyBuffer_Release(Py_buffer* view) { (void)view; }

static int g_parse_args_fn(PyObject* args, const char* fmt, va_list ap);
static int PyArg_ParseTuple(PyObject* args, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  int rc = g_parse_args_fn(args, fmt, ap);
  va_end(ap);
  return rc;
}
#endif
""",
    "cuda_runtime_api.h": r"""
#ifndef FAKE_CUDA_RUNTIME_API_H
#define FAKE_CUDA_RUNTIME_API_H
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef int cudaError_t;
typedef int CUresult;
typedef int CUmemorytype;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef void* CUfunction;
typedef void* CUstream;
typedef uint64_t CUdeviceptr;
typedef struct { char reserved[64]; } cudaIpcMemHandle_t;

#define cudaSuccess 0
#define cudaErrorNotReady 600
#define cudaErrorInitializationError 3
#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1
#define CU_MEMORYTYPE_DEVICE 2
#define CU_POINTER_ATTRIBUTE_MEMORY_TYPE 2
#define CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL 9
#define cudaMemcpyHostToDevice 1
#define cudaMemcpyDeviceToDevice 3
#define cudaStreamNonBlocking 1
#define cudaEventDisableTiming 2
#define cudaHostAllocDefault 0
#define cudaHostRegisterDefault 0
#define cudaIpcMemLazyEnablePeerAccess 1
#define cudaMemoryTypeDevice 2

struct cudaPointerAttributes {
  int type;
  int device;
};

static __thread int g_current_device = 0;
static int g_get_device_rc = cudaSuccess;
static int g_set_device_rc = cudaSuccess;
static __thread int g_set_device_calls = 0;
static __thread int g_set_device_history[64];
static int g_fail_malloc_at = -1;
static int g_malloc_calls = 0;
static int g_cuda_free_calls = 0;
static int g_cuda_free_host_calls = 0;
static int g_host_unregister_rc = cudaSuccess;
static int g_host_unregister_calls = 0;
static int g_stream_destroy_calls = 0;
static int g_event_sync_rc = cudaSuccess;
static __thread int g_event_sync_device = -1;
static __thread int g_event_sync_calls = 0;
static int g_event_destroy_calls = 0;
static size_t g_func_param_count = 4;
static __thread int g_func_param_device = -1;
static __thread int g_func_param_calls = 0;
static __thread int g_pointer_attr_device = -1;
static __thread int g_pointer_attr_calls = 0;
static __thread int g_addr_range_device = -1;
static __thread int g_addr_range_calls = 0;
static int g_stream_sync_sleep_us = 0;
static int g_stream_sync_rc = cudaSuccess;
static __thread int g_stream_sync_device = -1;
static __thread int g_stream_sync_calls = 0;
static int g_memcpy_async_rc = cudaSuccess;
static __thread int g_memcpy_async_device = -1;
static __thread int g_memcpy_async_calls = 0;
static CUfunction g_last_launch_fn = NULL;
static unsigned g_last_launch_grid_x = 0;
static int g_launch_calls = 0;

static void cuda_stub_reset(int initial_device) {
  g_current_device = initial_device;
  g_get_device_rc = cudaSuccess;
  g_set_device_rc = cudaSuccess;
  g_set_device_calls = 0;
  g_fail_malloc_at = -1;
  g_malloc_calls = 0;
  g_cuda_free_calls = 0;
  g_cuda_free_host_calls = 0;
  g_host_unregister_rc = cudaSuccess;
  g_host_unregister_calls = 0;
  g_stream_destroy_calls = 0;
  g_event_sync_rc = cudaSuccess;
  g_event_sync_device = -1;
  g_event_sync_calls = 0;
  g_event_destroy_calls = 0;
  g_func_param_device = -1;
  g_func_param_calls = 0;
  g_pointer_attr_device = -1;
  g_pointer_attr_calls = 0;
  g_addr_range_device = -1;
  g_addr_range_calls = 0;
  g_stream_sync_sleep_us = 0;
  g_stream_sync_rc = cudaSuccess;
  g_stream_sync_device = -1;
  g_stream_sync_calls = 0;
  g_memcpy_async_rc = cudaSuccess;
  g_memcpy_async_device = -1;
  g_memcpy_async_calls = 0;
  g_last_launch_fn = NULL;
  g_last_launch_grid_x = 0;
  g_launch_calls = 0;
}

static inline const char* cudaGetErrorString(cudaError_t s) { return s == 0 ? "ok" : "cuda_err"; }
static inline CUresult cuGetErrorString(CUresult s, const char** p) {
  *p = s == 0 ? "ok" : "cu_err";
  return CUDA_SUCCESS;
}
static inline cudaError_t cudaGetDevice(int* dev) {
  if (g_get_device_rc != cudaSuccess) return g_get_device_rc;
  *dev = g_current_device;
  return cudaSuccess;
}
static inline cudaError_t cudaSetDevice(int dev) {
  if (g_set_device_calls < 64) g_set_device_history[g_set_device_calls] = dev;
  g_set_device_calls++;
  if (g_set_device_rc != cudaSuccess) return g_set_device_rc;
  g_current_device = dev;
  return cudaSuccess;
}
static inline cudaError_t cudaMalloc(void** ptr, size_t size) {
  if (g_fail_malloc_at == g_malloc_calls++) {
    *ptr = NULL;
    return cudaErrorInitializationError;
  }
  *ptr = calloc(1, size ? size : 1);
  return *ptr ? cudaSuccess : cudaErrorInitializationError;
}
static inline cudaError_t cudaFree(void* ptr) {
  __sync_fetch_and_add(&g_cuda_free_calls, 1);
  free(ptr);
  return cudaSuccess;
}
static inline cudaError_t cudaHostAlloc(void** ptr, size_t size, unsigned flags) {
  (void)flags;
  *ptr = calloc(1, size ? size : 1);
  return *ptr ? cudaSuccess : cudaErrorInitializationError;
}
static inline cudaError_t cudaFreeHost(void* ptr) {
  __sync_fetch_and_add(&g_cuda_free_host_calls, 1);
  free(ptr);
  return cudaSuccess;
}
static inline cudaError_t cudaHostRegister(void* p, size_t n, unsigned f) {
  (void)p; (void)n; (void)f; return cudaSuccess;
}
static inline cudaError_t cudaHostUnregister(void* p) {
  (void)p;
  __sync_fetch_and_add(&g_host_unregister_calls, 1);
  return g_host_unregister_rc;
}
static inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned f) {
  (void)f; *s = (cudaStream_t)(uintptr_t)0x10; return cudaSuccess;
}
static inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  (void)s;
  g_stream_sync_device = g_current_device;
  g_stream_sync_calls++;
  if (g_stream_sync_sleep_us > 0) usleep((useconds_t)g_stream_sync_sleep_us);
  return g_stream_sync_rc;
}
static inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
  (void)s;
  __sync_fetch_and_add(&g_stream_destroy_calls, 1);
  return cudaSuccess;
}
static inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned f) {
  (void)f; *e = (cudaEvent_t)(uintptr_t)0x20; return cudaSuccess;
}
static inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
  (void)e; (void)s; return cudaSuccess;
}
static inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
  (void)e;
  g_event_sync_device = g_current_device;
  g_event_sync_calls++;
  return g_event_sync_rc;
}
static inline cudaError_t cudaEventQuery(cudaEvent_t e) { (void)e; return cudaSuccess; }
static inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
  (void)e;
  __sync_fetch_and_add(&g_event_destroy_calls, 1);
  return cudaSuccess;
}
static inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, int k, cudaStream_t st) {
  (void)d; (void)s; (void)n; (void)k; (void)st;
  g_memcpy_async_device = g_current_device;
  g_memcpy_async_calls++;
  return g_memcpy_async_rc;
}
static inline cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp,
                                            size_t w, size_t h, int k, cudaStream_t st) {
  (void)d; (void)dp; (void)s; (void)sp; (void)w; (void)h; (void)k; (void)st; return cudaSuccess;
}
static inline cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes* attr, const void* p) {
  (void)p;
  attr->type = cudaMemoryTypeDevice;
  attr->device = 1;
  return cudaSuccess;
}
static inline CUresult cuPointerGetAttribute(void* data, int attr, CUdeviceptr ptr) {
  (void)ptr;
  g_pointer_attr_device = g_current_device;
  g_pointer_attr_calls++;
  if (attr == CU_POINTER_ATTRIBUTE_MEMORY_TYPE) {
    *(CUmemorytype*)data = CU_MEMORYTYPE_DEVICE;
    return CUDA_SUCCESS;
  }
  if (attr == CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL) {
    *(int*)data = 1;
    return CUDA_SUCCESS;
  }
  return CUDA_ERROR_INVALID_VALUE;
}
static inline CUresult cuMemGetAddressRange(CUdeviceptr* base, size_t* size, CUdeviceptr ptr) {
  g_addr_range_device = g_current_device;
  g_addr_range_calls++;
  *base = ptr;
  *size = 4096;
  return CUDA_SUCCESS;
}
static inline cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* h, void* p) {
  (void)p; memset(h, 0x5A, sizeof(*h)); return cudaSuccess;
}
static inline cudaError_t cudaIpcOpenMemHandle(void** p, cudaIpcMemHandle_t h, unsigned f) {
  (void)h; (void)f; *p = (void*)(uintptr_t)0x80000; return cudaSuccess;
}
static inline cudaError_t cudaIpcCloseMemHandle(void* p) { (void)p; return cudaSuccess; }
static inline CUresult cuFuncGetParamInfo(CUfunction fn, size_t idx, size_t* off, size_t* sz) {
  (void)fn;
  g_func_param_device = g_current_device;
  g_func_param_calls++;
  if (idx >= g_func_param_count) return CUDA_ERROR_INVALID_VALUE;
  *off = idx * sizeof(void*);
  *sz = sizeof(void*);
  return CUDA_SUCCESS;
}
static inline CUresult cuLaunchKernel(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                                      unsigned bx, unsigned by, unsigned bz, unsigned smem,
                                      CUstream st, void** params, void** extra) {
  (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
  (void)smem; (void)st; (void)params; (void)extra;
  g_last_launch_fn = f;
  g_last_launch_grid_x = gx;
  __sync_fetch_and_add(&g_launch_calls, 1);
  return CUDA_SUCCESS;
}
#endif
""",
    "cuda.h": "#ifndef FAKE_CUDA_H\n#define FAKE_CUDA_H\n#include <cuda_runtime_api.h>\n#endif\n",
    "cufile.h": r"""
#ifndef FAKE_CUFILE_H
#define FAKE_CUFILE_H
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include <time.h>

#define CU_FILE_SUCCESS 0
#define CU_FILE_DRIVER_ALREADY_OPEN 1
#define CU_FILE_HANDLE_TYPE_OPAQUE_FD 1
#define CUFILE_BATCH 1
#define CUFILE_READ 1
#define CUFILE_COMPLETE 1
#define CUFILE_PENDING 2
#define CUFILE_WAITING 3

typedef void* CUfileHandle_t;
typedef void* CUfileBatchHandle_t;
typedef struct { int err; int cu_err; } CUfileError_t;
typedef struct { unsigned max_batch_io_size; } CUfileDrvProps_t;
typedef struct { int type; union { int fd; } handle; } CUfileDescr_t;
typedef struct {
  int mode;
  CUfileHandle_t fh;
  int opcode;
  void* cookie;
  union {
    struct {
      void* devPtr_base;
      size_t devPtr_offset;
      int64_t file_offset;
      size_t size;
    } batch;
  } u;
} CUfileIOParams_t;
typedef struct {
  void* cookie;
  int status;
  ssize_t ret;
} CUfileIOEvents_t;

static inline CUfileError_t cuFileGetVersion(int* v) { *v = 1140; return (CUfileError_t){0, 0}; }
static inline CUfileError_t cuFileDriverOpen(void) { return (CUfileError_t){0, 0}; }
static inline CUfileError_t cuFileDriverGetProperties(CUfileDrvProps_t* p) {
  p->max_batch_io_size = 16;
  return (CUfileError_t){0, 0};
}
static inline CUfileError_t cuFileBufRegister(const void* b, size_t l, int f) {
  (void)b; (void)l; (void)f; return (CUfileError_t){0, 0};
}
static int g_buf_deregister_rc = 0;
static int g_buf_deregister_calls = 0;
static int g_handle_deregister_calls = 0;
static int g_handle_register_rc = 0;
static __thread int g_handle_register_device = -1;
static __thread int g_handle_register_calls = 0;
static unsigned g_batch_submitted = 0;
static void* g_batch_cookies[16];
static size_t g_batch_sizes[16];

static inline void cufile_stub_reset(void) {
  g_buf_deregister_rc = 0;
  g_buf_deregister_calls = 0;
  g_handle_deregister_calls = 0;
  g_handle_register_rc = 0;
  g_handle_register_device = -1;
  g_handle_register_calls = 0;
}

static inline CUfileError_t cuFileBufDeregister(const void* b) {
  (void)b;
  __sync_fetch_and_add(&g_buf_deregister_calls, 1);
  return (CUfileError_t){g_buf_deregister_rc, 0};
}
static inline CUfileError_t cuFileHandleRegister(CUfileHandle_t* fh, CUfileDescr_t* d) {
  (void)d;
  g_handle_register_device = g_current_device;
  g_handle_register_calls++;
  if (g_handle_register_rc != 0) return (CUfileError_t){g_handle_register_rc, 0};
  *fh = (CUfileHandle_t)(uintptr_t)0x30;
  return (CUfileError_t){0, 0};
}
static inline void cuFileHandleDeregister(CUfileHandle_t fh) {
  (void)fh;
  __sync_fetch_and_add(&g_handle_deregister_calls, 1);
}
static inline CUfileError_t cuFileBatchIOSetUp(CUfileBatchHandle_t* h, unsigned d) {
  (void)d; *h = (CUfileBatchHandle_t)(uintptr_t)0x40; return (CUfileError_t){0, 0};
}
static inline void cuFileBatchIODestroy(CUfileBatchHandle_t h) { (void)h; }
static inline CUfileError_t cuFileBatchIOCancel(CUfileBatchHandle_t h) {
  (void)h; return (CUfileError_t){0, 0};
}
static inline CUfileError_t cuFileBatchIOSubmit(CUfileBatchHandle_t h, unsigned n,
                                                CUfileIOParams_t* p, unsigned f) {
  (void)h; (void)f;
  g_batch_submitted = n < 16 ? n : 16;
  for (unsigned i = 0; i < g_batch_submitted; i++) {
    g_batch_cookies[i] = p[i].cookie;
    g_batch_sizes[i] = p[i].u.batch.size;
  }
  return (CUfileError_t){0, 0};
}
static inline CUfileError_t cuFileBatchIOGetStatus(CUfileBatchHandle_t h, unsigned min_nr,
                                                   unsigned* nr, CUfileIOEvents_t* ev,
                                                   struct timespec* to) {
  (void)h; (void)min_nr; (void)to;
  unsigned out = g_batch_submitted;
  if (out > *nr) out = *nr;
  for (unsigned i = 0; i < out; i++) {
    ev[i].cookie = g_batch_cookies[i];
    ev[i].status = CUFILE_COMPLETE;
    ev[i].ret = (ssize_t)g_batch_sizes[i];
  }
  g_batch_submitted -= out;
  *nr = out;
  return (CUfileError_t){0, 0};
}
static inline ssize_t cuFileRead(CUfileHandle_t fh, void* buf, size_t sz, off_t foff, off_t boff) {
  (void)fh; (void)buf; (void)foff; (void)boff; return (ssize_t)sz;
}
#endif
""",
}

_GDS_HARNESS_C = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <Python.h>

static int g_fake_odirect_fd = -1;

static int harness_fcntl(int fd, int cmd, ...) {
  if (cmd == F_GETFL) {
    int flags = fcntl(fd, F_GETFL);
    if (flags >= 0 && fd == g_fake_odirect_fd) flags |= O_DIRECT;
    return flags;
  }
  va_list ap;
  va_start(ap, cmd);
  int arg = va_arg(ap, int);
  va_end(ap);
  return fcntl(fd, cmd, arg);
}

static int make_temp_regular_fd(size_t bytes) {
  char tmpl[] = "/tmp/b12x_gds_guard_XXXXXX";
  int fd = mkstemp(tmpl);
  assert(fd >= 0);
  unlink(tmpl);
  assert(ftruncate(fd, (off_t)bytes) == 0);
  return fd;
}

static struct {
  int kind;
  PyObject* cap;
  long long l0, l1, l2, l3, l4, l5, l6;
  int i0, i1;
  unsigned u0, u1;
  unsigned long long ull0, ull1, ull2, ull3;
  PyObject* obj0;
  Py_ssize_t s0;
  Py_buffer buf0, buf1;
} g_args;

static int g_parse_args_fn(PyObject* args, const char* fmt, va_list ap) {
  (void)args;
  if (strcmp(fmt, "LLLLLLLii") == 0) {
    *va_arg(ap, long long*) = g_args.l0;
    *va_arg(ap, long long*) = g_args.l1;
    *va_arg(ap, long long*) = g_args.l2;
    *va_arg(ap, long long*) = g_args.l3;
    *va_arg(ap, long long*) = g_args.l4;
    *va_arg(ap, long long*) = g_args.l5;
    *va_arg(ap, long long*) = g_args.l6;
    *va_arg(ap, int*) = g_args.i0;
    *va_arg(ap, int*) = g_args.i1;
    return 1;
  }
  if (strcmp(fmt, "OKIIKK") == 0) {
    *va_arg(ap, PyObject**) = g_args.cap;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    *va_arg(ap, unsigned*) = g_args.u0;
    *va_arg(ap, unsigned*) = g_args.u1;
    *va_arg(ap, unsigned long long*) = g_args.ull1;
    *va_arg(ap, unsigned long long*) = g_args.ull2;
    return 1;
  }
  if (strcmp(fmt, "OK") == 0) {
    *va_arg(ap, PyObject**) = g_args.cap;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    return 1;
  }
  if (strcmp(fmt, "OOnK") == 0) {
    *va_arg(ap, PyObject**) = g_args.cap;
    *va_arg(ap, PyObject**) = g_args.obj0;
    *va_arg(ap, Py_ssize_t*) = g_args.s0;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    return 1;
  }
  if (strcmp(fmt, "iIKK") == 0 || strcmp(fmt, "iIKK|KK") == 0) {
    *va_arg(ap, int*) = g_args.i0;
    *va_arg(ap, unsigned*) = g_args.u0;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    *va_arg(ap, unsigned long long*) = g_args.ull1;
    if (strcmp(fmt, "iIKK|KK") == 0) {
      *va_arg(ap, unsigned long long*) = g_args.ull2;
      *va_arg(ap, unsigned long long*) = g_args.ull3;
    }
    return 1;
  }
  if (strcmp(fmt, "iiKK") == 0 || strcmp(fmt, "iiKK|KK") == 0) {
    *va_arg(ap, int*) = g_args.i0;
    *va_arg(ap, int*) = g_args.i1;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    *va_arg(ap, unsigned long long*) = g_args.ull1;
    if (strcmp(fmt, "iiKK|KK") == 0) {
      *va_arg(ap, unsigned long long*) = g_args.ull2;
      *va_arg(ap, unsigned long long*) = g_args.ull3;
    }
    return 1;
  }
  if (strcmp(fmt, "OKK") == 0) {
    *va_arg(ap, PyObject**) = g_args.cap;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    *va_arg(ap, unsigned long long*) = g_args.ull1;
    return 1;
  }
  if (strcmp(fmt, "Oy*K") == 0) {
    *va_arg(ap, PyObject**) = g_args.cap;
    *va_arg(ap, Py_buffer*) = g_args.buf0;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    return 1;
  }
  if (strcmp(fmt, "Oy*y*K|p") == 0) {
    *va_arg(ap, PyObject**) = g_args.cap;
    *va_arg(ap, Py_buffer*) = g_args.buf0;
    *va_arg(ap, Py_buffer*) = g_args.buf1;
    *va_arg(ap, unsigned long long*) = g_args.ull0;
    *va_arg(ap, int*) = g_args.i0;
    return 1;
  }
  return 0;
}

#define fcntl harness_fcntl
#include "_gds_reader.c"
#undef fcntl

static void* locked_configure_thread(void* arg) {
  PyObject* cap = arg;
  g_args.cap = cap;
  g_args.ull0 = 0x1000;
  g_args.u0 = 128;
  g_args.u1 = 0;
  g_args.ull1 = 0x2000;
  g_args.ull2 = 0x3000;
  return configure_gather(NULL, NULL);
}

static void test_gds_reader_device_restore_and_locking(void) {
  /* 1. create() on device 1 restores caller's current device 0 (success & failure). */
  cuda_stub_reset(0);
  g_args.l0 = 4; g_args.l1 = 8; g_args.l2 = 0; g_args.l3 = 8;
  g_args.l4 = 64; g_args.l5 = 0; g_args.l6 = 4;
  g_args.i0 = 2; g_args.i1 = 1;
  PyObject* cap = create(NULL, NULL);
  assert(cap != NULL);
  assert(g_current_device == 0);

  /* Failure path of create() also restores caller device 0. */
  cuda_stub_reset(0);
  g_fail_malloc_at = 0;
  assert(create(NULL, NULL) == NULL);
  assert(g_current_device == 0);

  /* create() when cudaSetDevice fails makes no spurious restore and skips CUDA in release(). */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(create(NULL, NULL) == NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  assert(g_current_device == 0);

  /* 2. release() when cudaGetDevice fails MUST NOT call cudaSetDevice on garbage. */
  gds_reader_t* r = PyCapsule_GetPointer(cap, GDS_CAPSULE);
  assert(r != NULL);
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  release(r);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  assert(r->closed);

  /* Re-create reader on device 1 to test locked configure_gather/begin/execute & restore. */
  cuda_stub_reset(0);
  PyObject* cap2 = create(NULL, NULL);
  assert(cap2 != NULL);
  assert(g_current_device == 0);
  gds_reader_t* r2 = PyCapsule_GetPointer(cap2, GDS_CAPSULE);

  /* execute() without gather configured fails cleanly under lock without clobbering device. */
  g_args.cap = cap2;
  g_args.ull0 = 0;
  assert(execute(NULL, NULL) == NULL);
  assert(strstr(g_last_py_err, "not configured") != NULL);
  assert(g_current_device == 0);

  /* Active batch rejects begin() and configure_gather() under lock with zero CUDA calls. */
  r2->batches[0].active = true;
  int64_t ids_buf[4] = {0, 1, 2, 3};
  PyObject ids_obj = {ids_buf, "ids", sizeof(ids_buf), NULL, 0};
  g_args.cap = cap2;
  g_args.obj0 = &ids_obj;
  g_args.s0 = 1;
  g_args.ull0 = 0;
  assert(begin(NULL, NULL) == NULL);
  assert(strstr(g_last_py_err, "still active") != NULL);

  cuda_stub_reset(0);
  g_args.cap = cap2;
  g_args.ull0 = 0x1000;
  g_args.u0 = 128;
  g_args.u1 = 0;
  g_args.ull1 = 0x2000;
  g_args.ull2 = 0x3000;
  assert(configure_gather(NULL, NULL) == NULL);
  assert(strstr(g_last_py_err, "still active") != NULL);
  assert(g_set_device_calls == 0);
  assert(g_func_param_calls == 0);
  r2->batches[0].active = false;

  /* configure_gather() on cudaSetDevice error skips cuFuncGetParamInfo and avoids spurious restore. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(configure_gather(NULL, NULL) == NULL);
  assert(g_func_param_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  assert(r2->gather == NULL);

  /* configure_gather() runs cuFuncGetParamInfo on device 1 and restores caller device 0. */
  cuda_stub_reset(0);
  assert(configure_gather(NULL, NULL) == Py_None);
  assert(g_func_param_calls > 0);
  assert(g_func_param_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  assert(r2->gather == (CUfunction)(uintptr_t)0x1000);
  r2->gather = NULL;

  /* Verify configure_gather acquires r2->mutex (blocks while held). */
  pthread_mutex_lock(&r2->mutex);
  pthread_t t;
  assert(pthread_create(&t, NULL, locked_configure_thread, cap2) == 0);
  usleep(20000);
  assert(r2->gather == NULL);
  pthread_mutex_unlock(&r2->mutex);
  void* res = NULL;
  assert(pthread_join(t, &res) == 0);
  assert(res == Py_None);
  assert(r2->gather == (CUfunction)(uintptr_t)0x1000);

  /* execute() with job_count == 0 makes zero cudaSetDevice calls. */
  cuda_stub_reset(0);
  r2->plan.job_count = 0;
  r2->next_job = 0;
  g_args.cap = cap2;
  g_args.ull0 = 0;
  assert(execute(NULL, NULL) == Py_None);
  assert(g_set_device_calls == 0);
  assert(g_current_device == 0);

  /* execute() with a real 1-job plan transitions device 0 -> 1 -> 0. */
  r2->plan.files = calloc(1, sizeof(*r2->plan.files));
  r2->plan.files[0].fd = -1;
  r2->plan.file_count = 1;
  r2->handles = calloc(1, sizeof(*r2->handles));
  r2->handles[0] = (CUfileHandle_t)(uintptr_t)0x30;
  r2->handle_count = 1;
  r2->plan.job_count = 1;
  r2->plan.jobs[0] = (ple_job_t){
      .file = 0,
      .begin = 0,
      .end = 0,
      .offset = 0,
      .length = 4096,
      .expected = 4096,
  };
  g_set_device_calls = 0;
  g_args.cap = cap2;
  g_args.ull0 = 0;
  assert(execute(NULL, NULL) == Py_None);
  assert(g_current_device == 0);
  assert(g_set_device_calls >= 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[g_set_device_calls - 1] == 0);

  /* register_files() selects device 1 for cuFileHandleRegister and restores device 0. */
  int reg_fd = make_temp_regular_fd(8192);
  r2->plan.files = realloc(r2->plan.files, 2 * sizeof(*r2->plan.files));
  assert(r2->plan.files != NULL);
  r2->plan.files[1] = (ple_file_t){.fd = reg_fd, .device = 0, .inode = 1, .bytes = 8192};
  r2->plan.file_count = 2;
  cuda_stub_reset(0);
  cufile_stub_reset();
  assert(register_files(&r2->plan, r2) == 0);
  assert(r2->handle_count == 2);
  assert(g_handle_register_calls == 1);
  assert(g_handle_register_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* register_files() on cuFileHandleRegister error still restores device 0. */
  int reg_fd_err = make_temp_regular_fd(8192);
  r2->plan.files = realloc(r2->plan.files, 3 * sizeof(*r2->plan.files));
  assert(r2->plan.files != NULL);
  r2->plan.files[2] = (ple_file_t){.fd = reg_fd_err, .device = 0, .inode = 2, .bytes = 8192};
  r2->plan.file_count = 3;
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_handle_register_rc = 5;
  assert(register_files(&r2->plan, r2) == -EIO);
  assert(g_handle_register_calls == 1);
  assert(g_handle_register_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  assert(r2->poisoned);
  r2->poisoned = false;
  r2->plan.file_count = 2;
  close(reg_fd_err);

  /* begin() with fragment_count > 0 selects device 1 before cudaMemcpyAsync and restores 0. */
  r2->plan.sources = calloc(1, sizeof(*r2->plan.sources));
  assert(r2->plan.sources != NULL);
  r2->plan.sources[0] = (ple_source_t){.shard = 0, .offset = 0, .file = 1, .scale = false};
  r2->plan.source_count = 1;
  g_args.cap = cap2;
  g_args.obj0 = &ids_obj;
  g_args.s0 = 1;
  g_args.ull0 = 0x10;
  cuda_stub_reset(0);
  PyObject* jobs_ok = begin(NULL, NULL);
  assert(jobs_ok != NULL);
  free(jobs_ok);
  assert(r2->plan.fragment_count > 0);
  assert(g_memcpy_async_calls == 1);
  assert(g_memcpy_async_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* begin() on cudaMemcpyAsync error restores caller device 0. */
  cuda_stub_reset(0);
  g_memcpy_async_rc = cudaErrorInitializationError;
  assert(begin(NULL, NULL) == NULL);
  assert(g_memcpy_async_calls == 1);
  assert(g_memcpy_async_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* begin() on cudaSetDevice error skips cudaMemcpyAsync and does not spuriously restore. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(begin(NULL, NULL) == NULL);
  assert(g_memcpy_async_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  /* begin() when cudaGetDevice fails switches to device 1 and does not restore garbage. */
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  PyObject* jobs_noget = begin(NULL, NULL);
  assert(jobs_noget != NULL);
  free(jobs_noget);
  assert(g_memcpy_async_calls == 1);
  assert(g_memcpy_async_device == 1);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  /* begin() with count == 0 (fragment_count == 0) does not touch CUDA device state. */
  cuda_stub_reset(0);
  g_args.s0 = 0;
  PyObject* jobs_zero = begin(NULL, NULL);
  assert(jobs_zero != NULL);
  free(jobs_zero);
  assert(g_memcpy_async_calls == 0);
  assert(g_set_device_calls == 0);
  assert(g_current_device == 0);

  assert(close_reader(NULL, cap2) == Py_None);
  assert(g_current_device == 0);
  assert(r2->closed);

  /* Closed reader rejects configure_gather, execute, info, stats under lock. */
  cuda_stub_reset(0);
  g_args.cap = cap2;
  g_args.ull0 = 0x1000;
  g_args.u0 = 128;
  g_args.u1 = 0;
  g_args.ull1 = 0x2000;
  g_args.ull2 = 0x3000;
  assert(configure_gather(NULL, NULL) == NULL);
  assert(g_set_device_calls == 0);
  assert(g_func_param_calls == 0);
  assert(execute(NULL, NULL) == NULL);
  assert(info(NULL, cap2) == NULL);
  assert(stats(NULL, cap2) == NULL);

  destroy(cap);
  destroy(cap2);
  free(cap);
  free(cap2);

  /* release() fail-closed on cudaEventSynchronize error: retains DMA targets & restores device 0. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.l0 = 4; g_args.l1 = 8; g_args.l2 = 0; g_args.l3 = 8;
  g_args.l4 = 64; g_args.l5 = 0; g_args.l6 = 4;
  g_args.i0 = 2; g_args.i1 = 1;
  PyObject* cap_ev = create(NULL, NULL);
  assert(cap_ev != NULL);
  gds_reader_t* rev = PyCapsule_GetPointer(cap_ev, GDS_CAPSULE);
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_event_sync_rc = cudaErrorInitializationError;
  assert(close_reader(NULL, cap_ev) == NULL);
  assert(rev->unsafe);
  assert(rev->poisoned);
  assert(!rev->closed);
  assert(g_event_sync_calls == 2);
  assert(g_event_sync_device == 1);
  assert(g_event_destroy_calls == 0);
  assert(g_buf_deregister_calls == 0);
  assert(g_cuda_free_calls == 0);
  assert(g_cuda_free_host_calls == 0);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  /* Subsequent operations must fail closed after incomplete teardown. */
  {
    int64_t ids_val = 0;
    PyObject fail_ids = {&ids_val, "ids", sizeof(ids_val), NULL, 0};
    g_args.cap = cap_ev;
    g_args.obj0 = &fail_ids;
    g_args.s0 = 1;
    g_args.ull0 = 0x10;
    assert(begin(NULL, NULL) == NULL);
    g_args.cap = cap_ev;
    g_args.ull0 = 0x10;
    assert(execute(NULL, NULL) == NULL);
    g_args.cap = cap_ev;
    g_args.ull0 = 0x1000;
    g_args.u0 = 128;
    g_args.u1 = 0;
    g_args.ull1 = 0x2000;
    g_args.ull2 = 0x3000;
    assert(configure_gather(NULL, NULL) == NULL);
    assert(info(NULL, cap_ev) == NULL);
    assert(stats(NULL, cap_ev) == NULL);
  }
  /* Clean up stub memory after verifying retention. */
  rev->unsafe = false;
  cuda_stub_reset(0);
  destroy(cap_ev);
  free(cap_ev);

  /* release() fail-closed on cudaSetDevice error: no CUDA/cuFile teardown and no spurious restore. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.l0 = 4; g_args.l1 = 8; g_args.l2 = 0; g_args.l3 = 8;
  g_args.l4 = 64; g_args.l5 = 0; g_args.l6 = 4;
  g_args.i0 = 2; g_args.i1 = 1;
  PyObject* cap_sd = create(NULL, NULL);
  assert(cap_sd != NULL);
  gds_reader_t* rsd = PyCapsule_GetPointer(cap_sd, GDS_CAPSULE);
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_set_device_rc = cudaErrorInitializationError;
  assert(close_reader(NULL, cap_sd) == NULL);
  assert(rsd->unsafe);
  assert(rsd->poisoned);
  assert(!rsd->closed);
  assert(g_event_sync_calls == 0);
  assert(g_buf_deregister_calls == 0);
  assert(g_cuda_free_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  {
    int64_t ids_val = 0;
    PyObject fail_ids = {&ids_val, "ids", sizeof(ids_val), NULL, 0};
    g_args.cap = cap_sd;
    g_args.obj0 = &fail_ids;
    g_args.s0 = 1;
    g_args.ull0 = 0x10;
    assert(begin(NULL, NULL) == NULL);
    g_args.cap = cap_sd;
    g_args.ull0 = 0x10;
    assert(execute(NULL, NULL) == NULL);
    g_args.cap = cap_sd;
    g_args.ull0 = 0x1000;
    g_args.u0 = 128;
    g_args.u1 = 0;
    g_args.ull1 = 0x2000;
    g_args.ull2 = 0x3000;
    assert(configure_gather(NULL, NULL) == NULL);
    assert(info(NULL, cap_sd) == NULL);
    assert(stats(NULL, cap_sd) == NULL);
  }
  rsd->unsafe = false;
  cuda_stub_reset(0);
  destroy(cap_sd);
  free(cap_sd);

  /* release() fail-closed on cuFileBufDeregister error: skips cudaFree(allocation) & fails closed. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.l0 = 4; g_args.l1 = 8; g_args.l2 = 0; g_args.l3 = 8;
  g_args.l4 = 64; g_args.l5 = 0; g_args.l6 = 4;
  g_args.i0 = 2; g_args.i1 = 1;
  PyObject* cap_dereg = create(NULL, NULL);
  assert(cap_dereg != NULL);
  gds_reader_t* rdg = PyCapsule_GetPointer(cap_dereg, GDS_CAPSULE);
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_buf_deregister_rc = 7;
  assert(close_reader(NULL, cap_dereg) == NULL);
  assert(rdg->unsafe);
  assert(rdg->poisoned);
  assert(!rdg->closed);
  assert(rdg->allocation != NULL);
  assert(rdg->host_desc == NULL);
  assert(rdg->device_desc == NULL);
  assert(g_buf_deregister_calls == 2);
  assert(g_cuda_free_calls == 1); /* device_desc freed, arena allocation retained */
  assert(g_current_device == 0);
  /* Subsequent operations must fail closed instead of dereferencing NULL host_desc/device_desc. */
  {
    int64_t ids_val = 0;
    PyObject fail_ids = {&ids_val, "ids", sizeof(ids_val), NULL, 0};
    g_args.cap = cap_dereg;
    g_args.obj0 = &fail_ids;
    g_args.s0 = 1;
    g_args.ull0 = 0x10;
    assert(begin(NULL, NULL) == NULL);
    g_args.cap = cap_dereg;
    g_args.ull0 = 0x10;
    assert(execute(NULL, NULL) == NULL);
    g_args.cap = cap_dereg;
    g_args.ull0 = 0x1000;
    g_args.u0 = 128;
    g_args.u1 = 0;
    g_args.ull1 = 0x2000;
    g_args.ull2 = 0x3000;
    assert(configure_gather(NULL, NULL) == NULL);
    assert(info(NULL, cap_dereg) == NULL);
    assert(stats(NULL, cap_dereg) == NULL);
  }
  rdg->unsafe = false;
  cuda_stub_reset(0);
  cufile_stub_reset();
  destroy(cap_dereg);
  free(cap_dereg);
}

static void test_gds_owner_device_restore_and_close_toctou(void) {
  g_func_param_count = 6;
  cuda_stub_reset(0);
  g_args.i0 = 1;
  g_args.u0 = 4;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  g_args.ull2 = 0;
  g_args.ull3 = 0;
  PyObject* cap = owner_create(NULL, NULL);
  assert(cap != NULL);
  assert(g_current_device == 0);
  owner_executor_t* e = PyCapsule_GetPointer(cap, OWNER_CAPSULE);
  assert(e != NULL);

  /* owner_export runs device_range and cuMemGetAddressRange under device 1 and restores device 0. */
  cuda_stub_reset(0);
  g_args.cap = cap;
  g_args.ull0 = 0x40000;
  g_args.ull1 = 4096;
  assert(owner_export(NULL, NULL) != NULL);
  assert(g_pointer_attr_calls > 0);
  assert(g_pointer_attr_device == 1);
  assert(g_addr_range_calls > 0);
  assert(g_addr_range_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* owner_export / owner_import / owner_unmap on cudaSetDevice error avoid spurious restore. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(owner_export(NULL, NULL) == NULL);
  assert(g_pointer_attr_calls == 0);
  assert(g_addr_range_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  cudaIpcMemHandle_t handle = {{0}};
  g_args.cap = cap;
  g_args.buf0 = (Py_buffer){&handle, sizeof(handle), NULL};
  g_args.ull0 = 4096;
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(owner_import(NULL, NULL) == NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  cuda_stub_reset(0);
  PyObject* imported = owner_import(NULL, NULL);
  assert(imported != NULL);
  free(imported);
  assert(g_current_device == 0);

  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(owner_unmap(NULL, cap) == NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  cuda_stub_reset(0);
  assert(owner_unmap(NULL, cap) == Py_None);
  assert(g_current_device == 0);

  /* owner_create on cudaSetDevice error makes no spurious restore. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  g_args.i0 = 1;
  g_args.u0 = 4;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  assert(owner_create(NULL, NULL) == NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  cuda_stub_reset(0);

  char dummy_frag = 0;
  g_args.cap = cap;
  g_args.buf0 = (Py_buffer){&dummy_frag, 0, NULL};
  g_args.buf1 = (Py_buffer){&dummy_frag, 0, NULL};
  g_args.ull0 = 0;
  g_args.i0 = 0;
  assert(owner_execute(NULL, NULL) != NULL);
  assert(g_current_device == 0);

  /* owner_execute() with a new file chunk runs cuFileHandleRegister under device 1 and restores 0. */
  int owner_fd = make_temp_regular_fd(8192);
  g_fake_odirect_fd = owner_fd;
  uint64_t owner_chunk[5] = {(uint64_t)owner_fd, 0, 4096, 0, 1};
  owner_fragment_t owner_frag = {
      .source = 0,
      .destination = 0x40000,
      .bytes = 64,
      .rows = 1,
      .source_stride = 0,
      .destination_stride = 0,
      .expand = 0,
  };
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.cap = cap;
  g_args.buf0 = (Py_buffer){owner_chunk, sizeof(owner_chunk), NULL};
  g_args.buf1 = (Py_buffer){&owner_frag, sizeof(owner_frag), NULL};
  g_args.ull0 = 0x10;
  g_args.i0 = 1; /* validate_only=True */
  assert(owner_execute(NULL, NULL) != NULL);
  assert(g_handle_register_calls == 1);
  assert(g_handle_register_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  g_fake_odirect_fd = -1;
  close(owner_fd);

  /* While active, owner_close rejects without setting stopping. */
  pthread_mutex_lock(&e->mutex);
  e->active = true;
  pthread_mutex_unlock(&e->mutex);
  assert(owner_close(NULL, cap) == NULL);
  assert(!e->stopping);

  /* Once stopping is set, export/import/unmap/execute all reject cleanly. */
  pthread_mutex_lock(&e->mutex);
  e->active = false;
  e->stopping = true;
  pthread_mutex_unlock(&e->mutex);
  assert(owner_export(NULL, NULL) == NULL);
  assert(owner_import(NULL, NULL) == NULL);
  assert(owner_unmap(NULL, cap) == NULL);
  assert(owner_execute(NULL, NULL) == NULL);

  /* Reset stopping and run real owner_close: closes & restores device 0. */
  pthread_mutex_lock(&e->mutex);
  e->stopping = false;
  pthread_mutex_unlock(&e->mutex);
  assert(owner_close(NULL, cap) == Py_None);
  assert(e->stopping);
  assert(e->closed);
  assert(g_current_device == 0);

  owner_destruct(cap);
  free(cap);
}

static void* concurrent_owner_close_thread(void* arg) {
  return owner_close(NULL, (PyObject*)arg);
}

static void test_gds_owner_concurrent_close_serialization(void) {
  /* Case 1: two concurrent owner_close() calls serialize cleanly and release once. */
  cuda_stub_reset(0);
  g_buf_deregister_calls = 0;
  g_args.i0 = 1;
  g_args.u0 = 4;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  PyObject* cap = owner_create(NULL, NULL);
  assert(cap != NULL);
  owner_executor_t* e = PyCapsule_GetPointer(cap, OWNER_CAPSULE);
  assert(e != NULL);

  g_stream_sync_sleep_us = 10000;
  pthread_t t1, t2;
  assert(pthread_create(&t1, NULL, concurrent_owner_close_thread, cap) == 0);
  assert(pthread_create(&t2, NULL, concurrent_owner_close_thread, cap) == 0);
  void *r1 = NULL, *r2 = NULL;
  assert(pthread_join(t1, &r1) == 0);
  assert(pthread_join(t2, &r2) == 0);
  assert(r1 == Py_None);
  assert(r2 == Py_None);
  assert(e->closed);
  assert(!e->closing);
  assert(g_cuda_free_calls == 1);
  assert(g_buf_deregister_calls == 1);
  g_stream_sync_sleep_us = 0;
  owner_destruct(cap);
  free(cap);

  /* Case 2: concurrent owner_close() when stream sync fails propagates error to both callers. */
  cuda_stub_reset(0);
  g_buf_deregister_calls = 0;
  g_args.i0 = 1;
  g_args.u0 = 4;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  PyObject* cap_fail = owner_create(NULL, NULL);
  assert(cap_fail != NULL);
  owner_executor_t* ef = PyCapsule_GetPointer(cap_fail, OWNER_CAPSULE);
  assert(ef != NULL);

  g_stream_sync_sleep_us = 10000;
  g_stream_sync_rc = cudaErrorInitializationError;
  assert(pthread_create(&t1, NULL, concurrent_owner_close_thread, cap_fail) == 0);
  assert(pthread_create(&t2, NULL, concurrent_owner_close_thread, cap_fail) == 0);
  r1 = r2 = Py_None;
  assert(pthread_join(t1, &r1) == 0);
  assert(pthread_join(t2, &r2) == 0);
  assert(r1 == NULL);
  assert(r2 == NULL);
  assert(!ef->closed);
  assert(ef->unsafe);
  assert(!ef->closing);
  assert(g_cuda_free_calls == 0);
  assert(g_buf_deregister_calls == 0);
  g_stream_sync_sleep_us = 0;
  g_stream_sync_rc = cudaSuccess;
  /* Retried owner_close() and capsule GC owner_destruct() on an e->unsafe executor
   * must keep retaining DMA/scatter resources even after stream sync recovers. */
  assert(owner_close(NULL, cap_fail) == NULL);
  assert(ef->unsafe);
  assert(!ef->closed);
  assert(g_cuda_free_calls == 0);
  assert(g_buf_deregister_calls == 0);
  owner_destruct(cap_fail);
  assert(ef->unsafe);
  assert(!ef->closed);
  assert(g_cuda_free_calls == 0);
  assert(g_buf_deregister_calls == 0);
  /* Release test stub memory after verifying owner_destruct retained unsafe resources. */
  free(ef->allocation);
  pthread_cond_destroy(&ef->ready);
  pthread_mutex_destroy(&ef->mutex);
  free(ef);
  free(cap_fail);

  /* Case 3: owner_close() when cudaSetDevice fails skips stream sync & spurious restore. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.i0 = 1;
  g_args.u0 = 4;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  PyObject* cap_sd = owner_create(NULL, NULL);
  assert(cap_sd != NULL);
  owner_executor_t* esd = PyCapsule_GetPointer(cap_sd, OWNER_CAPSULE);
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_set_device_rc = cudaErrorInitializationError;
  assert(owner_close(NULL, cap_sd) == NULL);
  assert(esd->unsafe);
  assert(!esd->closed);
  assert(g_stream_sync_calls == 0);
  assert(g_cuda_free_calls == 0);
  assert(g_buf_deregister_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  free(esd->allocation);
  pthread_cond_destroy(&esd->ready);
  pthread_mutex_destroy(&esd->mutex);
  free(esd);
  free(cap_sd);
}

static void test_gds_checkpoint_device_restore_and_locking(void) {
  /* 1. checkpoint_create on device 1 restores caller device 0 (success & failure). */
  g_func_param_count = 6;
  cuda_stub_reset(0);
  g_buf_deregister_calls = 0;
  g_args.i0 = 1;
  g_args.i1 = 2;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  PyObject* cap = checkpoint_create(NULL, NULL);
  assert(cap != NULL);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  checkpoint_executor_t* e = PyCapsule_GetPointer(cap, CHECKPOINT_CAPSULE);
  assert(e != NULL);
  assert(e->count == 2);

  /* While stopping is set under mutex, checkpoint_execute rejects cleanly with zero CUDA calls. */
  pthread_mutex_lock(&e->mutex);
  e->stopping = true;
  pthread_mutex_unlock(&e->mutex);
  char dummy_rec = 0;
  g_args.cap = cap;
  g_args.buf0 = (Py_buffer){&dummy_rec, 0, NULL};
  g_args.ull0 = 0;
  cuda_stub_reset(0);
  assert(checkpoint_execute(NULL, NULL) == NULL);
  assert(g_set_device_calls == 0);
  pthread_mutex_lock(&e->mutex);
  e->stopping = false;
  pthread_mutex_unlock(&e->mutex);

  /* Malformed descriptor length rejects cleanly with zero CUDA calls. */
  cuda_stub_reset(0);
  g_args.buf0 = (Py_buffer){&dummy_rec, 1, NULL};
  assert(checkpoint_execute(NULL, NULL) == NULL);
  assert(g_set_device_calls == 0);

  /* checkpoint_execute() runs cuFileHandleRegister and cudaStreamSynchronize on device 1 and restores 0. */
  int ckpt_fd = make_temp_regular_fd(8192);
  g_fake_odirect_fd = ckpt_fd;
  uint64_t good_rec[8] = {(uint64_t)ckpt_fd, 0, 64, 0x40000, 0, 1, 0, 0};
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.cap = cap;
  g_args.buf0 = (Py_buffer){good_rec, sizeof(good_rec), NULL};
  g_args.ull0 = 0x10;
  assert(checkpoint_execute(NULL, NULL) == Py_None);
  assert(g_handle_register_calls == 1);
  assert(g_handle_register_device == 1);
  assert(g_stream_sync_calls == 1);
  assert(g_stream_sync_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* checkpoint_execute() on descriptor validation error restores caller device 0. */
  uint64_t bad_rec[8] = {(uint64_t)ckpt_fd, 0, 64, 0x40000, 99, 1, 0, 0};
  cuda_stub_reset(0);
  g_args.buf0 = (Py_buffer){bad_rec, sizeof(bad_rec), NULL};
  assert(checkpoint_execute(NULL, NULL) == NULL);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* checkpoint_execute() on cudaStreamSynchronize error restores caller device 0. */
  cuda_stub_reset(0);
  g_stream_sync_rc = cudaErrorInitializationError;
  g_args.buf0 = (Py_buffer){good_rec, sizeof(good_rec), NULL};
  assert(checkpoint_execute(NULL, NULL) == NULL);
  assert(g_stream_sync_calls == 1);
  assert(g_stream_sync_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* checkpoint_execute() on cudaSetDevice error skips sync and makes no spurious restore. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(checkpoint_execute(NULL, NULL) == NULL);
  assert(g_stream_sync_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  /* checkpoint_execute() when cudaGetDevice fails switches to device 1 without restoring garbage. */
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  assert(checkpoint_execute(NULL, NULL) == Py_None);
  assert(g_stream_sync_calls == 1);
  assert(g_stream_sync_device == 1);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  g_fake_odirect_fd = -1;
  close(ckpt_fd);

  /* checkpoint_release binds device 1, frees resources, zeroes fields, and restores device 0. */
  cuda_stub_reset(0);
  g_buf_deregister_calls = 0;
  checkpoint_release(e);
  assert(e->closed);
  assert(e->stopping);
  assert(e->count == 2);
  assert(e->files == NULL);
  assert(e->file_count == 0);
  assert(e->workers[0].stream == NULL);
  assert(e->workers[0].allocation == NULL);
  assert(!e->workers[0].registered);
  assert(g_cuda_free_calls == 2);
  assert(g_buf_deregister_calls == 2);
  assert(g_stream_destroy_calls == 2);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* Repeated checkpoint_release is an idempotent no-op (no double-free / no CUDA call). */
  cuda_stub_reset(0);
  checkpoint_release(e);
  assert(g_cuda_free_calls == 0);
  assert(g_set_device_calls == 0);

  checkpoint_delete(cap);
  free(cap);

  /* 2. When cudaGetDevice fails, checkpoint_create succeeds on device 1 without
   *    restoring garbage, and checkpoint_release does NOT restore garbage either. */
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  g_args.i0 = 1;
  g_args.i1 = 1;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  PyObject* cap_noget = checkpoint_create(NULL, NULL);
  assert(cap_noget != NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  checkpoint_executor_t* en = PyCapsule_GetPointer(cap_noget, CHECKPOINT_CAPSULE);
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  checkpoint_release(en);
  assert(en->closed);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  checkpoint_delete(cap_noget);
  free(cap_noget);

  /* 3. checkpoint_release with no CUDA allocations/streams/files skips cudaSetDevice. */
  checkpoint_executor_t* empty_e = calloc(1, sizeof(*empty_e));
  assert(empty_e != NULL);
  empty_e->device = 1;
  pthread_mutex_init(&empty_e->mutex, NULL);
  pthread_cond_init(&empty_e->ready, NULL);
  pthread_cond_init(&empty_e->done, NULL);
  cuda_stub_reset(0);
  checkpoint_release(empty_e);
  assert(empty_e->closed);
  assert(g_set_device_calls == 0);
  pthread_mutex_destroy(&empty_e->mutex);
  pthread_cond_destroy(&empty_e->ready);
  pthread_cond_destroy(&empty_e->done);
  free(empty_e);

  /* 4. checkpoint_create on cudaSetDevice error avoids spurious restore and cuFuncGetParamInfo. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  g_args.i0 = 1;
  g_args.i1 = 1;
  g_args.ull0 = 0x1000;
  g_args.ull1 = 0x2000;
  assert(checkpoint_create(NULL, NULL) == NULL);
  assert(g_func_param_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  /* 5. checkpoint_release fail-closed on cudaStreamSynchronize error retains scratch & handles. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  PyObject* cap_drain = checkpoint_create(NULL, NULL);
  assert(cap_drain != NULL);
  checkpoint_executor_t* ed = PyCapsule_GetPointer(cap_drain, CHECKPOINT_CAPSULE);
  ed->files = calloc(1, sizeof(*ed->files));
  ed->files[0].handle = (CUfileHandle_t)(uintptr_t)0x30;
  ed->file_count = 1;
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_stream_sync_rc = cudaErrorInitializationError;
  checkpoint_release(ed);
  assert(ed->closed);
  assert(ed->poisoned);
  assert(ed->workers[0].stream != NULL);
  assert(ed->workers[0].registered);
  assert(ed->workers[0].allocation != NULL);
  assert(ed->file_count == 1);
  assert(g_stream_destroy_calls == 0);
  assert(g_buf_deregister_calls == 0);
  assert(g_cuda_free_calls == 0);
  assert(g_handle_deregister_calls == 0);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  free(ed->workers[0].allocation);
  free(ed->files);
  ed->files = NULL;
  ed->file_count = 0;
  checkpoint_delete(cap_drain);
  free(cap_drain);

  /* 6. checkpoint_release fail-closed on cudaSetDevice error skips CUDA ops and spurious restore. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  PyObject* cap_csd = checkpoint_create(NULL, NULL);
  assert(cap_csd != NULL);
  checkpoint_executor_t* ecsd = PyCapsule_GetPointer(cap_csd, CHECKPOINT_CAPSULE);
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_set_device_rc = cudaErrorInitializationError;
  checkpoint_release(ecsd);
  assert(ecsd->closed);
  assert(ecsd->poisoned);
  assert(ecsd->workers[0].allocation != NULL);
  assert(g_stream_sync_calls == 0);
  assert(g_stream_destroy_calls == 0);
  assert(g_buf_deregister_calls == 0);
  assert(g_cuda_free_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  free(ecsd->workers[0].allocation);
  checkpoint_delete(cap_csd);
  free(cap_csd);

  /* 7. checkpoint_release fail-closed on cuFileBufDeregister error retains scratch allocation. */
  cuda_stub_reset(0);
  cufile_stub_reset();
  PyObject* cap_cdereg = checkpoint_create(NULL, NULL);
  assert(cap_cdereg != NULL);
  checkpoint_executor_t* ecd = PyCapsule_GetPointer(cap_cdereg, CHECKPOINT_CAPSULE);
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_buf_deregister_rc = 7;
  checkpoint_release(ecd);
  assert(ecd->closed);
  assert(ecd->poisoned);
  assert(ecd->workers[0].registered);
  assert(ecd->workers[0].allocation != NULL);
  assert(g_cuda_free_calls == 0);
  assert(g_current_device == 0);
  free(ecd->workers[0].allocation);
  checkpoint_delete(cap_cdereg);
  free(cap_cdereg);
  g_func_param_count = 4;
}

static void test_gds_copy_aligned_dispatch(void) {
  /* Verify aligned-16 copy and 8B->16B BF16 expand selection, grid sizing, and unaligned fallback. */
  g_func_param_count = 6;
  cuda_stub_reset(0);
  cufile_stub_reset();
  g_args.i0 = 0;
  g_args.i1 = 1;
  g_args.ull0 = 0x1000; /* unaligned copy */
  g_args.ull1 = 0x2000; /* unaligned expand */
  g_args.ull2 = 0x3000; /* aligned copy */
  g_args.ull3 = 0x4000; /* aligned expand */
  PyObject* cap = checkpoint_create(NULL, NULL);
  assert(cap != NULL);
  checkpoint_executor_t* e = PyCapsule_GetPointer(cap, CHECKPOINT_CAPSULE);
  assert(e != NULL);
  assert(e->copy == (CUfunction)(uintptr_t)0x1000);
  assert(e->expand == (CUfunction)(uintptr_t)0x2000);
  assert(e->copy_aligned == (CUfunction)(uintptr_t)0x3000);
  assert(e->expand_aligned == (CUfunction)(uintptr_t)0x4000);
  /* 4 non-null kernels * 7 cuFuncGetParamInfo probes (indices 0..6, index 6 hits INVALID_VALUE). */
  assert(g_func_param_calls == 28);

  unsigned grid_x = 0;
  void* p16a = (void*)(uintptr_t)0x10000;
  void* p16b = (void*)(uintptr_t)0x20000;
  void* p8 = (void*)(uintptr_t)0x10008;
  void* p4 = (void*)(uintptr_t)0x10004;

  /* 1. Aligned 16B copy: 4096 rows * 4096 B -> elements = 4096 * 1024 uint32 -> grid_x = 4096. */
  CUfunction fn = checkpoint_copy_select(e, p16a, p16b, 4096, 4096, 8192, 4096, false, &grid_x);
  assert(fn == e->copy_aligned && grid_x == 4096u);

  /* 2. Unaligned copy cases must fall back to byte copy (4x grid_x). */
  assert(checkpoint_copy_select(e, p8, p16b, 4096, 4096, 8192, 4096, false, &grid_x) == e->copy);
  assert(grid_x == 16384u);
  assert(checkpoint_copy_select(e, p16a, p8, 4096, 4096, 8192, 4096, false, &grid_x) == e->copy);
  assert(checkpoint_copy_select(e, p16a, p16b, 24, 4, 32, 32, false, &grid_x) == e->copy);
  assert(checkpoint_copy_select(e, p16a, p16b, 16, 4, 24, 16, false, &grid_x) == e->copy);
  assert(checkpoint_copy_select(e, p16a, p16b, 16, 4, 16, 24, false, &grid_x) == e->copy);
  assert(checkpoint_copy_select(e, p16a, p16b, 8, 4, 16, 16, false, &grid_x) == e->copy);

  /* 3. Aligned expand: 16B-aligned src/dst/dst_stride + 8B-aligned bytes/src_stride. */
  fn = checkpoint_copy_select(e, p16a, p16b, 2048, 4096, 4088, 4096, true, &grid_x);
  assert(fn == e->expand_aligned && grid_x == 4096u);
  fn = checkpoint_copy_select(e, p16a, p16b, 8, 1, 8, 16, true, &grid_x);
  assert(fn == e->expand_aligned && grid_x == 1u);

  /* 4. Unaligned expand cases (8-mod-16 src, 4-mod-8 src, 8-mod-16 dst, <8B row) fall back. */
  assert(checkpoint_copy_select(e, p8, p16b, 2048, 4, 4096, 4096, true, &grid_x) == e->expand);
  assert(checkpoint_copy_select(e, p4, p16b, 2048, 4, 4096, 4096, true, &grid_x) == e->expand);
  assert(checkpoint_copy_select(e, p16a, p8, 2048, 4, 4096, 4096, true, &grid_x) == e->expand);
  assert(checkpoint_copy_select(e, p16a, p16b, 2048, 4, 4096, 4088, true, &grid_x) == e->expand);
  assert(checkpoint_copy_select(e, p16a, p16b, 4, 4, 8, 16, true, &grid_x) == e->expand);

  /* 5. Live checkpoint_copy() launches aligned kernels and falls back cleanly on unaligned inputs. */
  failure_t failure = {{0}};
  g_last_launch_fn = NULL;
  g_last_launch_grid_x = 0;
  assert(checkpoint_copy(&e->workers[0], p16a, p16b, 4096, 2, 8192, 4096, false, &failure));
  assert(g_last_launch_fn == e->copy_aligned && g_last_launch_grid_x == 2u);

  assert(checkpoint_copy(&e->workers[0], p8, p16b, 4096, 2, 8192, 4096, false, &failure));
  assert(g_last_launch_fn == e->copy && g_last_launch_grid_x == 8u);

  assert(checkpoint_copy(&e->workers[0], p16a, p16b, 2048, 2, 2056, 4096, true, &failure));
  assert(g_last_launch_fn == e->expand_aligned && g_last_launch_grid_x == 2u);

  assert(checkpoint_copy(&e->workers[0], p8, p16b, 2048, 2, 2056, 4096, true, &failure));
  assert(g_last_launch_fn == e->expand && g_last_launch_grid_x == 2u);

  /* Legacy executor without aligned kernels (copy_aligned == NULL) falls back cleanly. */
  e->copy_aligned = NULL;
  e->expand_aligned = NULL;
  assert(checkpoint_copy_select(e, p16a, p16b, 4096, 4096, 8192, 4096, false, &grid_x) == e->copy);
  assert(grid_x == 16384u);
  assert(checkpoint_copy_select(e, p16a, p16b, 2048, 4096, 4096, 4096, true, &grid_x) == e->expand);

  checkpoint_delete(cap);
  free(cap);
  g_args.ull2 = 0;
  g_args.ull3 = 0;
  g_func_param_count = 4;
}

int main(void) {
  (void)PyInit__b12x_gds_reader;
  test_gds_reader_device_restore_and_locking();
  test_gds_owner_device_restore_and_close_toctou();
  test_gds_owner_concurrent_close_serialization();
  test_gds_checkpoint_device_restore_and_locking();
  test_gds_copy_aligned_dispatch();
  return 0;
}
"""

_BATCH_HARNESS_C = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <Python.h>
#include <cuda_runtime_api.h>

#define IO_ALIGNMENT 4096

typedef struct {
  char message[512];
} failure_t;

static bool cuda_ok(cudaError_t status, const char* operation, failure_t* failure) {
  if (status == cudaSuccess) return true;
  snprintf(failure->message, sizeof(failure->message), "%s: %s", operation,
           cudaGetErrorString(status));
  return false;
}

static inline bool validate_direct_range(int fd, int64_t offset, int64_t bytes, failure_t* failure) {
  (void)fd; (void)offset; (void)bytes; (void)failure; return true;
}

static struct {
  PyObject* cap;
  int i0, i1;
  Py_buffer buf0;
  unsigned long long ull0;
} g_bargs;

static int g_parse_args_fn(PyObject* args, const char* fmt, va_list ap) {
  (void)args;
  if (strcmp(fmt, "ii") == 0) {
    *va_arg(ap, int*) = g_bargs.i0;
    *va_arg(ap, int*) = g_bargs.i1;
    return 1;
  }
  if (strcmp(fmt, "Oy*K") == 0) {
    *va_arg(ap, PyObject**) = g_bargs.cap;
    *va_arg(ap, Py_buffer*) = g_bargs.buf0;
    *va_arg(ap, unsigned long long*) = g_bargs.ull0;
    return 1;
  }
  return 0;
}

#include "_batch.c"

int main(void) {
  (void)py_batch_stats;
  /* Without liburing, py_batch_executor fails in bounce_create with zero CUDA calls. */
  cuda_stub_reset(0);
  g_bargs.i0 = 1;
  g_bargs.i1 = 2;
  assert(py_batch_executor(NULL, NULL) == NULL);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 0);

  /* Directly construct a batch_executor targeting device 1 and verify py_batch_execute restores 0. */
  batch_executor_t* exec = calloc(1, sizeof(*exec));
  assert(exec != NULL);
  exec->device = 1;
  pthread_mutex_init(&exec->mutex, NULL);
  PyObject* cap = PyCapsule_New(exec, "b12x.batch_executor", NULL);

  /* Malformed descriptor length rejects cleanly with zero CUDA calls. */
  char dummy_rec = 0;
  cuda_stub_reset(0);
  g_bargs.cap = cap;
  g_bargs.buf0 = (Py_buffer){&dummy_rec, 1, NULL};
  g_bargs.ull0 = 0;
  assert(py_batch_execute(NULL, NULL) == NULL);
  assert(g_set_device_calls == 0);
  assert(g_current_device == 0);

  /* Non-empty descriptor runs device_range (cuPointerGetAttribute + cuMemGetAddressRange)
   * on executor->device (1), then restores caller device 0. */
  uint64_t good_rec[8] = {3, 0, 64, 0x40000, 0, 1, 0, 0};
  cuda_stub_reset(0);
  g_bargs.cap = cap;
  g_bargs.buf0 = (Py_buffer){good_rec, sizeof(good_rec), NULL};
  g_bargs.ull0 = 0x10;
  assert(py_batch_execute(NULL, NULL) == NULL);
  assert(g_pointer_attr_calls > 0);
  assert(g_pointer_attr_device == 1);
  assert(g_addr_range_calls > 0);
  assert(g_addr_range_device == 1);
  assert(g_stream_sync_calls == 1);
  assert(g_stream_sync_device == 1);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* py_batch_execute on cudaSetDevice error skips device_range/sync and makes no spurious restore. */
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  assert(py_batch_execute(NULL, NULL) == NULL);
  assert(g_pointer_attr_calls == 0);
  assert(g_addr_range_calls == 0);
  assert(g_stream_sync_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  cuda_stub_reset(0);
  g_bargs.cap = cap;
  g_bargs.buf0 = (Py_buffer){NULL, 0, NULL};
  g_bargs.ull0 = 0;
  /* bounce_execute fails without liburing after cudaSetDevice(1), must restore device 0. */
  assert(py_batch_execute(NULL, NULL) == NULL);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);

  /* When cudaGetDevice fails, py_batch_execute must NOT call cudaSetDevice on garbage. */
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  assert(py_batch_execute(NULL, NULL) == NULL);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);

  pthread_mutex_destroy(&exec->mutex);
  free(exec);
  free(cap);

  /* 1. bounce_release on a ring with no CUDA resources (e.g. failed posix_memalign /
   *    io_uring_queue_init) must NOT touch CUDA or clobber caller's active device. */
  bounce_ring_t* ring_nocuda = calloc(1, sizeof(*ring_nocuda));
  assert(ring_nocuda != NULL);
  ring_nocuda->device = 1;
  ring_nocuda->buffers = calloc(1, 64);
  pthread_mutex_init(&ring_nocuda->mutex, NULL);
  pthread_cond_init(&ring_nocuda->ready, NULL);
  pthread_cond_init(&ring_nocuda->available, NULL);
  pthread_cond_init(&ring_nocuda->drained, NULL);
  cuda_stub_reset(0);
  bounce_release(ring_nocuda);
  assert(g_set_device_calls == 0);
  assert(g_host_unregister_calls == 0);
  assert(g_stream_destroy_calls == 0);
  assert(g_current_device == 0);

  /* 2. bounce_release with stream + registered buffer binds ring->device, releases
   *    both, and restores caller device 0. */
  bounce_ring_t* ring_cuda = calloc(1, sizeof(*ring_cuda));
  assert(ring_cuda != NULL);
  ring_cuda->device = 1;
  ring_cuda->buffers = calloc(1, 64);
  ring_cuda->stream = (cudaStream_t)(uintptr_t)0x10;
  ring_cuda->registered = true;
  pthread_mutex_init(&ring_cuda->mutex, NULL);
  pthread_cond_init(&ring_cuda->ready, NULL);
  pthread_cond_init(&ring_cuda->available, NULL);
  pthread_cond_init(&ring_cuda->drained, NULL);
  cuda_stub_reset(0);
  bounce_release(ring_cuda);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  assert(g_host_unregister_calls == 1);
  assert(g_stream_destroy_calls == 1);
  assert(g_current_device == 0);

  /* 3. bounce_release when cudaGetDevice fails must NOT restore garbage device. */
  bounce_ring_t* ring_noget = calloc(1, sizeof(*ring_noget));
  assert(ring_noget != NULL);
  ring_noget->device = 1;
  ring_noget->buffers = calloc(1, 64);
  ring_noget->stream = (cudaStream_t)(uintptr_t)0x10;
  ring_noget->registered = true;
  pthread_mutex_init(&ring_noget->mutex, NULL);
  pthread_cond_init(&ring_noget->ready, NULL);
  pthread_cond_init(&ring_noget->available, NULL);
  pthread_cond_init(&ring_noget->drained, NULL);
  cuda_stub_reset(0);
  g_get_device_rc = cudaErrorInitializationError;
  bounce_release(ring_noget);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  assert(g_host_unregister_calls == 1);
  assert(g_stream_destroy_calls == 1);

  /* 4. bounce_release with ring->unsafe retains DMA buffers (no cudaHostUnregister,
   *    no free) while still destroying stream with safe device restore; when stream
   *    is NULL under unsafe, CUDA is not touched at all. */
  char* retained_buf = calloc(1, 64);
  assert(retained_buf != NULL);
  bounce_ring_t* ring_unsafe = calloc(1, sizeof(*ring_unsafe));
  assert(ring_unsafe != NULL);
  ring_unsafe->device = 1;
  ring_unsafe->buffers = retained_buf;
  ring_unsafe->stream = (cudaStream_t)(uintptr_t)0x10;
  ring_unsafe->registered = true;
  ring_unsafe->unsafe = true;
  pthread_mutex_init(&ring_unsafe->mutex, NULL);
  pthread_cond_init(&ring_unsafe->ready, NULL);
  pthread_cond_init(&ring_unsafe->available, NULL);
  pthread_cond_init(&ring_unsafe->drained, NULL);
  cuda_stub_reset(0);
  bounce_release(ring_unsafe);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  assert(g_stream_destroy_calls == 1);
  assert(g_host_unregister_calls == 0);
  free(retained_buf);

  char* retained_buf2 = calloc(1, 64);
  assert(retained_buf2 != NULL);
  bounce_ring_t* ring_unsafe_nostream = calloc(1, sizeof(*ring_unsafe_nostream));
  assert(ring_unsafe_nostream != NULL);
  ring_unsafe_nostream->device = 1;
  ring_unsafe_nostream->buffers = retained_buf2;
  ring_unsafe_nostream->registered = true;
  ring_unsafe_nostream->unsafe = true;
  pthread_mutex_init(&ring_unsafe_nostream->mutex, NULL);
  pthread_cond_init(&ring_unsafe_nostream->ready, NULL);
  pthread_cond_init(&ring_unsafe_nostream->available, NULL);
  pthread_cond_init(&ring_unsafe_nostream->drained, NULL);
  cuda_stub_reset(0);
  bounce_release(ring_unsafe_nostream);
  assert(g_set_device_calls == 0);
  assert(g_host_unregister_calls == 0);
  assert(g_stream_destroy_calls == 0);
  free(retained_buf2);

  /* 5. bounce_release fail-closed on cudaStreamSynchronize error retains buffers & stream,
   *    restoring caller device 0. */
  char* retained_sync = calloc(1, 64);
  assert(retained_sync != NULL);
  bounce_ring_t* ring_sync_fail = calloc(1, sizeof(*ring_sync_fail));
  assert(ring_sync_fail != NULL);
  ring_sync_fail->device = 1;
  ring_sync_fail->buffers = retained_sync;
  ring_sync_fail->stream = (cudaStream_t)(uintptr_t)0x10;
  ring_sync_fail->registered = true;
  pthread_mutex_init(&ring_sync_fail->mutex, NULL);
  pthread_cond_init(&ring_sync_fail->ready, NULL);
  pthread_cond_init(&ring_sync_fail->available, NULL);
  pthread_cond_init(&ring_sync_fail->drained, NULL);
  cuda_stub_reset(0);
  g_stream_sync_rc = cudaErrorInitializationError;
  bounce_release(ring_sync_fail);
  assert(g_stream_sync_calls == 1);
  assert(g_stream_sync_device == 1);
  assert(g_stream_destroy_calls == 0);
  assert(g_host_unregister_calls == 0);
  assert(g_current_device == 0);
  assert(g_set_device_calls == 2);
  assert(g_set_device_history[0] == 1);
  assert(g_set_device_history[1] == 0);
  free(retained_sync);

  /* 6. bounce_release fail-closed on cudaSetDevice error skips CUDA ops and spurious restore. */
  char* retained_sd = calloc(1, 64);
  assert(retained_sd != NULL);
  bounce_ring_t* ring_sd_fail = calloc(1, sizeof(*ring_sd_fail));
  assert(ring_sd_fail != NULL);
  ring_sd_fail->device = 1;
  ring_sd_fail->buffers = retained_sd;
  ring_sd_fail->stream = (cudaStream_t)(uintptr_t)0x10;
  ring_sd_fail->registered = true;
  pthread_mutex_init(&ring_sd_fail->mutex, NULL);
  pthread_cond_init(&ring_sd_fail->ready, NULL);
  pthread_cond_init(&ring_sd_fail->available, NULL);
  pthread_cond_init(&ring_sd_fail->drained, NULL);
  cuda_stub_reset(0);
  g_set_device_rc = cudaErrorInitializationError;
  bounce_release(ring_sd_fail);
  assert(g_stream_sync_calls == 0);
  assert(g_stream_destroy_calls == 0);
  assert(g_host_unregister_calls == 0);
  assert(g_set_device_calls == 1);
  assert(g_set_device_history[0] == 1);
  free(retained_sd);

  /* 7. bounce_release fail-closed on cudaHostUnregister error retains buffers. */
  char* retained_unreg = calloc(1, 64);
  assert(retained_unreg != NULL);
  bounce_ring_t* ring_unreg_fail = calloc(1, sizeof(*ring_unreg_fail));
  assert(ring_unreg_fail != NULL);
  ring_unreg_fail->device = 1;
  ring_unreg_fail->buffers = retained_unreg;
  ring_unreg_fail->stream = (cudaStream_t)(uintptr_t)0x10;
  ring_unreg_fail->registered = true;
  pthread_mutex_init(&ring_unreg_fail->mutex, NULL);
  pthread_cond_init(&ring_unreg_fail->ready, NULL);
  pthread_cond_init(&ring_unreg_fail->available, NULL);
  pthread_cond_init(&ring_unreg_fail->drained, NULL);
  cuda_stub_reset(0);
  g_host_unregister_rc = cudaErrorInitializationError;
  bounce_release(ring_unreg_fail);
  assert(g_stream_destroy_calls == 1);
  assert(g_host_unregister_calls == 1);
  assert(g_current_device == 0);
  free(retained_unreg);
  return 0;
}
"""


def _find_c99_compiler() -> list[str]:
    compiler = shlex.split(os.environ.get("CC", "cc"))
    if not compiler or not shutil.which(compiler[0]):
        pytest.skip("C99 compiler (CC or cc) is not available")
    compiler[0] = shutil.which(compiler[0]) or compiler[0]
    return compiler


def _compile_and_run(tmp_path: Path, name: str, source: str) -> None:
    if os.name == "nt":
        pytest.skip("GDS and POSIX batch loader C sources are Linux-only")
    compiler = _find_c99_compiler()
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir(exist_ok=True)
    for header_name, content in _FAKE_HEADERS.items():
        (stub_dir / header_name).write_text(content, encoding="utf-8")
    src_path = tmp_path / f"{name}.c"
    bin_path = tmp_path / name
    src_path.write_text(source, encoding="utf-8")
    cmd = [
        *compiler,
        "-O2",
        "-std=c99",
        "-pthread",
        "-D_FILE_OFFSET_BITS=64",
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
        [str(bin_path)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert run.returncode == 0, (
        f"{name} failed (rc={run.returncode}):\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}"
    )


def test_gds_reader_and_owner_device_restore_and_locking(tmp_path: Path) -> None:
    _compile_and_run(tmp_path, "test_gds_guards", _GDS_HARNESS_C)


def test_batch_executor_restores_cuda_device(tmp_path: Path) -> None:
    _compile_and_run(tmp_path, "test_batch_guards", _BATCH_HARNESS_C)
