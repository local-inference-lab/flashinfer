"""Offline compiler jobs release executable owners after publishing artifacts."""

from .test_compile_pool_fake_indexing import _run_offline_worker


def test_repeated_worker_jobs_release_unretained_programs_and_preserve_artifacts():
    _run_offline_worker(
        """
        import gc
        import os
        import pickle
        import weakref
        from dataclasses import replace
        from tempfile import TemporaryDirectory

        from b12x.norm import mhc
        from b12x.preparation.device import detect_device
        from b12x._lib import compile_plan, compiler
        from b12x._lib.compile_pool import describe_compilation
        from b12x._lib.program_cache import evict_unretained

        initialize_worker()
        device = detect_device("cuda:0")
        plan = mhc.plan(mhc.Caps(device="cuda:0", max_tokens=1, hidden_size=5120),
                        invocation=dict(operation="collapse"))
        config = plan.contract.default_config(plan.query, device.identity)
        (job,) = plan._compile_jobs(config, device)
        description = describe_compilation(job)
        compile_plan.evict_planning_artifacts()
        factory = compile_pool._factory(job.factory)
        references = []
        collections = []
        gc.disable()
        gc.callbacks.append(lambda phase, info: collections.append((phase, info)))

        def observe_factory(*args, **kwargs):
            result = factory(*args, **kwargs)
            for program in compile_plan.program_keys(result):
                owner = compile_plan._RESIDENT_PROGRAMS[program]
                references.extend((weakref.ref(owner), weakref.ref(owner._executable)))
            return result

        observed_job = replace(job, factory="__main__:observe_factory")
        payload = pickle.dumps(observed_job)
        with TemporaryDirectory() as cache:
            os.environ["B12X_COMPILE_CACHE_DIR"] = cache
            before = compiler.compile_cache_info()["compile_misses"]
            first = compile_pool._run_job(payload, description.programs)
            assert first[0] == os.getpid()
            assert first[1] > 0 and first[2] == 0
            assert first[3] == description.programs
            assert references and all(owner() is None for owner in references), (
                "a completed compiler job retained an executable owner"
            )
            assert all(compile_plan.compiled_program_available(program)
                       for program in description.programs)
            for _ in range(3):
                completed = compile_pool._run_job(payload, description.programs)
                assert completed == (os.getpid(), 0, 0, description.programs)
                assert all(owner() is None for owner in references)
            assert compiler.compile_cache_info()["compile_misses"] == before + first[1]
            assert not collections, "compiler jobs forced collection of the worker heap"

            references.clear()
            with compile_plan.retain_compiled_programs() as retained:
                completed = compile_pool._run_job(payload, description.programs)
                assert completed == (os.getpid(), 0, 0, description.programs)
                assert references and all(owner() is not None for owner in references)
            assert all(owner() is not None for owner in references)
            del retained
            evict_unretained(())
            gc.collect()
            assert all(owner() is None for owner in references)

            unexpected = compile_plan.ProgramKey("cute", "unexpected", "unexpected")
            try:
                compile_pool._run_job(payload, (unexpected,))
            except RuntimeError as error:
                assert observed_job.factory in str(error)
                assert "factory program keys changed" in str(error)
                assert "planned-only" in str(error) and "compiled-only" in str(error)
            else:
                raise AssertionError("compiler job accepted different program keys")
            assert compiler.compile_cache_info()["compile_misses"] == before + first[1]
        assert not torch.cuda.is_initialized()
        """
    )


def test_compile_pool_releases_activity_on_init_failure_and_close(monkeypatch):
    import gc
    import multiprocessing
    from types import SimpleNamespace
    import weakref
    import pytest

    from b12x._lib import compile_pool

    class _FakeLock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeArray:
        def __init__(self, initial):
            self._data = list(initial)
            self._lock = _FakeLock()

        def get_lock(self):
            return self._lock

        def __getitem__(self, index):
            return self._data[index]

    class _FakePool:
        def __init__(self):
            self._pool = [
                SimpleNamespace(exitcode=None),
                SimpleNamespace(exitcode=None),
            ]
            self.closed = False
            self.terminated = False
            self.joined = False

        def close(self):
            self.closed = True

        def terminate(self):
            self.terminated = True

        def join(self):
            self.joined = True

    activity_refs = []

    class _FailingContext:
        def Array(self, typecode, initializer):
            arr = _FakeArray(initializer)
            activity_refs.append(weakref.ref(arr))
            return arr

        def Pool(self, **kwargs):
            raise RuntimeError("spawn failed")

    monkeypatch.setattr(
        multiprocessing, "get_context", lambda method: _FailingContext()
    )
    with pytest.raises(RuntimeError, match="spawn failed"):
        compile_pool.CompilePool(
            workers=1,
            device_ordinal=0,
            compute_capability=(12, 0),
            device_uuid="gpu-0",
            product_name="Blackwell",
            sm_count=170,
            max_shared_memory_per_block=99 << 10,
            max_shared_memory_per_multiprocessor=100 << 10,
        )
    gc.collect()
    assert len(activity_refs) == 1
    assert activity_refs[0]() is None

    fake_pool = _FakePool()
    fake_activity = _FakeArray((2, 5))

    class _OkContext:
        def Array(self, typecode, initializer):
            return fake_activity

        def Pool(self, **kwargs):
            return fake_pool

    monkeypatch.setattr(multiprocessing, "get_context", lambda method: _OkContext())
    pool = compile_pool.CompilePool(
        workers=2,
        device_ordinal=0,
        compute_capability=(12, 0),
        device_uuid="gpu-0",
        product_name="Blackwell",
        sm_count=170,
        max_shared_memory_per_block=99 << 10,
        max_shared_memory_per_multiprocessor=100 << 10,
    )
    assert pool.active_compilations == 2
    assert pool.summary().peak_parallel_cute_compilations == 5

    pool.close()
    assert fake_pool.closed and fake_pool.joined
    assert pool._activity is None
    assert pool._workers == ()
    assert pool.active_compilations == 0
    assert pool.summary().peak_parallel_cute_compilations == 5
    # Second close is a safe no-op.
    pool.close()
    # Post-close wait/wait_any/wait_for_progress/descriptions fail immediately
    # rather than hanging after _workers is cleared.
    uncompleted = compile_pool.ProgramKey("cute", "uncompleted", "uncompleted")
    with pytest.raises(RuntimeError, match="compiler pool is closed"):
        pool.wait((uncompleted,))
    with pytest.raises(RuntimeError, match="compiler pool is closed"):
        pool.wait_for_progress()
    with pytest.raises(RuntimeError, match="compiler pool is closed"):
        pool.descriptions((b"missing",))

    # Exception during wait_for_progress still terminates pool and clears _activity.
    fake_pool2 = _FakePool()
    fake_activity2 = _FakeArray((1, 3))

    class _OkContext2:
        def Array(self, typecode, initializer):
            return fake_activity2

        def Pool(self, **kwargs):
            return fake_pool2

    monkeypatch.setattr(multiprocessing, "get_context", lambda method: _OkContext2())
    pool2 = compile_pool.CompilePool(
        workers=2,
        device_ordinal=0,
        compute_capability=(12, 0),
        device_uuid="gpu-0",
        product_name="Blackwell",
        sm_count=170,
        max_shared_memory_per_block=99 << 10,
        max_shared_memory_per_multiprocessor=100 << 10,
    )
    pool2._inflight = 1
    monkeypatch.setattr(
        pool2,
        "wait_for_progress",
        lambda: (_ for _ in ()).throw(RuntimeError("worker crashed")),
    )
    with pytest.raises(RuntimeError, match="worker crashed"):
        pool2.close()
    assert fake_pool2.terminated and fake_pool2.joined
    assert pool2._activity is None
    assert pool2._workers == ()
    assert pool2.summary().peak_parallel_cute_compilations == 3
