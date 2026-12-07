"""pyjs.set_main_loop_callback / cancel_main_loop (emscripten's main loop)
and the asyncio loop policy."""

import asyncio
import ctypes
import warnings
from contextlib import contextmanager

import pytest

import pyjs


async def _calls(n, fps):
    """start a main loop, wait for `n` calls, cancel it: the `dt` values"""
    done = asyncio.get_event_loop().create_future()
    dts = []

    def callback(dt):
        dts.append(dt)
        if len(dts) == n and not done.done():
            done.set_result(None)

    pyjs.set_main_loop_callback(callback, fps)
    try:
        # (a hang guard only)
        await asyncio.wait_for(done, 30)
    finally:
        pyjs.cancel_main_loop()
    return dts


async def test_main_loop_calls_and_stops():
    dts = await _calls(3, fps=100)
    assert len(dts) >= 3
    assert all(dt >= 0 for dt in dts)
    # after cancel_main_loop no more calls
    count = len(dts)
    await asyncio.sleep(0.1)
    assert len(dts) == count


async def test_main_loop_can_be_started_again():
    """Cancelling a callback does not prevent starting a new one."""
    await _calls(2, fps=100)
    assert len(await _calls(2, fps=100)) >= 2


async def test_replacing_a_running_main_loop_warns():
    first = []
    pyjs.set_main_loop_callback(first.append, 100)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            done = asyncio.get_event_loop().create_future()
            pyjs.set_main_loop_callback(lambda dt: done.done() or done.set_result(None), 100)
        assert any("already set" in str(w.message) for w in caught)
        await asyncio.wait_for(done, 30)
    finally:
        pyjs.cancel_main_loop()


def test_cancel_without_a_main_loop_warns():
    with pytest.warns(UserWarning, match="No main loop"):
        pyjs.cancel_main_loop()


@contextmanager
def _foreign_main_loop(callback):
    """A C main loop installed independently of pyjs, as SDL installs one."""
    lib = ctypes.CDLL(None)
    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
    iterate = callback_type(lambda unused: callback())
    start = lib.emscripten_set_main_loop_arg
    start.argtypes = [callback_type, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    start.restype = None
    cancel = lib.emscripten_cancel_main_loop
    cancel.argtypes = []
    cancel.restype = None
    cancel()
    start(iterate, None, 100, 0)
    try:
        yield
    finally:
        cancel()
        # Clear any stale Python callback after the native loop has stopped.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pyjs.cancel_main_loop()


async def test_foreign_main_loop_survives_rejected_registration_and_cancel():
    done = asyncio.get_event_loop().create_future()
    with _foreign_main_loop(lambda: done.done() or done.set_result(None)):
        await asyncio.wait_for(done, 30)
        with pytest.raises(RuntimeError, match="another library"):
            pyjs.set_main_loop_callback(lambda dt: None, 100)
        # A failed registration must not leave a Python callback installed.
        done = asyncio.get_event_loop().create_future()
        with pytest.warns(UserWarning, match="No main loop"):
            pyjs.cancel_main_loop()
        await asyncio.wait_for(done, 30)


@pytest.mark.parametrize("operation", ["cancel", "replace"])
async def test_foreign_takeover_is_not_interrupted(operation):
    pyjs.set_main_loop_callback(lambda dt: None, 100)
    done = asyncio.get_event_loop().create_future()
    with _foreign_main_loop(lambda: done.done() or done.set_result(None)):
        await asyncio.wait_for(done, 30)
        done = asyncio.get_event_loop().create_future()
        if operation == "cancel":
            pyjs.cancel_main_loop()
        else:
            with pytest.warns(UserWarning, match="already set"):
                with pytest.raises(RuntimeError, match="another library"):
                    pyjs.set_main_loop_callback(lambda dt: None, 100)
        await asyncio.wait_for(done, 30)


async def test_failed_replacement_preserves_running_callback():
    done = asyncio.get_event_loop().create_future()
    pyjs.set_main_loop_callback(lambda dt: done.done() or done.set_result(None), 100)
    try:
        await asyncio.wait_for(done, 30)
        done = asyncio.get_event_loop().create_future()
        with pytest.warns(UserWarning, match="already set"):
            with pytest.raises(ValueError):
                pyjs.set_main_loop_callback(lambda dt: None, "invalid fps")
        await asyncio.wait_for(done, 30)
    finally:
        pyjs.cancel_main_loop()


def test_event_loop_policy():
    """the policy hands out the one WebLoop: the same loop every time, also
    from asyncio.get_event_loop()"""
    policy = asyncio.get_event_loop_policy()
    assert isinstance(policy, pyjs.WebLoopPolicy)
    loop = policy.get_event_loop()
    assert isinstance(loop, pyjs.WebLoop)
    assert policy.get_event_loop() is loop
    assert asyncio.get_event_loop() is loop


def test_run_until_complete_without_suspension_returns_a_future():
    """where the stack cannot be suspended (a synchronous JavaScript ->
    Python call, like an event handler), run_until_complete schedules and
    returns the future"""
    loop = asyncio.get_event_loop()

    async def seven():
        return 7

    def handler():
        assert not pyjs.can_run_sync()
        return loop.run_until_complete(seven())

    future = pyjs.js.Function("f", "return f();")(handler)
    assert isinstance(future, asyncio.Future)
    # (it runs on the event loop later; nothing waits for it here)
    future.add_done_callback(lambda f: f.result())
