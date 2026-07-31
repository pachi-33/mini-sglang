import pytest


@pytest.fixture(autouse=True)
def _reset_tp_info():
    """Reset the module-level TP info so each test can call set_tp_info once.

    set_tp_info raises if called twice in one process; without this reset,
    any two tests that both call it (same file or across files) fail."""
    import minisgl.distributed.info as _info

    _info._TP_INFO = None
    yield
    _info._TP_INFO = None
