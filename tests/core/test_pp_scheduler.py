from minisgl.core import RequestAllFinished


def test_request_all_finished_moved_to_core():
    assert issubclass(RequestAllFinished, Exception)
    # llm.py 不再定义自己的 RequestAllFinished（由 e2e 保证行为）
    import minisgl.llm

    assert not hasattr(minisgl.llm, "RequestAllFinished")


def test_scheduler_imports_pp_comm():
    import minisgl.scheduler as sched

    assert hasattr(sched.Scheduler, "pp_rankN_send_result")
