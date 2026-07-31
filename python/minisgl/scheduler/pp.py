from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minisgl.scheduler.config import SchedulerConfig


def pp_stage_main(config: "SchedulerConfig") -> None:
    from minisgl.scheduler import Scheduler

    sched = Scheduler(config)
    try:
        sched.run_forever()
    except KeyboardInterrupt:  # ExitMsg → _process_one_msg → KeyboardInterrupt
        pass
