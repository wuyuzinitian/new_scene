"""Ensure Kit interrupts reach the task's normal failure-report/cleanup path."""
import signal

_received_signal=None


def received_interrupt_signal():
    return _received_signal


def raise_pending_interrupt():
    if _received_signal is not None:raise GraspRunInterrupted(_received_signal)


class GraspRunInterrupted(KeyboardInterrupt):
    def __init__(self,signum):
        self.signal_number=int(signum)
        super().__init__(f'Grasp run interrupted by signal {self.signal_number}')


def install_interrupt_handlers():
    def interrupt(signum,_frame):
        global _received_signal
        _received_signal=int(signum)
        raise GraspRunInterrupted(signum)
    for signum in (signal.SIGINT,signal.SIGTERM):
        signal.signal(signum,interrupt)
