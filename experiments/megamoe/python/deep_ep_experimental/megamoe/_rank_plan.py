"""Ascend/MoonEP rank planner adapter. Diagnostic materialization is explicit."""
from functools import cached_property
import hashlib
import pickle

from .balancing_plan import _proportional_source_quota, _source_quota, plan_from_quota


RANK_PLANNERS = ("moonep_rank", "moonep_rank_proportional", "moonep_rank_prefix_proportional")


def call_signature(stage, signature):
    digest = hashlib.sha256(pickle.dumps((stage, signature), protocol=4)).digest()
    return int.from_bytes(digest[:8], "little")


def check_admission(status, error=None):
    if status > -16:
        return
    peer, reason = divmod(-status - 16, 16)
    if reason == 9:
        message = "ranks disagree on call signature or microbatch order"
    elif reason == 8:
        message = error or "argument validation or resource preparation failed"
    else:
        message = ", ".join(name for bit, name in ((1, "logical expert ID out of range"),
            (2, "duplicate experts within TopK"), (4, "non-finite route weights")) if reason & bit)
    raise ValueError(f"rank={peer}: {message}")


def rank_control(owner, stage, error, signature):
    result = owner._balance.rank_control(call_signature(stage, signature), error is not None)
    check_admission(int(result.item()), error)


class DeviceRankPlan:
    def __init__(self, physical_ids, mapping, work, home, capacity, proportional=False, defer_status=False):
        self.physical_ids = physical_ids
        self.mapping = mapping
        self._work = work
        self._quota_fn = _proportional_source_quota if proportional else _source_quota
        self._home = home
        self._capacity = capacity
        if not defer_status:
            self.check_status()

    @property
    def status_words(self):
        return self._work[-self.mapping.shape[0]:]

    def check_status(self):
        status = self.status_words.cpu().tolist()
        check_admission(min(status))
        if min(status) < 0:
            raise ValueError("MoonEP allocation requires more replica slots than available")
        self.is_identity = not any(status)

    @cached_property
    def snapshot(self):
        """Materialize host diagnostics only for an explicit reader."""
        world = self.mapping.shape[0]
        e = world * self._home
        # RankWorkspace contains sources[W,E], prefix[E], balance[W], transfers[W,W], alloc[W,E].
        sources = self._work[:world * e].reshape(world, e).cpu().numpy()
        begin = (world + 1) * e + world + world * world
        alloc = self._work[begin:begin + world * e].reshape(world, e).cpu().numpy()
        copies = self.mapping[:, self._home:].contiguous().cpu().numpy()
        return plan_from_quota(sources, copies, self._quota_fn(sources, alloc.T),
                               home_experts=self._home, max_recv_tokens=self._capacity)
