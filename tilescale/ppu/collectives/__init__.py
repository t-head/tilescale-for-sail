"""Stream-ordered collectives. Async calls return a handle owning their buffers."""

from .allgather import allgather
from .allreduce import allreduce
from .alltoall import alltoall, alltoallv
from .reduce_scatter import reduce_scatter
from .dispatch_combine import combine, dispatch, dispatch_plan, DispatchPlan

__all__ = ["allgather", "allreduce", "alltoall", "alltoallv", "reduce_scatter", "combine", "dispatch", "dispatch_plan", "DispatchPlan"]
