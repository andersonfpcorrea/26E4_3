"""Which remediation mitigates which cause: the one table every consumer of it reads.

The gateway's risk provider uses it to tell whether the task's decision backs an effect, and
the monitor uses it to tell whether the Ledger recorded a remediation worth verifying. A
capability outside every mitigation set, such as storing a postmortem, is not a remediation
and no decision is needed for it.
"""

from collections.abc import Mapping
from types import MappingProxyType

MITIGATIONS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "bad-deploy": frozenset({"rollback", "deploy_freeze"}),
        "latency-flag": frozenset({"set_flag"}),
        "ddb-throttle": frozenset({"set_concurrency"}),
        "capacity": frozenset({"set_concurrency"}),
    }
)

MITIGATION_CAPABILITIES: frozenset[str] = frozenset().union(*MITIGATIONS.values())


def is_mitigation(capability: str) -> bool:
    """Whether the capability remediates some cause."""
    return capability in MITIGATION_CAPABILITIES


def mitigates(cause: str | None, capability: str) -> bool:
    """Whether the capability is a remediation of cause; no cause is mitigated by nothing."""
    return cause is not None and capability in MITIGATIONS.get(cause, frozenset())
