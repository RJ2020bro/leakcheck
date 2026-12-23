"""LeakCheck: how much do evaluation shortcuts inflate EEG decoding accuracy?"""
from leakcheck.audit import AuditReport, audit
from leakcheck.split import PurgedTrialSplit, SplitReport, inspect_split

__all__ = ["AuditReport", "PurgedTrialSplit", "SplitReport", "audit", "inspect_split"]
__version__ = "0.3.0"
