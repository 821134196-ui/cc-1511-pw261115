"""Pointwise Delivery — fault-tolerant CPU multi-process training architecture.

The package implements a synchronous, version-bound training protocol with:

* workers that durably fix local contributions (WAL records) *before* a global
  commit exists;
* version-tagged reports so late/old-round reports (e.g. arriving after a
  worker has switched data shards) are routed to the correct reduction;
* parameter commits, reduction composition and restart selection all bound to
  an immutable :class:`~pointwise.version.VersionedPlan` / training version;
* a recovery planner that chooses between reusing already-fixed local
  contributions and recomputing whole slots/rounds;
* an explainable, ledgered reclamation policy for old reduction data after
  snapshots;
* an auditor that cross-checks committed parameters against the parameters
  that actually participated (shard fingerprints + fixed records), using lost
  receipts and repeated worker failures as reconciliation evidence.

Only the Python standard library is required.  Worker execution uses
``multiprocessing`` processes and real CPU arithmetic.
"""

__version__ = "1.0.0"

from .canon import digest, canonical_json, atomic_write_json, read_json, fsync_dir  # noqa: F401
from .version import (  # noqa: F401
    Slot,
    VersionedPlan,
    TrainingVersion,
    GENESIS_SEQ,
    GENESIS_VERSION_ID,
)
from .model import ModelSpec, init_params, compute_shard_contribution, reduce_contributions, mse_loss  # noqa: F401
from .data import Shard, build_dataset, split_shards, load_shard, fingerprint_shard  # noqa: F401
from .records import LocalContributionRecord, LocalRecordStore  # noqa: F401
from .coordinator import Coordinator, CommitRecord, Report, Receipt, IngestOutcome  # noqa: F401
from .snapshot import SnapshotManager, SnapshotHandle  # noqa: F401
from .recovery import RecoveryPlanner, RecoveryDecision, SlotDecision, RestartSelection  # noqa: F401
from .gc import GcPolicy, GcPlanner, GcExecutor, RetentionDecision, GcBatch  # noqa: F401
from .audit import Auditor, AuditReport  # noqa: F401
from .faults import FaultPlan, FaultInjector, DrillEventLog  # noqa: F401
