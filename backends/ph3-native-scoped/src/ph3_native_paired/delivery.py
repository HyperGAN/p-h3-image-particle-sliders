"""Native P-H3 delivery, separate from the source-bound Joint2 game and entry snapshots."""

from contextlib import contextmanager
import json
from pathlib import Path

from particle_sliders.export_v2 import EXPORT_V2, export_weights, verify_receipt, write_receipt
from ph3_native_scoped.util import write_json

from . import joint2

open_inference = joint2.open_inference


def _entry_policy(full):
    # The original session writes its immutable entry FULL before handing it
    # to us. Preserve those bytes. Later FULLs carry the policy directly.
    return {"schema": "ph3-entry-export-policy-v1", "policy": EXPORT_V2, "full_sha256": full.sha256}


def is_delivery(checkpoint, saved):
    """Use the typed packet already read for dispatch. The native reader rechecks the same SHA."""
    if "export_policy" in saved:
        if saved["export_policy"] != EXPORT_V2:
            raise ValueError("Unknown P-H3 export policy")
        if saved.get("schema") == "ph3-paired-raw-v1":
            proof = verify_receipt(checkpoint.path)
            if proof["sha256"] != checkpoint.sha256 or proof["completed_steps"] != saved["completed_steps"]:
                raise ValueError("P-H3 delivery proof differs from its RAW")
        return True
    path = Path(checkpoint.path + ".policy.json")
    if saved.get("schema") != "ph3-paired-full-v1" or not path.exists():
        return False
    if json.loads(path.read_bytes()) != _entry_policy(checkpoint):
        raise ValueError("P-H3 entry policy differs from its FULL")
    return True


class DeliverySession(joint2.Session):
    def __init__(self, session):
        super().__init__(session.game, session.backend, dict(session.metadata, export_policy=EXPORT_V2),
                         session.initialization, session.directory, session.callback)
        self.entry_FULL, self.entry_RAW = session.entry_FULL, session.entry_RAW
        self._saved_step, self._full = self.step, self.entry_FULL
        write_json(self.entry_FULL.path + ".policy.json", _entry_policy(self.entry_FULL))

    def save(self):
        self.require_open()
        if self._saved_step != self.step:
            self._full = super().save()
            self._saved_step = self.step
        return self._full

    def export(self, path):
        full = self.save()
        m = self.metadata
        joint2._admit(self.callback, "native-packed-response", m["binding"]["model"],
                      m["cohort"], m["cache"], self.step)
        with export_weights(self.game, groups=lambda _, prepared: prepared.row.scene) as receipt:
            raw = super().export(path)
        write_receipt(raw.path, dict(receipt, full_sha256=full.sha256, completed_steps=self.step))
        return raw


@contextmanager
def open_training(host, cache, directory, *, resume=None, **kwargs):
    with joint2.open_training(host, cache, directory, resume=resume, **kwargs) as session:
        yield DeliverySession(session)
