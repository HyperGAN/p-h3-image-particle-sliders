"""P-H3 fixed-bank product adapter. Importing this package loads no model runtime."""

__version__ = "0.3.0.dev0"


JOINT2 = "particle-joint2-r16-v1"
CYCLE28 = "anima-2b-v2"


def _implementation(checkpoint):
    """The paired module that wrote a FULL or RAW: joint2, or archived cycle28."""
    import ph3_native_paired
    from ph3_native_paired import joint2
    from ph3_native_scoped.util import read_packet

    saved = read_packet(checkpoint)
    formulation = saved.get("binding", {}).get("formulation")
    modules = {JOINT2: joint2, CYCLE28: ph3_native_paired}
    if formulation not in modules:
        raise ValueError("Unknown paired P-H3 formulation")
    if formulation == JOINT2:
        from ph3_native_paired import delivery

        if delivery.is_delivery(checkpoint, saved):
            return delivery
    return modules[formulation]


def open_training(host, cache, directory, *, resume=None, **kwargs):
    """Use paired P-H3 training with the installed native owner and completed teacher cache.

    Fresh fits train the joint2 winner. A saved FULL resumes with the
    formulation it was written with, so archived cycle28 FULLs keep cycle28.
    """
    if resume is None:
        from ph3_native_paired.delivery import open_training as run
    else:
        run = _implementation(resume).open_training
    return run(host, cache, directory, resume=resume, **kwargs)


def open_inference(host, checkpoint, **kwargs):
    return _implementation(checkpoint).open_inference(host, checkpoint, **kwargs)
