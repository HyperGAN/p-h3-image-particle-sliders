"""P-H3 fixed-bank product adapter. Importing this package loads no model runtime."""

__version__ = "0.3.0.dev0"


def open_training(*args, **kwargs):
    """Use paired P-H3 training with the installed native owner and completed teacher cache."""
    from ph3_native_paired import open_training as run
    return run(*args, **kwargs)


def open_inference(*args, **kwargs):
    from ph3_native_paired import open_inference as run
    return run(*args, **kwargs)
