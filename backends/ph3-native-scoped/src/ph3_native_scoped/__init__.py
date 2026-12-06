"""Opt-in fresh p-h3-image native runtime APIs; no default registration changes."""

PROFILE = "ph3-image-coupled-audio-cached-explicit-scoped-pg0160-v1"


def configuration(**options):
    from ._config import configuration as make

    return make(**options)


def save_prepared_cache(*args, **kwargs):
    from ph3_native_paired import save_prepared_cache as save

    return save(*args, **kwargs)


def open_training(*args, **kwargs):
    from ph3_native_paired import open_training as train
    return train(*args, **kwargs)


def open_inference(*args, **kwargs):
    from ph3_native_paired import open_inference as sample
    return sample(*args, **kwargs)
