from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ph3_sliders import merge as api


def test_native_target_order_and_raw_selection(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("particle_slider_merging.routed_union")
    assert len(set(api.TARGETS)) == 208
    assert api.TARGETS[0] == "transformer_blocks.0.attn.to_q"
    assert api.TARGETS[200] == "token_refiner.refiner_blocks.0.attn.to_q"
    assert api.TARGETS[-1] == "token_refiner.refiner_blocks.1.attn.to_out.0"
    path = tmp_path / "full.pt"
    torch.save(dict(schema="PH3Image-cached-explicitscoped-typed-FULL-v1", game={}), path)
    with pytest.raises(ValueError, match="native RAW"):
        api._native(path)


def test_rollout_attaches_normal_strength_owner_and_cleans_up(monkeypatch):
    core = pytest.importorskip("particle_slider_merging.routed_union")
    host = SimpleNamespace(adapter=None, targets=api.TARGETS, model=object())
    @contextmanager
    def attach(target, path, **kw):
        assert target is host.model and kw["model"] == api.MODEL and kw["targets"] == api.TARGETS
        yield "union"
    monkeypatch.setattr(core, "attach", attach)
    with pytest.raises(RuntimeError):
        with api.attached_merge(host, "merged.safetensors", model_identity={"revision":api.REVISION}) as union:
            assert host.adapter is union
            raise RuntimeError("cancel rollout")
    assert host.adapter is None


def test_published_int8_native_union_refuses_mixed_raw_profile(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("particle_slider_merging.routed_union")
    path = tmp_path / "raw.pt"
    torch.save(dict(network={}, metadata={}, optimizer_network={}, weights="raw", ema_decay=None), path)
    assert api._profile(path) == api.IDENTITY
    with pytest.raises(ValueError, match="base precision"):
        api._native(path, profile=api.PUBLISHED)
