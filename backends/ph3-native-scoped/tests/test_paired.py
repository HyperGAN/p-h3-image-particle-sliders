from pathlib import Path
import pytest
import torch

import scoped_owner_check as fixture
from particle_sliders.joint2 import pair_condition
from particle_sliders.backends import PreparedResponse
from particle_sliders.export_v2 import EXPORT_V2, export_weights, verify_receipt
from ph3_native_scoped.cache import prepared_digest
from ph3_native_scoped.native_runtime.bridge import NativeRow
from ph3_native_scoped.util import equal, read_packet
import ph3_native_paired as cycle28
from ph3_native_paired import joint2
from ph3_native_paired.joint2 import PackedCritic, save_prepared_cache
from ph3_sliders import open_training, open_inference


def test_real_native_tokens_share_psi_without_noise_or_padding_in_engine():
    critic = PackedCritic([(3, 4), (2, 2)]).eval()
    x, n = torch.randn(2, 16), torch.randn(2, 16)
    assert torch.equal(critic(torch.zeros_like(x), pair_condition(x, n)), torch.zeros(2))
    r = torch.randn(2, 16)
    t, c, m = critic._tokens(x), critic._tokens(x + r), critic._tokens(n)
    torch.testing.assert_close(critic(r, pair_condition(x, n)), 0.5 * (critic.j(c, t, m) - critic.j(t, c, m)))
    x.requires_grad_()
    critic(x, pair_condition(x, n)).sum().backward()
    assert (x.grad[:, :12].abs().sum(1) > 0).all() and (x.grad[:, 12:].abs().sum(1) > 0).all()


def test_native_owner_pair_update_full_continue_and_raw_response(tmp_path):
    host = fixture.host_fixture()
    identity, config = fixture.identity_fixture(), fixture.config_fixture()
    neutral, target = [
        host.conditioning(name, torch.full((1, 3, 4), val))
        for name, val in (("neutral", 0.1), ("target", 0.3))
    ]
    rows = []
    for position, path in enumerate(("neutral", "positive")):
        state = host.initial_state(31)
        row = NativeRow(state, neutral, target, "scene", 31, path, position, float(host.timesteps[position]))
        rows.append(
            PreparedResponse(
                row,
                host.response(host.velocity(state, target, position)),
                host.response(host.velocity(state, neutral, position)),
            )
        )
    origins = [
        dict(
            row_index=i,
            completed=True,
            kind="NEW-synthetic-software-data",
            prepared_sha256=prepared_digest(row),
            completed_output_receipt=None,
        )
        for i, row in enumerate(rows)
    ]
    cache = save_prepared_cache(
        tmp_path / "teachers.pt",
        host=host,
        identity=identity,
        config=config,
        prepared=rows,
        teacher_origins=origins,
        cache_id="cpu fixture",
    )
    kwargs = dict(cohort_id="tiny", identity=identity, config=config, owner_admission=lambda request: True)
    with open_training(host, cache, tmp_path / "fresh", **kwargs) as fit:
        assert fit.metadata["binding"]["formulation"] == "particle-joint2-r16-v1"
        assert type(fit.game).__name__ == "Joint2Game" and isinstance(fit.game.critic, PackedCritic)
        assert {id(b.net) for b in fit.backend.network.branches} == {id(fit.backend.network.net)}
        torch.testing.assert_close(fit.game.evaluate(0), rows[0].neutral, atol=0, rtol=0)
        fit.update()
        saved = fit.save()
        assert read_packet(saved)["export_policy"] == EXPORT_V2
        fit.update()
        end = fit.game.state_dict()
        raw = fit.export(tmp_path / "raw.pt")
        assert equal(end, fit.game.state_dict())
        proof = verify_receipt(raw.path)
        assert proof["full_sha256"] == fit.save().sha256
        assert proof["completed_steps"] == 2 and proof["validation_examples"] == 0
        with export_weights(fit.game, groups=["scene", "scene"]):
            y = fit.game.evaluate(0)
        entry = fit.entry_FULL
    assert host.adapter is None
    with open_training(host, cache, tmp_path / "resumed", mode="resume", resume=saved, **kwargs) as fit:
        fit.update()
        assert equal(end, fit.game.state_dict())
        continued = fit.export(tmp_path / "continued.pt")
        assert equal(read_packet(raw)["network"], read_packet(continued)["network"])
    with open_training(host, cache, tmp_path / "entry", mode="resume", resume=entry, **kwargs) as fit:
        assert fit.step == 0 and fit.metadata["export_policy"] == EXPORT_V2
    with open_inference(host, raw, identity=identity, owner_admission=lambda request: True) as use:
        actual = use.response(rows[0].row, strength=1.0)
        torch.testing.assert_close(actual, y, atol=0, rtol=0)
        assert not torch.equal(actual, rows[0].neutral)
        from ph3_native_scoped.scheduling import rollout

        state, trace = rollout(use, neutral, 42, strength=0.3, step_gains=[1.0] * len(host.timesteps))
        expected = host.rollout(neutral, 42, strength=0.3)
        torch.testing.assert_close(state.image, expected.image)
        torch.testing.assert_close(state.audio, expected.audio)
        assert len(trace["native_timesteps"]) == len(host.timesteps)
    Path(raw.path + ".export-v2.json").unlink()
    with pytest.raises(FileNotFoundError, match="export-v2"):
        open_inference(host, raw, identity=identity, owner_admission=lambda request: True)


def test_original_joint2_snapshot_has_no_delivery_policy_on_resume(tmp_path):
    host = fixture.host_fixture()
    identity, config = fixture.identity_fixture(), fixture.config_fixture()
    cache, _ = fixture.cache_fixture(tmp_path, host, config)
    kwargs = dict(cohort_id="snapshot", identity=identity, config=config, owner_admission=lambda request: True)
    with joint2.open_training(host, cache, tmp_path / "original", **kwargs) as fit:
        fit.update()
        saved = fit.save()
    with open_training(host, cache, tmp_path / "continued", mode="resume", resume=saved, **kwargs) as fit:
        assert type(fit) is joint2.Session and fit.step == 1
        raw = fit.export(tmp_path / "snapshot.pt")
        assert "export_policy" not in read_packet(raw)


def test_archived_cycle28_raw_and_full_keep_their_original_implementation(tmp_path):
    from hashlib import sha256

    # Archived RAWs bind this file's sha256 and FULLs its module name and source:
    # the package __init__ stays the pre-port cycle28 module byte for byte.
    assert cycle28.__name__ == "ph3_native_paired" and cycle28.PROFILE == "anima-2b-v2"
    assert type(joint2.PackedCritic([(3, 4), (2, 2)])).__module__ == "ph3_native_paired.joint2"
    assert sha256(Path(cycle28.__file__).read_bytes()).hexdigest() == (
        "ba6b06b56452c1591d680fa18e9ea3fbaed0cc78e02bc83912d33515b3c1612a")
    host = fixture.host_fixture()
    identity, config = fixture.identity_fixture(), fixture.config_fixture()
    cache, prepared = fixture.cache_fixture(tmp_path, host, config)
    kwargs = dict(cohort_id="archived", identity=identity, config=config, owner_admission=lambda request: True)
    with cycle28.open_training(host, cache, tmp_path / "archived", **kwargs) as fit:
        assert fit.metadata["binding"]["formulation"] == "anima-2b-v2"
        fit.update()
        saved = fit.save()
        y = fit.game.evaluate(0)
        raw = fit.export(tmp_path / "archived.pt")
    with open_training(host, cache, tmp_path / "continued", mode="resume", resume=saved, **kwargs) as fit:
        assert type(fit.game).__name__ == "AnimaV2Game" and fit.step == 1
    with open_inference(host, raw, identity=identity, owner_admission=lambda request: True) as use:
        assert type(use) is cycle28.PairedInference
        torch.testing.assert_close(use.response(prepared[0].row, strength=1.0), y, atol=0, rtol=0)
