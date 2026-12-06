from pathlib import Path
import torch

import scoped_owner_check as fixture
from particle_sliders.anima_v2 import pair_condition
from particle_sliders.backends import PreparedResponse
from ph3_native_scoped.cache import prepared_digest
from ph3_native_scoped.native_runtime.bridge import NativeRow
from ph3_native_scoped.util import equal
from ph3_native_paired import PackedCritic, save_prepared_cache
from ph3_sliders import open_training, open_inference


def test_real_native_tokens_share_psi_without_noise_or_padding_in_engine():
    critic = PackedCritic([(3, 4), (2, 2)]).eval()
    x, n = torch.randn(2, 16), torch.randn(2, 16)
    torch.testing.assert_close(critic(torch.zeros_like(x), pair_condition(x, n)), torch.zeros(2))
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
        torch.testing.assert_close(fit.game.evaluate(0), rows[0].neutral, atol=0, rtol=0)
        fit.update()
        saved = fit.save()
        fit.update()
        end = fit.game.state_dict()
        y = fit.game.evaluate(0)
        raw = fit.export(tmp_path / "raw.pt")
    assert host.adapter is None
    with open_training(host, cache, tmp_path / "resumed", mode="resume", resume=saved, **kwargs) as fit:
        fit.update()
        assert equal(end, fit.game.state_dict())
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
