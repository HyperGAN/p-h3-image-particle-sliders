"""Fresh paired training on the packed P-H3 image and audio response: the joint2 winner.

Stamp ``particle-joint2-r16-v1``: shared-net rank-16 branches with one width-384
mixing net and the 256 x 4 bank, the joint2 comparator critic and Joint2Game.
The archived cycle28 implementation stays byte-for-byte in this package's
``__init__.py``: archived RAWs bind that file's sha256, and archived FULLs bind
the module name and source of every adapter and critic class. ``ph3_sliders``
routes fresh fits here and archived artifacts to the package itself.
"""

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import math

import torch
from torch import nn
from torch.nn import functional as F

from particle_sliders.joint2 import (
    PROFILE,
    JointComparatorCritic,
    SharedNetBranch,
    geometry,
    initialize_fresh,
    pair_condition,
    shared_net,
    shared_particles,
)
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.backends import bind_native_gradient_checkpointing
from particle_sliders.field_critic import seed_initialization_rng
from particle_sliders.routed_mixer import Mixer
from ph3_native_scoped import cache as native_cache
from ph3_native_scoped.util import new_directory, read_packet, save_packet, tree


OLD_WRAPPER = {
    "file": "__init__.py",
    "bytes": 605,
    "sha256": "aa8bddf474ed833d0ae0dd4130d9ee574588e589bdb1c5da3ead584236a5381c",
}


class PackedCritic(JointComparatorCritic):
    """One joint2 encoder for native image and audio tokens of unequal widths.

    The audio tokens are a second native response field, not a memory channel,
    so the plain antisymmetric form applies over all image and audio tokens.
    """

    def __init__(self, shapes):
        self.shapes = tuple(tuple(s) for s in shapes)
        if len(self.shapes) != 2 or any(len(s) != 2 or min(s) < 1 for s in self.shapes):
            raise ValueError("Expected native [position, channel] shapes for image and audio")
        super().__init__(max(c for _, c in self.shapes), channel_axis=-1)

    def _tokens(self, flat):
        sizes = [math.prod(s) for s in self.shapes]
        parts = flat.split(sizes, dim=1)
        return torch.cat(
            [
                F.pad(p.reshape(len(flat), n, c), (0, self.channels - c))
                for p, (n, c) in zip(parts, self.shapes, strict=True)
            ],
            dim=1,
        )

    def forward(self, response, condition):
        if response.ndim != 2 or condition.shape != (len(response), 2 * response.shape[1]):
            raise ValueError("Expected a packed native field and matching target-neutral pair")
        target, neutral = condition.chunk(2, dim=1)
        reference, context = self._tokens(target), self._tokens(neutral)
        candidate = self._tokens(target + self.response_scale * response)
        return 0.5 * (self.j(candidate, reference, context) - self.j(reference, candidate, context))


class Adapter(nn.Module):
    def __init__(self, host):
        super().__init__()
        self.names = list(host.targets)
        native = [host.model.get_submodule(n) for n in self.names]
        self.particles = shared_particles(device=host.device)
        # One shared mixing net for every branch, owned and saved here once.
        self.net = shared_net(device=host.device)
        self.branches = nn.ModuleList(SharedNetBranch(m.in_features, m.out_features, self.net) for m in native).to(
            host.device
        )
        self.mixer = Mixer(host.model)

    @property
    def scale(self):
        return self.mixer.strengths.get("slider", 0.0)

    def scaled(self, strength):
        if not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Expected a finite native strength in [0,1]")
        return self.mixer.scales({"slider": strength})


class PreparedRows:
    def __init__(self, prepared, cache_id):
        self.prepared, self.cache_id = prepared, cache_id
        self.response_shape = tuple(prepared[0].target.shape)

    def __len__(self):
        return len(self.prepared)

    def __getitem__(self, i):
        return self.prepared[i]

    def identity(self):
        return self.cache_id

    def conditions(self, indices):
        rows = [self.prepared[int(i)] for i in indices]
        return pair_condition(torch.cat([r.target for r in rows]), torch.cat([r.neutral for r in rows]))


class NativeResponse:
    def __init__(self, host, network, binding):
        self.host, self.network, self.binding = host, network, binding

    def metadata(self):
        return self.binding

    def response(self, row, strength=1.0):
        if self.host.adapter is not self.network:
            raise RuntimeError("The paired P-H3 session has closed")
        with self.network.scaled(strength):
            return self.host.response(self.host.velocity(row.state, row.neutral, row.position))

    def generated(self, prepared):
        return self.response(prepared.row, 1.0)


def _load_cache(binding, host, identity):
    """Read pre-transfer caches after verifying their original public wrapper identity."""
    from ph3_native_scoped import ownership
    from particle_sliders.backends import PreparedResponse

    current_sources = ownership.sources()
    if (
        not isinstance(binding, native_cache.CacheBinding)
        or binding.provenance.get("sources") == current_sources
    ):
        return native_cache.load_cache(binding, host=host, identity=identity)

    # Only the public dispatcher changed. Every native teacher, model and helper
    # source must still have its recorded hash, and the cache bytes must match.
    previous_sources = dict(current_sources)
    previous_sources["__init__.py"] = OLD_WRAPPER
    packet = read_packet(binding.checkpoint)
    provenance = packet.get("provenance", {})
    if (
        packet.get("schema") != native_cache.SCHEMA
        or packet.get("completed") is not True
        or packet.get("new_teacher_or_prepare_calls") != 0
        or provenance != binding.provenance
        or provenance.get("identity") != identity
        or provenance.get("host") != native_cache.host_identity(host)
        or provenance.get("sources") != previous_sources
    ):
        raise ValueError("Completed P-H3 cache source identity differs")
    rows = [
        PreparedResponse(
            native_cache._restore_row(r["row"]), r["target"].to(host.device), r["neutral"].to(host.device)
        )
        for r in packet["rows"]
    ]
    native_cache._validate_prepared(rows, host)
    native_cache._validate_origins(rows, provenance["teacher_origins"], identity)
    return rows, dict(
        schema=native_cache.SCHEMA,
        bytes=binding.checkpoint.bytes,
        sha256=binding.checkpoint.sha256,
        provenance=deepcopy(provenance),
    )


def _binding(host, identity):
    native_cache.validate_identity(identity)
    return dict(
        model=deepcopy(identity),
        host=native_cache.host_identity(host),
        formulation=PROFILE,
        geometry=geometry(),
        response="native image tokens followed by native audio tokens",
        pair_encoder="one joint2 width-128 encoder over [candidate, target, neutral], smaller channel width "
        "zero-extended, antisymmetric, mean over native tokens",
        implementation=sha256(Path(__file__).read_bytes()).hexdigest(),
    )


def _admit(callback, operation, identity, cohort, cache, step):
    request = dict(
        operation=operation,
        profile=PROFILE,
        model_identity=identity,
        cohort_id=cohort,
        cache_identity=cache,
        completed_steps=step,
        selection="raw",
        ema_decay=None,
        requires_authentic_completed_cache_owner_binding=True,
        stop_on_established_qualified_own_failure_or_owner_STOP=True,
        unmeasured_is_not_PASS_or_eligibility=True,
    )
    if not callable(callback) or callback(request) is not True:
        raise ValueError("The P-H3 native owner did not admit this operation")


@contextmanager
def _attached(host, adapter):
    from ph3_native_scoped.ownership import MARKER

    if host.adapter is not None or any(getattr(m, MARKER, None) is not None for m in host.model.modules()):
        raise ValueError("P-H3 model is already in use by an adapter")
    # The scheduler and gradient checkpoint replay both use this same scale owner.
    missing = object()
    previous = [
        (module, key, vars(module).get(key, missing))
        for module in host.model.modules()
        for key in ("gradient_checkpointing", "_gradient_checkpointing_func")
    ]
    setattr(host.model, MARKER, adapter)
    try:
        adapter.mixer.add("slider", adapter)
        host.adapter = adapter
        bind_native_gradient_checkpointing(host.model, adapter)
        yield
    finally:
        for module, key, old in previous:
            if old is not missing:
                setattr(module, key, old)
            elif key in vars(module):
                delattr(module, key)
        if host.adapter is adapter:
            host.adapter = None
        if getattr(host.model, MARKER, None) is adapter:
            delattr(host.model, MARKER)
        adapter.mixer.close()


class Session:
    def __init__(self, game, backend, metadata, initialization, directory, callback):
        self.game, self.backend, self.metadata = game, backend, metadata
        self.initialization, self.directory, self.callback = initialization, directory, callback

    @property
    def step(self):
        return self.game.completed_steps

    def require_open(self):
        if self.backend.host.adapter is not self.backend.network:
            raise RuntimeError("The paired P-H3 training owner has closed")

    def update(self):
        self.require_open()
        m = self.metadata
        _admit(self.callback, "update", m["binding"]["model"], m["cohort"], m["cache"], self.step)
        return self.game.step()

    def save(self):
        self.require_open()
        return save_packet(
            self.directory / f"FULL{self.step}.pt",
            dict(
                schema="ph3-paired-full-v1",
                **self.metadata,
                game=self.game.state_dict(),
                initialization=self.initialization,
            ),
        )

    def export(self, path):
        self.require_open()
        return save_packet(
            path,
            dict(
                schema="ph3-paired-raw-v1",
                **self.metadata,
                completed_steps=self.step,
                network=self.backend.network.state_dict(),
            ),
        )


@contextmanager
def open_training(
    host,
    cache,
    directory,
    *,
    mode="fresh",
    cohort_id,
    config,
    identity,
    owner_admission,
    resume=None,
    ema_decay=None,
):
    """Construct the native game or strictly resume a saved paired FULL."""
    if mode not in ("fresh", "resume") or (mode == "resume") != (resume is not None) or ema_decay is not None:
        raise ValueError("Expected a fresh paired fit or its entire FULL checkpoint, with RAW weights")
    from ph3_native_scoped._config import configuration

    if config != configuration(**config) or not cohort_id:
        raise ValueError("Expected explicit native rates and 128-update horizon")
    binding = _binding(host, identity)
    prepared, cache_id = _load_cache(cache, host, identity)
    metadata = dict(binding=binding, cache=cache_id, cohort=cohort_id, config=config)
    saved = read_packet(resume) if resume else None
    if saved and (
        saved.get("schema") != "ph3-paired-full-v1" or any(saved.get(k) != v for k, v in metadata.items())
    ):
        raise ValueError("P-H3 paired FULL belongs to another geometry, base or teacher cache")
    step = saved["game"]["completed_steps"] if saved else 0
    _admit(owner_admission, mode, identity, cohort_id, cache_id, step)
    shapes = [getattr(prepared[0].row.state, k).shape for k in ("image", "audio")]
    devices = [host.device.index or 0] if host.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        seed_initialization_rng(config["seed"], devices)
        adapter = Adapter(host)
        critic = PackedCritic(shapes).to(host.device)
        initialization = (
            saved["initialization"]
            if saved
            else initialize_fresh(
                adapter,
                critic,
                seed=config["seed"],
                cohort_id=cohort_id,
                source_identity=binding,
                particles=adapter.particles,
            )
        )
    with _attached(host, adapter):
        backend = NativeResponse(host, adapter, binding)
        game = Joint2Game(
            backend,
            PreparedRows(prepared, cache_id),
            critic,
            particles=adapter.particles,
            batch_size=2,
            response_domain="continuous_vector",
            seed=config["seed"],
            total_steps=config["total_steps"],
            optimizer_dense_profile="recipe",
            recipe_overrides={k: config[k] for k in ("lr", "d_lr_mult", "prior_lr_mult")},
        )
        if saved:
            game.load_state_dict(saved["game"])
        session = Session(game, backend, metadata, initialization, new_directory(directory), owner_admission)
        session.entry_FULL = session.save()
        session.entry_RAW = session.export(session.directory / f"RAW{session.step}.pt")
        yield session


class PairedInference:
    def __init__(self, host, adapter, binding, saved, owner_admission):
        self.host, self.adapter = host, adapter
        self.backend = NativeResponse(host, adapter, binding)
        self.callback, self.saved = owner_admission, saved

    def require_open(self):
        if self.host.adapter is not self.adapter:
            raise RuntimeError("The paired P-H3 inference owner has closed")

    def admit(self, operation):
        self.require_open()
        _admit(
            self.callback,
            operation,
            self.saved["binding"]["model"],
            self.saved["cohort"],
            self.saved["cache"],
            self.saved["completed_steps"],
        )

    def response(self, row, *, strength=1.0):
        self.admit("native-packed-response")
        native_cache.validate_row(row, self.host)
        return self.backend.response(row, strength).detach().clone()


@contextmanager
def open_inference(host, checkpoint, *, identity, owner_admission):
    saved = read_packet(checkpoint)
    binding = _binding(host, identity)
    if saved.get("schema") != "ph3-paired-raw-v1" or saved.get("binding") != binding:
        raise ValueError("Expected paired P-H3 RAW from the exact native model")
    _admit(
        owner_admission,
        "native-packed-response",
        identity,
        saved["cohort"],
        saved["cache"],
        saved["completed_steps"],
    )
    devices = [host.device.index or 0] if host.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        adapter = Adapter(host)
    current = adapter.state_dict()
    state = saved["network"]
    if set(state) != set(current) or any(
        v.shape != current[k].shape or v.dtype != current[k].dtype or not torch.isfinite(v).all()
        for k, v in state.items()
    ):
        raise ValueError("P-H3 paired RAW tensor inventory differs")
    adapter.load_state_dict(state, strict=True)
    with _attached(host, adapter.eval()), torch.no_grad():
        yield PairedInference(host, adapter, binding, saved, owner_admission)


def save_prepared_cache(path, *, host, identity, config, prepared, teacher_origins, cache_id):
    """Bind the original native teacher fields before a new paired fit."""
    from ph3_native_scoped import ownership
    from ph3_native_scoped._config import configuration

    native_cache.validate_identity(identity)
    native_cache._validate_prepared(prepared, host)
    native_cache._validate_origins(prepared, teacher_origins, identity)
    if config != configuration(**config) or not cache_id:
        raise ValueError("Expected a complete native cache identity")
    provenance = dict(
        cache_id=cache_id,
        identity=deepcopy(identity),
        host=native_cache.host_identity(host),
        sources=ownership.sources(),
        teacher_origins=deepcopy(teacher_origins),
    )
    rows = [
        dict(row=native_cache._dump_row(r.row), target=tree(r.target, "cpu"), neutral=tree(r.neutral, "cpu"))
        for r in prepared
    ]
    packet = dict(
        schema=native_cache.SCHEMA,
        completed=True,
        provenance=provenance,
        rows=rows,
        new_teacher_or_prepare_calls=0,
    )
    return native_cache.CacheBinding(save_packet(path, packet), deepcopy(provenance))
