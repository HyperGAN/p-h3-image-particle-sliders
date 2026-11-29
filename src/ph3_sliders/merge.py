"""Single-file signed unions for the original P-H3 packed image/audio response host."""
from contextlib import contextmanager

MODEL = "p-h3-image"
REVISION = "7f98acef503cf2bcfba821a78cb1cf1a9928b2df"
IDENTITY = {"repository": "PrunaAI/P-H3-Image", "revision": REVISION,
            "architecture": "ph3-native-hndl-attention-routed128x4-r8"}
# P-H3's native attention_targets explicitly enumerates main blocks first.
TARGETS = tuple(f"{prefix}.{i}.attn.{proj}" for prefix, count in (
    ("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))
    for i in range(count) for proj in ("to_q", "to_k", "to_v", "to_out.0"))


def _native(path):
    import torch
    from particle_slider_merging.routed_union import RoutedSource
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(packet, dict):
        raise ValueError("Expected a P-H3 RAW packet")
    # The scoped RAW exports AdapterParameters, whose ParameterList preserves
    # native registration order. Historical RAWs also retain original HNDL names.
    state = dict(packet.get("network", {}))
    if packet.get("schema") == "PH3Image-cached-explicitscoped-typed-RAW-v1":
        ident = packet.get("identity", {})
        owner = ident.get("completed_owner_receipt", {})
        backend = packet.get("backend_metadata", {})
        if (ident.get("kind") != "authentic-native-owner" or not isinstance(owner, dict)
                or len(owner.get("sha256", "")) != 64 or not owner.get("bytes", 0) > 0
                or packet.get("profile") != "ph3-image-coupled-audio-cached-explicit-scoped-v1"
                or tuple(packet.get("host", {}).get("targets", [])) != TARGETS
                or backend.get("routed_source_sha256") != "b36087ac88b623adab9d10f1417ca9fd7253b5d75c2db79500cccfa6a0471fcd"):
            raise ValueError("An authentic P-H3 RAW model identity and target order are required")
        model = ident["model"]
        selection = packet.get("selection")
        positional = True
    elif set(packet) == {"network", "optimizer_network", "metadata", "weights", "ema_decay"}:
        model = packet["metadata"]["identity"]
        selection = packet["weights"]
        positional = False
    else:
        raise ValueError("Expected a P-H3 native RAW checkpoint")
    if selection != "raw" or packet.get("ema_decay") is not None or model.get("model_revision", model.get("revision")) != REVISION:
        raise ValueError("P-H3 RAW model revision or selection mismatch")
    keys = ["down.weight"]
    for layer in ("router", "net"):
        keys.extend(f"{layer}{i}.{param}" for i in range(4) for param in ("weight", "bias"))
    keys.append("up.weight")
    branches = []
    try:
        bank = state.pop("weights.0" if positional else "particles")
        for i in range(len(TARGETS)):
            if positional:
                params = [state.pop(f"weights.{1 + i * len(keys) + k}") for k in range(len(keys))]
            else:
                params = [state.pop(f"branches.{i}.graph.nodes.n_{key}") for key in keys]
            branches.append((params[0], params[-1], *params[1:-1]))
    except KeyError as exc:
        raise ValueError("Incomplete P-H3 native projection weights") from exc
    if state:
        raise ValueError("Unknown P-H3 RAW tensors")
    return RoutedSource(bank, tuple(branches))


def merge(request):
    from particle_slider_merging.routed_union import write
    if request["model"] != MODEL:
        raise ValueError("P-H3 Image model mismatch")
    return write(request, identity=IDENTITY, targets=TARGETS, read_native=_native)


@contextmanager
def attached_merge(host, path, *, model_identity):
    """Use the saved union on the caller-owned original packed response host."""
    from particle_slider_merging.routed_union import attach
    if model_identity.get("model_revision", model_identity.get("revision")) != REVISION:
        raise ValueError("P-H3 Image revision mismatch")
    if tuple(host.targets) != TARGETS or host.adapter is not None:
        raise ValueError("An available P-H3 native host with all 208 targets is required")
    with attach(host.model, path, model=MODEL, identity=IDENTITY, targets=TARGETS) as union:
        host.adapter = union
        try:
            yield union
        finally:
            host.adapter = None
