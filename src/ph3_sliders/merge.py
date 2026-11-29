"""Single-file signed unions for the original P-H3 packed image/audio response host."""
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path

MODEL = "p-h3-image"
REVISION = "7f98acef503cf2bcfba821a78cb1cf1a9928b2df"
IDENTITY = {"repository": "PrunaAI/P-H3-Image", "revision": REVISION,
            "architecture": "ph3-native-hndl-attention-routed128x4-r8"}
PUBLISHED_QUANTIZATION = "bitsandbytes-int8-exact-BF16-FP16-rowquant-with-native-FP32-modules"
PUBLISHED = {**IDENTITY, "base_quantization": PUBLISHED_QUANTIZATION,
             "cohort": "ph3-research095-native2048-int8-bf16-common128-v1"}
NETWORK_SHA256 = "b36087ac88b623adab9d10f1417ca9fd7253b5d75c2db79500cccfa6a0471fcd"

# P-H3's native attention_targets explicitly enumerates main blocks first.
TARGETS = tuple(f"{prefix}.{i}.attn.{proj}" for prefix, count in (
    ("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))
    for i in range(count) for proj in ("to_q", "to_k", "to_v", "to_out.0"))


def _profile(path):
    """Read only the first source's native profile to select its compatible union."""
    import torch
    from safetensors import safe_open
    if Path(path).suffix == ".safetensors":
        with safe_open(str(path), framework="pt") as artifact:
            value = json.loads((artifact.metadata() or {}).get("merge", "{}")).get("identity")
        if value not in (PUBLISHED, IDENTITY):
            raise ValueError("Unknown P-H3 union profile")
        return value
    packet = torch.load(path, map_location="cpu", weights_only=True)
    return PUBLISHED if packet.get("schema") == "particle-sliders-native-inference-v2" else IDENTITY


def _native(path, *, profile=IDENTITY):
    import torch
    from particle_slider_merging.routed_union import RoutedSource
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(packet, dict):
        raise ValueError("Expected a P-H3 RAW packet")
    # The scoped RAW exports AdapterParameters, whose ParameterList preserves
    # native registration order. Historical RAWs also retain original HNDL names.
    state = dict(packet.get("network", {}))
    published = packet.get("schema") == "particle-sliders-native-inference-v2"
    if (profile == PUBLISHED) != published:
        raise ValueError("P-H3 source base precision or native cohort differs")
    if published:
        from particle_sliders.inference import read_inference
        packet = read_inference(path)
        spec = packet["specification"]
        native_identity = spec["identity"]
        model = native_identity["model"]
        if (spec["backend"] != "ph3-native-response095" or model.get("cohort") != PUBLISHED["cohort"]
                or model.get("base_quantization") != PUBLISHED_QUANTIZATION
                or native_identity.get("sources", {}).get("ph3_research095.networks") != NETWORK_SHA256):
            raise ValueError("P-H3 public native RAW model, source or precision mismatch")
        state = dict(packet["network"])
        selection = packet["selection"]
        positional = True
    elif packet.get("schema") == "PH3Image-cached-explicitscoped-typed-RAW-v1":
        ident = packet.get("identity", {})
        owner = ident.get("completed_owner_receipt", {})
        backend = packet.get("backend_metadata", {})
        if (ident.get("kind") != "authentic-native-owner" or not isinstance(owner, dict)
                or len(owner.get("sha256", "")) != 64 or not owner.get("bytes", 0) > 0
                or packet.get("profile") != "ph3-image-coupled-audio-cached-explicit-scoped-v1"
                or tuple(packet.get("host", {}).get("targets", [])) != TARGETS
                or backend.get("routed_source_sha256") != NETWORK_SHA256):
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
    profile = _profile(request["sources"][0]["path"])
    return write(request, identity=profile, targets=TARGETS, read_native=partial(_native, profile=profile))


@contextmanager
def attached_merge(host, path, *, model_identity):
    """Use the saved union on the caller-owned original packed response host."""
    from particle_slider_merging.routed_union import attach
    if model_identity.get("model_revision", model_identity.get("revision")) != REVISION:
        raise ValueError("P-H3 Image revision mismatch")
    if tuple(host.targets) != TARGETS or host.adapter is not None:
        raise ValueError("An available P-H3 native host with all 208 targets is required")
    profile = PUBLISHED if model_identity.get("base_quantization") == PUBLISHED_QUANTIZATION else IDENTITY
    if profile == PUBLISHED and model_identity.get("cohort") != PUBLISHED["cohort"]:
        raise ValueError("P-H3 public native runtime cohort mismatch")
    with attach(host.model, path, model=MODEL, identity=profile, targets=TARGETS) as union:
        host.adapter = union
        try:
            yield union
        finally:
            host.adapter = None
