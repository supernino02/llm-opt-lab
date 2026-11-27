"""Portable optimizer values: containers are explicit, tensors remain tensor leaves."""
from collections import deque
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class StateCodec:
    name: str
    value_type: type
    encode: Callable
    decode: Callable


_CODECS = {}


def register_state_codec(codec: StateCodec):
    existing = _CODECS.get(codec.name)
    if existing is not None and existing != codec:
        raise ValueError(f"Duplicate state codec {codec.name!r}")
    _CODECS[codec.name] = codec


def encode_value(value, tensor_fn=lambda t: t):
    """Encode without pickling arbitrary Python classes or losing dictionary keys."""
    if isinstance(value, torch.Tensor):
        return {"kind": "tensor", "value": tensor_fn(value)}
    if value is None or type(value) in (bool, int, float, str):
        return {"kind": "primitive", "value": value}
    if type(value) is dict:
        return {"kind": "dict", "items": [
            (encode_value(k, tensor_fn), encode_value(v, tensor_fn)) for k, v in value.items()
        ]}
    if type(value) in (list, tuple, deque):
        result = {"kind": type(value).__name__,
                  "items": [encode_value(v, tensor_fn) for v in value]}
        if isinstance(value, deque):
            result["maxlen"] = value.maxlen
        return result
    for codec in _CODECS.values():
        if isinstance(value, codec.value_type):
            return {"kind": "custom", "codec": codec.name,
                    "value": encode_value(codec.encode(value), tensor_fn)}
    raise TypeError(f"Unsupported optimizer state type: {type(value).__name__}")


def decode_value(document, tensor_fn=lambda t: t):
    kind = document["kind"]
    if kind == "tensor":
        return tensor_fn(document["value"])
    if kind == "primitive":
        value = document["value"]
        if value is not None and type(value) not in (bool, int, float, str):
            raise TypeError("Invalid primitive state")
        return value
    if kind == "dict":
        return {decode_value(k, tensor_fn): decode_value(v, tensor_fn)
                for k, v in document["items"]}
    if kind in ("list", "tuple", "deque"):
        values = [decode_value(v, tensor_fn) for v in document["items"]]
        return (deque(values, maxlen=document["maxlen"]) if kind == "deque"
                else tuple(values) if kind == "tuple" else values)
    if kind == "custom":
        return _CODECS[document["codec"]].decode(decode_value(document["value"], tensor_fn))
    raise ValueError(f"Unknown state encoding {kind!r}")


def map_value(value, tensor_fn):
    return decode_value(encode_value(value, tensor_fn))


def clone_value(value, device=None):
    return map_value(value, lambda t: t.detach().to(device=device or t.device).clone())


def materialize_value(value, previous, device):
    """Allocate described tensor leaves, reusing matching leaves at the same path."""
    if isinstance(value, torch.Tensor):
        if (isinstance(previous, torch.Tensor)
                and previous.shape == value.shape and previous.dtype == value.dtype
                and previous.device == torch.device(device)):
            return previous
        return torch.empty_like(value, device=device)
    if type(value) is dict:
        prior = previous if type(previous) is dict else {}
        return {key: materialize_value(entry, prior.get(key), device)
                for key, entry in value.items()}
    if type(value) in (list, tuple, deque):
        prior = tuple(previous) if type(previous) is type(value) else ()
        entries = [materialize_value(entry, prior[index] if index < len(prior) else None, device)
                   for index, entry in enumerate(value)]
        return (deque(entries, maxlen=value.maxlen) if type(value) is deque
                else tuple(entries) if type(value) is tuple else entries)
    for codec in _CODECS.values():
        if isinstance(value, codec.value_type):
            prior = codec.encode(previous) if isinstance(previous, codec.value_type) else None
            return codec.decode(materialize_value(codec.encode(value), prior, device))
    return value


def tensor_leaves(value):
    result = []
    encode_value(value, lambda t: result.append(t))
    return tuple(result)


def tensor_bytes(value):
    # Values within one slot can deliberately alias storage.
    seen = set()
    total = 0
    for tensor in tensor_leaves(value):
        storage = tensor.untyped_storage()
        if storage not in seen:
            seen.add(storage)
            total += storage.nbytes()
    return total


def validate_like(value, template, path="state"):
    """Validate fixed structure; variable-length deques validate their entries' codec."""
    if isinstance(template, torch.Tensor):
        if not isinstance(value, torch.Tensor) or value.shape != template.shape or value.dtype != template.dtype:
            raise ValueError(f"checkpoint tensor shape/dtype mismatch: {path}")
    elif type(value) is not type(template):
        raise ValueError(f"checkpoint state type mismatch: {path}")
    elif isinstance(template, deque):
        if value.maxlen != template.maxlen:
            raise ValueError(f"checkpoint deque capacity mismatch: {path}")
        encode_value(value)
    elif isinstance(template, dict):
        if value.keys() != template.keys():
            raise ValueError(f"checkpoint state keys mismatch: {path}")
        for key in template:
            validate_like(value[key], template[key], f"{path}.{key}")
    elif isinstance(template, (list, tuple)):
        if len(value) != len(template):
            raise ValueError(f"checkpoint state length mismatch: {path}")
        for index, (a, b) in enumerate(zip(value, template)):
            validate_like(a, b, f"{path}[{index}]")
    else:
        for codec in _CODECS.values():
            if isinstance(template, codec.value_type):
                validate_like(codec.encode(value), codec.encode(template), path)
                return
        encode_value(value)
