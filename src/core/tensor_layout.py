"""Canonical selection and coordinate layouts, independent of tensor allocation.

Physical tensors stay in their original enumeration order. Indexing groups own
state/noise coordinates; a group's members share local offsets, never weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import hashlib
import json
import math
from typing import Any, Literal

from src.core.configuration import TensorSelectionConfig


@dataclass(frozen=True)
class TensorDescriptor:
    runtime_name: str
    canonical_name: str
    tensor_type: str
    family: str
    depth: int | None
    shape: tuple[int, ...]
    dtype: str
    tensor: Any = field(default=None, compare=False, repr=False)
    depth_evidence: str | None = None
    aliases: tuple[str, ...] = ()
    logical_shapes: tuple[tuple[int, ...], ...] = ()

    @property
    def numel(self):
        return math.prod(self.shape)

    def document(self):
        return {name: getattr(self, name) for name in (
            'runtime_name', 'canonical_name', 'tensor_type', 'family', 'depth',
            'shape', 'dtype', 'depth_evidence', 'aliases', 'logical_shapes')}


@dataclass(frozen=True)
class TensorLayout:
    tensors: tuple[TensorDescriptor, ...]
    groups: tuple[tuple[int, ...], ...]
    tensor_to_group: tuple[int, ...]
    selection: TensorSelectionConfig
    indexing: str
    resolved_selection: TensorSelectionConfig | None = None
    num_layers: int | None = None
    adapter_scope: tuple[str, ...] | None = None
    chunk_size: int | None = None
    noise_sharing: str = "shared"

    @property
    def representatives(self):
        return tuple(group[0] for group in self.groups)

    @property
    def stored_elements(self):
        if self.indexing == "global":
            largest = max(t.numel for t in self.tensors)
            return min(self.chunk_size or largest, largest)
        return sum(self.tensors[index].numel for index in self.representatives)

    @property
    def evolved_elements(self):
        return sum(tensor.numel for tensor in self.tensors)

    @property
    def legacy(self):
        return self.selection.unrestricted and self.indexing == 'identity' and self.adapter_scope is None

    def document(self):
        # JSON normalization gives identical wire/checkpoint and in-process values.
        result = json.loads(json.dumps({
            'version': 2, 'noise_layout': 'block_stream_v2',
            'chunk_size': self.chunk_size, 'noise_sharing': self.noise_sharing,
            'selection': self.selection.model_dump(mode='json'), 'indexing': self.indexing,
            'tensors': [tensor.document() for tensor in self.tensors],
            'groups': self.groups, 'tensor_to_group': self.tensor_to_group,
            'evolved_elements': self.evolved_elements, 'stored_elements': self.stored_elements,
        }))
        if self.resolved_selection is not None:
            result['resolved_selection'] = self.resolved_selection.model_dump(mode='json')
            result['num_hidden_layers'] = self.num_layers
        if self.adapter_scope is not None:
            result['adapter_scope'] = list(self.adapter_scope)
        result['fingerprint'] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        return result


_PROJECTIONS = {
    'qkv_proj': 'attention.qkv', 'o_proj': 'attention.out',
    'gate_up_proj': 'mlp.gate_up', 'down_proj': 'mlp.down',
    'input_layernorm': 'norm.input', 'post_attention_layernorm': 'norm.post_attention',
    'embed_tokens': 'embedding.token', 'lm_head': 'output_head',
    'logits_processor': 'output_head', 'norm': 'norm.final',
}
_LORA_PARTS = {'qkv_proj': ('q', 'k', 'v'), 'gate_up_proj': ('gate', 'up')}


def logical_type(tensor_type):
    """Expose native packed-module granularity in either parameterization."""
    role, separator, component = tensor_type.rpartition(".")
    if separator and component in ("weight", "bias", "lora_a", "lora_b"):
        if component.startswith("lora_") and role.rsplit(".", 1)[-1] in ("q", "k", "v", "gate", "up"):
            role = role.rsplit(".", 1)[0]
        return role
    return tensor_type


def describe(name, shape, dtype, *, depth=None, evidence=None, tensor=None):
    parts = name.split('.')
    if len(parts) >= 3 and parts[-2] in ('lora_a_stacked', 'lora_b_stacked'):
        module, attribute, raw_index = parts[-3:]
        role = _PROJECTIONS.get(module)
        index = int(raw_index)
        packed = _LORA_PARTS.get(module)
        if packed is not None:
            if not 0 <= index < len(packed):
                raise ValueError(f'Unsupported packed LoRA projection index: {name}')
            role = f'{role}.{packed[index]}'
        elif index != 0:
            raise ValueError(f'Unsupported LoRA projection index: {name}')
        component = 'lora_a' if attribute == 'lora_a_stacked' else 'lora_b'
    else:
        module, component = parts[-2:] if len(parts) >= 2 else ('', parts[-1])
        role = _PROJECTIONS.get(module)
    tensor_type = f'{role}.{component}' if role else f'other.{name}'
    family = tensor_type.split('.')[0]
    prefix = f'blocks.{depth}' if depth is not None else 'global'
    return TensorDescriptor(name, f'{prefix}.{tensor_type}', tensor_type, family, depth,
                            tuple(shape), str(dtype).removeprefix('torch.'), tensor, evidence)


def logical_parameter_shapes(name, shape, config):
    """Unpack supported native linear weights/biases without moving model storage."""
    if len(shape) not in (1, 2) or not name.endswith(('.weight', '.bias')):
        return ()
    if name.endswith(('.qkv_proj.weight', '.qkv_proj.bias')):
        heads = config.get('num_attention_heads')
        hidden = config.get('hidden_size')
        if not heads or not hidden:
            return ()
        head = int(config.get('head_dim') or int(hidden) // int(heads))
        q = int(heads) * head
        kv = int(config.get('num_key_value_heads') or heads) * head
        rows = (q, kv, kv)
    elif name.endswith(('.gate_up_proj.weight', '.gate_up_proj.bias')):
        inner = config.get('intermediate_size')
        if not inner:
            return ()
        rows = (int(inner), int(inner))
    else:
        return ()
    if sum(rows) != shape[0]:
        raise ValueError(f"Packed parameter shape does not match full-model architecture: {name}")
    return tuple((rows_i, *shape[1:]) for rows_i in rows)


def model_catalog(model, named_tensors, *, strict=False):
    """Resolve depth against the actual decoder ModuleList and its config."""
    config = getattr(model, 'config', None)
    model_type = getattr(config, 'model_type', None)
    supported = model_type in ('qwen2', 'llama')
    depth_prefixes = {}
    if supported:
        blocks = [(name, module) for name, module in model.named_modules()
                  if name == 'layers' or name.endswith('.layers')]
        expected = getattr(config, 'num_hidden_layers', None)
        if len(blocks) != 1 or len(blocks[0][1]) != expected:
            if strict:
                raise ValueError('Cannot resolve a unique decoder block list matching num_hidden_layers')
        else:
            path, modules = blocks[0]
            depth_prefixes = {f'{path}.{depth}.': depth for depth in range(len(modules))}
    elif strict:
        raise ValueError(f'Tensor selection/indexing needs a supported architecture resolver; got {model_type!r}')
    result = []
    config_values = (config.to_dict() if hasattr(config, 'to_dict') else vars(config)) if config is not None else {}
    from dataclasses import replace
    for name, tensor in named_tensors:
        matched = [(prefix, depth) for prefix, depth in depth_prefixes.items() if name.startswith(prefix)]
        prefix, depth = matched[0] if matched else (None, None)
        descriptor = describe(name, tensor.shape, tensor.dtype, depth=depth,
                              evidence=prefix.rstrip('.') if prefix else None, tensor=tensor)
        result.append(replace(descriptor, logical_shapes=logical_parameter_shapes(name, tensor.shape, config_values)))
    # Native tied parameters are enumerated once by named_parameters(). Keep their
    # canonical aliases for selectors, and reject contradictory alias exclusions.
    if hasattr(model, 'named_parameters'):
        by_id = {id(entry.tensor): index for index, entry in enumerate(result)}
        aliases = {}
        for name, tensor in model.named_parameters(remove_duplicate=False):
            index = by_id.get(id(tensor))
            if index is not None and name != result[index].runtime_name:
                alias = describe(name, tensor.shape, tensor.dtype).canonical_name
                aliases.setdefault(index, []).append(alias)
        from dataclasses import replace
        for index, values in aliases.items():
            result[index] = replace(result[index], aliases=tuple(values))
    return tuple(result)


def resolve_layout(catalog, selection=None, indexing: Literal['identity', 'by_type', 'global']='identity', *,
                   num_layers=None, adapter_scope=None, chunk_size=None, noise_sharing="shared"):
    selection = selection if isinstance(selection, TensorSelectionConfig) else TensorSelectionConfig.model_validate(selection or {})
    if indexing not in ('identity', 'by_type', 'global'):
        raise ValueError(f'Unknown tensor indexing mode: {indexing}')
    if noise_sharing not in ("shared", "independent"):
        raise ValueError(f"Unknown noise sharing policy: {noise_sharing}")
    if chunk_size is not None and (type(chunk_size) is not int or chunk_size <= 0):
        raise ValueError("Block width must be a positive integer")
    catalog = tuple(catalog)
    # Validate vocabulary against the original supported catalog. Automatic LoRA
    # placement may already have removed exclusions (or entire included alternatives).
    # Coverage still gates every selected tensor below, including loaded adapters.
    selector_catalog = catalog
    if num_layers is None:
        num_layers = max((t.depth for t in catalog if t.depth is not None), default=-1) + 1
    resolved = selection.resolve_depths(num_layers)
    if adapter_scope is not None:
        adapter_scope = tuple(sorted(adapter_scope))
        if not adapter_scope or len(set(adapter_scope)) != len(adapter_scope):
            raise ValueError("LoRA adapter coverage must be nonempty and unique")
        scope_names = set(adapter_scope)
        available = {tensor.canonical_name for tensor in catalog}
        missing = scope_names - available
        if missing:
            raise ValueError(f"LoRA adapter tensors are absent from the runtime catalog: {sorted(missing)}")
        catalog = tuple(tensor for tensor in catalog if tensor.canonical_name in scope_names)
    def names(tensor):
        prefix = f"blocks.{tensor.depth}" if tensor.depth is not None else "global"
        return (f"{prefix}.{logical_type(tensor.tensor_type)}",
                *(f"global.{logical_type(name.removeprefix('global.'))}" for name in tensor.aliases))
    def types(tensor):
        return (logical_type(tensor.tensor_type),
                *(logical_type(name.removeprefix('global.')) for name in tensor.aliases))
    def matches(patterns, values):
        return any(
            fnmatchcase(value, pattern) or fnmatchcase(value, pattern + ".*")
            or (pattern.endswith(".*") and fnmatchcase(value, pattern[:-2]))
            for pattern in patterns for value in values
        )
    for kind, values in (('names', names), ('types', types)):
        for pattern in (*getattr(selection, 'include_'+kind), *getattr(selection, 'exclude_'+kind)):
            if not any(matches((pattern,), values(tensor)) for tensor in selector_catalog):
                raise ValueError(f'Unmatched logical tensor {kind} selector {pattern!r}; Q/K/V, gate/up, weights/biases, and LoRA factors are selected as complete packed modules')
    if not selection.unrestricted or indexing != 'identity' or adapter_scope is not None:
        spans = []
        for tensor in catalog:
            value = tensor.tensor
            if value is not None and tensor.numel:
                lower = value.data_ptr()
                spans.append((str(value.device), lower, lower + tensor.numel * value.element_size(), tensor.runtime_name))
        spans.sort()
        for previous, current in zip(spans, spans[1:]):
            if previous[0] == current[0] and current[1] < previous[2]:
                raise ValueError(f'Overlapping tensor storage cannot be selected independently: {previous[3]}, {current[3]}')
    selected = []
    for tensor in catalog:
        if tensor.depth is not None:
            if resolved.min_depth is not None and tensor.depth < resolved.min_depth: continue
            if resolved.max_depth is not None and tensor.depth > resolved.max_depth: continue
        if selection.include_types and not matches(selection.include_types, types(tensor)): continue
        if selection.include_names and not matches(selection.include_names, names(tensor)): continue
        excluded = matches(selection.exclude_types, types(tensor)) or matches(selection.exclude_names, names(tensor))
        if excluded and tensor.aliases:
            explicit_include = matches(selection.include_types, types(tensor)) or matches(selection.include_names, names(tensor))
            if explicit_include:
                raise ValueError(f'Conflicting selection of tied parameter aliases: {tensor.runtime_name}')
        if not excluded:
            selected.append(tensor)
    if not selected:
        raise ValueError('Tensor selection resolved to an empty parameter space')
    groups, by_type, mapping = [], {}, []
    for index, tensor in enumerate(selected):
        if tensor.tensor is not None and (not tensor.tensor.is_contiguous() or not tensor.tensor.is_floating_point()):
            raise ValueError(f'ES requires contiguous floating tensors: {tensor.runtime_name}')
        key = "__global__" if indexing == "global" else tensor.tensor_type if indexing == 'by_type' and tensor.depth is not None else None
        if indexing == "by_type" and key is not None and tensor.family == 'other':
            raise ValueError(f'Cannot share an unclassified tensor: {tensor.runtime_name}')
        group = by_type.get(key) if key is not None else None
        if group is None:
            group = len(groups)
            groups.append([index])
            if key is not None: by_type[key] = group
        else:
            reference = selected[groups[group][0]]
            if indexing != "global" and (reference.shape, reference.dtype) != (tensor.shape, tensor.dtype):
                raise ValueError(f'Incompatible shape/dtype for shared tensor type {key}')
            groups[group].append(index)
        mapping.append(group)
    return TensorLayout(tuple(selected), tuple(tuple(g) for g in groups), tuple(mapping), selection, indexing,
                        resolved if selection.uses_percentages else None,
                        num_layers if selection.uses_percentages else None, adapter_scope,
                        chunk_size, noise_sharing)


def estimated_catalog(config, dtype, *, lora_rank=None, target_modules=()):
    """Architecture descriptors for pre-vLLM admission (one full-model GPU)."""
    kind = config.get('model_type')
    if kind not in ('qwen2', 'llama'):
        raise ValueError(f'No tensor capacity resolver for architecture {kind!r}')
    h, inner, layers = (int(config[key]) for key in ('hidden_size', 'intermediate_size', 'num_hidden_layers'))
    head = int(config.get('head_dim') or h // int(config['num_attention_heads']))
    q = int(config['num_attention_heads']) * head
    kv = int(config.get('num_key_value_heads') or config['num_attention_heads']) * head
    vocab = math.ceil(int(config['vocab_size']) / 64) * 64
    descriptors = []
    def add(name, shape, depth=None):
        from dataclasses import replace
        descriptor = describe(name, shape, dtype, depth=depth,
                              evidence=f'model.layers.{depth}' if depth is not None else None)
        descriptors.append(replace(descriptor, logical_shapes=logical_parameter_shapes(name, shape, config)))
    if lora_rank is None:
        add('model.embed_tokens.weight', (vocab,h))
    elif kind == 'llama':
        # vLLM 0.11 Llama registers embedding modules independently of the PEFT
        # target list, with its default 256-token adapter vocabulary extension.
        adapter_vocab = math.ceil((int(config['vocab_size']) + 256) / 64) * 64
        add('model.embed_tokens.lora_a_stacked.0', (1,adapter_vocab,lora_rank))
        add('model.embed_tokens.lora_b_stacked.0', (1,1,h,lora_rank))
    projections = [('self_attn.qkv_proj', (q+2*kv,h)), ('self_attn.o_proj',(h,q)),
                   ('mlp.gate_up_proj',(2*inner,h)), ('mlp.down_proj',(h,inner))]
    for depth in range(layers):
        for path, shape in projections:
            module = path.split('.')[-1]
            prefix = f'model.layers.{depth}.{path}'
            if lora_rank is None:
                add(prefix+'.weight',shape,depth)
                bias = (module == 'qkv_proj' and config.get('attention_bias',kind=='qwen2')) or (module == 'o_proj' and config.get('attention_bias',False) and kind=='llama') or (path.startswith('mlp.') and config.get('mlp_bias',False))
                if bias: add(prefix+'.bias',(shape[0],),depth)
            else:
                # vLLM allocates every supported linear LoRA buffer, even when
                # the loaded PEFT adapter targets only a subset of projections.
                sizes = (q,kv,kv) if module=='qkv_proj' else (inner,inner) if module=='gate_up_proj' else (shape[0],)
                for attribute in ('lora_a_stacked','lora_b_stacked'):
                    for i,output in enumerate(sizes):
                        dims=(1,1,lora_rank,shape[1]) if attribute=='lora_a_stacked' else (1,1,output,lora_rank)
                        add(f'{prefix}.{attribute}.{i}',dims,depth)
        if lora_rank is None:
            for norm in ('input_layernorm','post_attention_layernorm'):
                add(f'model.layers.{depth}.{norm}.weight',(h,),depth)
    if lora_rank is None:
        add('model.norm.weight',(h,))
        if not config.get('tie_word_embeddings',False): add('lm_head.weight',(vocab,h))
        else:
            from dataclasses import replace
            descriptors[0]=replace(descriptors[0], aliases=('global.output_head.weight',))
    elif kind == 'llama':
        add('logits_processor.lora_a_stacked.0', (1,1,lora_rank,h))
        add('logits_processor.lora_b_stacked.0', (1,1,adapter_vocab,lora_rank))
    return tuple(descriptors)
