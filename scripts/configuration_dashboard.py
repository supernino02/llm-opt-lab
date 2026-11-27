import marimo

__generated_with = "0.23.15"
app = marimo.App(width="full")


@app.cell
def _():
    import copy
    import html
    import json
    import os
    import re
    import subprocess
    import sys
    from collections.abc import Mapping
    from pathlib import Path
    from typing import Any

    import marimo as mo
    import yaml

    try:
        import jsonschema
    except ImportError:
        jsonschema = None

    def find_workspace_root() -> Path:
        """Find the repository even when Marimo was launched outside the repo."""
        candidates = []
        notebook_file = globals().get("__file__")
        if notebook_file:
            notebook_path = Path(notebook_file).resolve()
            candidates.extend([notebook_path.parent, *notebook_path.parents])
        working_path = Path.cwd().resolve()
        candidates.extend([working_path, *working_path.parents])

        seen = set()
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            if (
                (candidate / "src").is_dir()
                and (candidate / "configurations" / "schemas").is_dir()
            ):
                return candidate

        # This fallback keeps the notebook importable for syntax inspection in a
        # copied checkout, while normal repository execution takes the branch above.
        return Path(notebook_file).resolve().parents[2] if notebook_file else working_path

    WORKSPACE_ROOT = find_workspace_root()
    CONFIG_ROOT = WORKSPACE_ROOT / "configurations"
    DEFAULT_ROOT = CONFIG_ROOT / "default"
    SCHEMA_ROOT = CONFIG_ROOT / "schemas"
    TASK_ROOT = WORKSPACE_ROOT / "src" / "tasks"
    NEW_CONFIG = "(new configuration)"

    PIPELINES = {
        "es": {
            "label": "Evolution Strategies (ES)",
            "module": "src.pipelines.es",
            "schema": "es.schema.json",
            "default": "es.yaml",
        },
        "fo": {
            "label": "First Order (FO)",
            "module": "src.pipelines.first_order",
            "schema": "fo.schema.json",
            "default": "fo.yaml",
        },
    }
    PIPELINE_OPTIONS = {item["label"]: key for key, item in PIPELINES.items()}

    def humanize(value: str) -> str:
        value = value.replace("_", " ").strip()
        return value[:1].upper() + value[1:] if value else value

    def display_path(path: Path | None) -> str:
        if path is None:
            return "not selected"
        try:
            relative = path.resolve().relative_to(WORKSPACE_ROOT.resolve())
            return "." if str(relative) == "." else f"./{relative.as_posix()}"
        except ValueError:
            return str(path)

    def read_yaml_mapping(path: Path) -> tuple[dict[str, Any], str, str | None]:
        """Read a YAML mapping while retaining its source text for diagnostics."""
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            return {}, "", f"Could not read {display_path(path)}: {exc}"
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            return {}, text, f"Could not parse {display_path(path)}: {exc}"
        if value is None:
            return {}, text, None
        if not isinstance(value, Mapping):
            return {}, text, f"{display_path(path)} must contain one YAML mapping."
        return dict(value), text, None

    def parse_yaml_mapping(text: str, label: str = "the YAML payload") -> tuple[dict[str, Any], str | None]:
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            return {}, f"Could not parse {label}: {exc}"
        if value is None:
            return {}, None
        if not isinstance(value, Mapping):
            return {}, f"{label} must contain one YAML mapping."
        return dict(value), None

    def yaml_dump(value: Any) -> str:
        return yaml.safe_dump(
            value,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

    def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
        """Match the pipeline's recursive merge semantics for local previews."""
        result = copy.deepcopy(dict(base))
        for key, incoming in override.items():
            current = result.get(key)
            if isinstance(current, Mapping) and isinstance(incoming, Mapping):
                result[key] = deep_merge(current, incoming)
            else:
                result[key] = copy.deepcopy(incoming)
        incoming_model = override.get("model")
        previous_model = base.get("model")
        if isinstance(incoming_model, Mapping) and isinstance(previous_model, Mapping):
            incoming_lora = incoming_model.get("lora")
            previous_lora = previous_model.get("lora")
            if isinstance(incoming_lora, Mapping) and isinstance(previous_lora, Mapping) and "path" in incoming_lora:
                if (incoming_lora["path"] is None) != (previous_lora.get("path") is None):
                    result["model"]["lora"] = copy.deepcopy(dict(incoming_lora))
        return result

    def safe_config_path(name: str | None) -> Path | None:
        """Resolve a config path without allowing traversal or symlink escapes."""
        if not name:
            return None
        candidate_name = str(name).strip().strip("\"'")
        if not candidate_name or candidate_name == NEW_CONFIG:
            return None
        if Path(candidate_name).suffix.lower() not in {".yaml", ".yml"}:
            return None
        root = CONFIG_ROOT.resolve()
        candidate = (CONFIG_ROOT / candidate_name).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            return None
        return candidate

    def list_config_files() -> list[str]:
        if not CONFIG_ROOT.is_dir():
            return []
        names = []
        root = CONFIG_ROOT.resolve()
        for path in CONFIG_ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".yaml", ".yml"}:
                continue
            try:
                names.append(path.resolve().relative_to(root).as_posix())
            except ValueError:
                # Ignore a YAML symlink pointing outside the configuration tree.
                continue
        return sorted(set(names))

    def infer_pipeline(config: Mapping[str, Any], filename: str | None = None) -> str:
        algorithm = config.get("algorithm")
        if isinstance(algorithm, Mapping):
            family = algorithm.get("family")
            if family in PIPELINES:
                return str(family)
        if filename:
            lowered = filename.lower()
            if "/fo" in lowered or lowered.startswith("fo") or "first_order" in lowered:
                return "fo"
        return "es"

    def discover_names(pattern: str, fallback: list[str]) -> list[str]:
        values = set()
        expression = re.compile(pattern)
        if TASK_ROOT.is_dir():
            paths = [*TASK_ROOT.glob("*.py"), *WORKSPACE_ROOT.joinpath("src/core/evaluation").glob("*.py")]
            for path in paths:
                if path.name.startswith("_UNUSED"):
                    continue
                try:
                    values.update(expression.findall(path.read_text(encoding="utf-8")))
                except OSError:
                    continue
        return sorted(values | set(fallback))
    REGISTERED_SCORERS = discover_names(
        r"""(?:register_reward|register_reward_profile|register_evaluator)\(\s*["']([^"']+)["']""",
        ["exact_match", "log_prob"],
    )

    def load_schema(pipeline: str) -> tuple[dict[str, Any], str | None, Path]:
        info = PIPELINES[pipeline]
        path = SCHEMA_ROOT / info["schema"]
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {}, f"Could not load tracked schema {display_path(path)}: {exc}", path
        if not isinstance(schema, dict):
            return {}, f"Tracked schema {display_path(path)} is not a JSON object.", path
        return schema, None, path

    def schema_deref(node: Any, defs: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve local JSON-schema references while retaining sibling metadata."""
        current = dict(node) if isinstance(node, Mapping) else {}
        visited = set()
        while isinstance(current.get("$ref"), str):
            ref = current["$ref"]
            if ref in visited:
                break
            visited.add(ref)
            name = ref.rsplit("/", 1)[-1]
            target = defs.get(name)
            if not isinstance(target, Mapping):
                break
            merged = dict(target)
            merged.update({key: value for key, value in current.items() if key != "$ref"})
            current = merged
        return current

    def schema_variants(node: Any, defs: Mapping[str, Any]) -> list[dict[str, Any]]:
        resolved = schema_deref(node, defs)
        alternatives = resolved.get("anyOf", resolved.get("oneOf"))
        if isinstance(alternatives, list):
            return [variant for item in alternatives for variant in schema_variants(item, defs)]
        return [resolved]

    def schema_is_nullable(node: Any, defs: Mapping[str, Any]) -> bool:
        return any(item.get("type") == "null" for item in schema_variants(node, defs))

    def schema_variant_for_value(
        node: Any,
        value: Any,
        defs: Mapping[str, Any],
    ) -> dict[str, Any]:
        variants = schema_variants(node, defs)
        non_null = [item for item in variants if item.get("type") != "null"]
        if isinstance(value, Mapping):
            adapter_path = value.get("path")
            for item in non_null:
                path_schema = item.get("properties", {}).get("path", {})
                if path_schema and path_schema.get("type") == ("null" if adapter_path is None else "string"):
                    return item
            for item in non_null:
                if item.get("type") == "object":
                    return item
        if isinstance(value, bool):
            for item in non_null:
                if item.get("type") == "boolean":
                    return item
        if isinstance(value, int) and not isinstance(value, bool):
            for item in non_null:
                if item.get("type") == "integer":
                    return item
        if isinstance(value, float):
            for item in non_null:
                if item.get("type") == "number":
                    return item
        if isinstance(value, str):
            for item in non_null:
                if item.get("type") == "string":
                    return item
        return non_null[0] if non_null else (variants[0] if variants else {})

    def is_limit_field(path: tuple[str, ...], node: Any, defs: Mapping[str, Any]) -> bool:
        if path and path[-1] in {"batch_size", "mini_batch_size", "max_samples"}:
            return True
        resolved = schema_deref(node, defs)
        any_of = resolved.get("anyOf")
        if isinstance(any_of, list):
            has_minus_one = any(
                isinstance(branch, Mapping) and branch.get("const") == -1
                for branch in any_of
            )
            has_positive = any(
                isinstance(branch, Mapping) and (branch.get("minimum", 0) >= 1 or branch.get("exclusiveMinimum", -1) >= 0)
                for branch in any_of
            )
            if has_minus_one and has_positive:
                return True
        return False

    def schema_type_label(node: Any, defs: Mapping[str, Any]) -> str:
        resolved = schema_deref(node, defs)
        if is_limit_field((), resolved, defs):
            return "integer (-1 for All | >= 1)"
        variants = schema_variants(node, defs)
        labels = []
        for item in variants:
            if item.get("type") == "null":
                labels.append("null")
                continue
            if item.get("type") == "array":
                labels.append("array")
                continue
            if item.get("type") == "object":
                labels.append("object")
                continue
            labels.append(str(item.get("type", "value")))
        return " | ".join(dict.fromkeys(labels))

    def schema_default(node: Any, defs: Mapping[str, Any]) -> Any:
        resolved = schema_deref(node, defs)
        if is_limit_field((), resolved, defs):
            return -1
        if "default" in resolved:
            return resolved["default"]
        for item in schema_variants(resolved, defs):
            if "default" in item:
                return item["default"]
        return None

    def schema_constraints(node: Any, defs: Mapping[str, Any]) -> str:
        resolved = schema_deref(node, defs)
        if is_limit_field((), resolved, defs):
            return "-1 (All) or integer >= 1"
        constraints = []
        for item in schema_variants(node, defs):
            if item.get("type") == "null":
                continue
            if item.get("const") is not None:
                constraints.append(f"fixed={item['const']}")
            if item.get("enum"):
                constraints.append("one of " + ", ".join(str(value) for value in item["enum"]))
            if "minimum" in item:
                constraints.append(f"minimum={item['minimum']}")
            if "exclusiveMinimum" in item:
                constraints.append(f"> {item['exclusiveMinimum']}")
            if "maximum" in item:
                constraints.append(f"maximum={item['maximum']}")
            if "exclusiveMaximum" in item:
                constraints.append(f"< {item['exclusiveMaximum']}")
            if "minLength" in item:
                constraints.append(f"min length={item['minLength']}")
            if "maxLength" in item:
                constraints.append(f"max length={item['maxLength']}")
            if "format" in item:
                constraints.append(f"format={item['format']}")
            if "pattern" in item:
                constraints.append(f"pattern={item['pattern']}")
        return "; ".join(dict.fromkeys(constraints)) or "—"

    def schema_rows(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> list[dict[str, str]]:
        """Flatten the tracked schema into a compact field reference."""
        rows: list[dict[str, str]] = []

        def walk(node: Any, path: str, required: bool) -> None:
            resolved = schema_deref(node, defs)
            tuple_path = tuple(path.split(".")) if path else ()
            if is_limit_field(tuple_path, resolved, defs):
                desc = str(resolved.get("description", ""))
                desc = desc.replace("0 for all", "-1 for all")
                rows.append({
                    "path": path,
                    "type": schema_type_label(resolved, defs),
                    "required": "yes" if required else "no",
                    "default": "-1",
                    "constraints": "-1 (All) or integer >= 1",
                    "description": desc,
                })
                return
            if "anyOf" in resolved or "oneOf" in resolved:
                if schema_is_nullable(resolved, defs):
                    non_null = schema_variant_for_value(resolved, {}, defs)
                    if non_null.get("type") == "object" and non_null.get("properties"):
                        rows.append({
                            "path": path,
                            "type": schema_type_label(resolved, defs),
                            "required": "yes" if required else "no",
                            "default": schema_value_text(schema_default(resolved, defs)),
                            "constraints": schema_constraints(resolved, defs),
                            "description": str(resolved.get("description", "")),
                        })
                        # Optional objects still have a public field vocabulary.
                        # Include both generated and saved LoRA alternatives.
                        for branch in schema_variants(resolved, defs):
                            if branch.get("type") == "object":
                                walk(branch, path, False)
                        return
                if any(item.get("type") == "object" for item in schema_variants(resolved, defs)):
                    variant = schema_variant_for_value(resolved, {}, defs)
                    walk(variant, path, required)
                    return

            if resolved.get("type") == "object" and resolved.get("properties"):
                required_names = set(resolved.get("required", []))
                for name, child in resolved["properties"].items():
                    child_path = f"{path}.{name}" if path else name
                    walk(child, child_path, name in required_names)
                return

            if resolved.get("type") == "array":
                item = schema_deref(resolved.get("items", {}), defs)
                if item.get("type") == "object" and item.get("properties"):
                    item_required = set(item.get("required", []))
                    for name, child in item["properties"].items():
                        walk(child, f"{path}[].{name}", name in item_required)
                    return

            rows.append({
                "path": path,
                "type": schema_type_label(resolved, defs),
                "required": "yes" if required else "no",
                "default": schema_value_text(schema_default(resolved, defs)),
                "constraints": schema_constraints(resolved, defs),
                "description": str(resolved.get("description", "")),
            })

        for name, node in schema.get("properties", {}).items():
            walk(node, name, name in set(schema.get("required", [])))
        return rows

    def schema_value_text(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        return str(value)

    def filtered_schema_markdown(rows: list[dict[str, str]], query: str) -> str:
        needle = (query or "").strip().casefold()
        visible = [
            row for row in rows
            if not needle
            or needle in row["path"].casefold()
            or needle in row["description"].casefold()
        ]
        lines = [
            "| Field | Type | Required | Default | Constraints | Description |",
            "| --- | --- | :---: | --- | --- | --- |",
        ]
        for row in visible:
            values = [
                row["path"],
                row["type"],
                row["required"],
                row["default"],
                row["constraints"],
                row["description"],
            ]
            values = [html.escape(value).replace("|", "\\|").replace("\n", " ") for value in values]
            lines.append("| " + " | ".join(values) + " |")
        if not visible:
            lines.append("| No matching fields |  |  |  |  |  |")
        return "\n".join(lines)

    def schema_error_text(error: Any) -> str:
        path = ".".join(str(part) for part in error.absolute_path)
        return f"{path or '(root)'}: {error.message}"

    def _parse_editor_value(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return yaml.safe_load(stripped)
        except yaml.YAMLError:
            return value

    def _is_null_editor_value(value: Any) -> bool:
        return value is None or (
            isinstance(value, str)
            and value.strip().casefold() in {"", "null", "~", "(null)"}
        )

    def _serialize_field_value(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (Mapping, list, tuple)):
            return yaml_dump(value).strip()
        return str(value)

    def make_config_form(
        schema: Mapping[str, Any],
        defs: Mapping[str, Any],
        current_config: Mapping[str, Any],
        mo_module: Any,
        yaml_module: Any,
        pipeline: str = "es",
        registered_scorers: list[str] | None = None,
    ):
        """Build controls for the schema and return a schema-aware normalizer."""

        def fallback_for_schema(node: Any) -> Any:
            """Give missing inactive branches a valid, conservative form value."""
            resolved = schema_deref(node, defs)
            if schema_is_nullable(resolved, defs):
                return None
            resolved = schema_variant_for_value(resolved, {}, defs)
            if "default" in resolved:
                return copy.deepcopy(resolved["default"])
            if "const" in resolved:
                return copy.deepcopy(resolved["const"])
            if resolved.get("enum"):
                return copy.deepcopy(resolved["enum"][0])
            field_type = resolved.get("type")
            if field_type == "object":
                return {
                    name: fallback_for_schema(child)
                    for name, child in resolved.get("properties", {}).items()
                }
            if field_type == "array":
                return []
            if field_type == "boolean":
                return False
            if field_type == "integer":
                if "exclusiveMinimum" in resolved:
                    return int(resolved["exclusiveMinimum"]) + 1
                return int(resolved.get("minimum", 0))
            if field_type == "number":
                if "exclusiveMinimum" in resolved:
                    return float(resolved["exclusiveMinimum"]) + 1.0
                return float(resolved.get("minimum", 0.0))
            return ""

        def field_help(path: tuple[str, ...], node: Any) -> str:
            """Build the hover text for a schema-driven control."""
            resolved = schema_deref(node, defs)
            details = []
            description = str(resolved.get("description") or "").strip()
            if description:
                details.append(description + "\n")
            details.append(f"• Path: {'.'.join(path)}")
            details.append(f"• Type: {schema_type_label(resolved, defs)}")
            constraints = schema_constraints(resolved, defs)
            if constraints != "—":
                details.append(f"• Constraints: {constraints}")
            variants = schema_variants(resolved, defs)
            if "default" in resolved or any("default" in item for item in variants):
                details.append(f"• Default: {schema_value_text(schema_default(resolved, defs))}")
            return "\n".join(details)

        def label_for(path: tuple[str, ...], node: Mapping[str, Any], required: bool, is_container: bool = False, extra_text: str = "") -> str:
            title = str(node.get("title") or humanize(path[-1]))
            if required:
                title += " *"
            title += extra_text
            return title

        def build_field(
            path: tuple[str, ...],
            node: Any,
            value: Any,
            required: bool = False,
        ):
            raw = schema_deref(node, defs)
            label = label_for(path, raw, required)
            variants = schema_variants(raw, defs)
            
            help_text = field_help(path, raw)
            
            def with_help(ui_element):
                ui_element._custom_help = help_text
                return ui_element

            if is_limit_field(path, raw, defs):
                current_num = -1
                if isinstance(value, int) and not isinstance(value, bool):
                    current_num = value
                elif isinstance(value, Mapping):
                    if value.get("mode") == "All (-1)":
                        current_num = -1
                    elif "limit" in value:
                        try:
                            current_num = int(value["limit"])
                        except (TypeError, ValueError):
                            current_num = -1
                elif isinstance(value, str):
                    s = value.strip().casefold()
                    if s in {"all", "all (-1)", "-1", "(all)"}:
                        current_num = -1
                    else:
                        try:
                            current_num = int(s)
                        except ValueError:
                            current_num = -1

                is_all = (current_num == -1 or current_num is None)
                num_val = current_num if current_num > 0 else 1

                mode_control = mo_module.ui.radio(
                    options=["All (-1)", "Custom Limit"],
                    value="All (-1)" if is_all else "Custom Limit",
                    inline=True,
                    label=label,
                )
                limit_control = mo_module.ui.number(
                    value=num_val,
                    start=1,
                    step=1,
                    label="Custom Limit (>= 1)",
                )
                return with_help(mo_module.ui.dictionary({
                    "__is_limit_control__": mo_module.ui.text(value="true"),
                    "mode": mode_control,
                    "limit": limit_control,
                }, label=label))

            if path == ("evaluation", "scorers"):
                initial_scorers = {}
                if isinstance(value, list):
                    for item in value:
                        if isinstance(item, Mapping) and "name" in item:
                            try:
                                w = float(item.get("weight", 1.0))
                            except (TypeError, ValueError):
                                w = 1.0
                            initial_scorers[str(item["name"])] = w
                elif isinstance(value, Mapping) and ("active" in value or any(k.startswith("block_") for k in value)):
                    if "active" in value:
                        active_list = value.get("active") or []
                        weights_dict = value.get("weights") or {}
                        for name in active_list:
                            try:
                                w = float(weights_dict.get(name, 1.0))
                            except (TypeError, ValueError):
                                w = 1.0
                            initial_scorers[str(name)] = w
                        c_name = str(value.get("custom_name", "")).strip()
                        if c_name:
                            try:
                                cw = float(value.get("custom_weight", 1.0))
                            except (TypeError, ValueError):
                                cw = 1.0
                            initial_scorers[c_name] = cw
                    else:
                        for k in sorted(value.keys()):
                            if not k.startswith("block_"):
                                continue
                            blk = value[k]
                            if isinstance(blk, Mapping):
                                c_name = str(blk.get("custom_name", "")).strip()
                                s_name = c_name if c_name else str(blk.get("name", "(none)")).strip()
                                if s_name and s_name != "(none)":
                                    try:
                                        w = float(blk.get("weight", 1.0))
                                    except (TypeError, ValueError):
                                        w = 1.0
                                    initial_scorers[s_name] = w

                avail = list(registered_scorers or ["exact_match", "log_prob", "countdown", "gsm8k"])
                for name in initial_scorers:
                    if name not in avail:
                        avail.append(name)
                avail = sorted(dict.fromkeys(avail))

                active_defaults = [name for name in initial_scorers if name in avail]
                if not active_defaults and avail:
                    active_defaults = [avail[0]]

                active_multiselect = mo_module.ui.multiselect(
                    options=avail,
                    value=active_defaults,
                    label="Active Evaluator Scorers",
                )

                weights_controls = {}
                for name in avail:
                    weights_controls[name] = mo_module.ui.number(
                        value=initial_scorers.get(name, 1.0),
                        start=-1,
                        step=0.1,
                        label=f"Weight for {name} (-1: evaluation only; 0: all-scope diagnostic)",
                    )

                custom_name_control = mo_module.ui.text(
                    value="",
                    placeholder="Enter custom scorer name...",
                    label="Custom Scorer Name",
                )
                custom_weight_control = mo_module.ui.number(
                    value=1.0,
                    start=-1,
                    step=0.1,
                    label="Custom Scorer Weight (-1: evaluation only)",
                )

                panel_dict = {
                    "__is_scorer_panel__": mo_module.ui.text(value="true"),
                    "active": active_multiselect,
                    "weights": mo_module.ui.dictionary(weights_controls),
                    "custom_name": custom_name_control,
                    "custom_weight": custom_weight_control,
                }
                return with_help(mo_module.ui.dictionary(panel_dict, label=label))

            if schema_is_nullable(raw, defs):
                non_null = [item for item in variants if item.get("type") != "null"]
                non_null_node = schema_variant_for_value(raw, value, defs)
                enum = non_null_node.get("enum")
                if enum:
                    options = ["(null)", *enum]
                    selected = "(null)" if value is None else value
                    if selected not in options:
                        selected = "(null)" if value is None else options[1]
                    return with_help(mo_module.ui.dropdown(options=options, value=selected, label=label))
                if any(item.get("type") == "object" for item in non_null):
                    return with_help(mo_module.ui.code_editor(
                        value=yaml_dump(value).strip(),
                        language="yaml",
                        label=f"{label} (YAML object or null)",
                        min_height=160,
                    ))
                return with_help(mo_module.ui.text(
                    value="" if value is None else _serialize_field_value(value),
                    label=f"{label} (blank = null)",
                ))

            resolved = schema_variant_for_value(raw, value, defs)
            enum = resolved.get("enum")
            const = resolved.get("const")
            if const is not None:
                enum = [const]
            if enum:
                selected = value if value in enum else (
                    resolved.get("default") if resolved.get("default") in enum else enum[0]
                )
                return with_help(mo_module.ui.dropdown(options=enum, value=selected, label=label))

            field_type = resolved.get("type")
            if field_type == "string":
                return with_help(mo_module.ui.text(
                    value="" if value is None else str(value),
                    label=label,
                ))
            if field_type == "integer":
                try:
                    number = int(value if value is not None else fallback_for_schema(resolved))
                except (TypeError, ValueError):
                    number = int(fallback_for_schema(resolved))
                return with_help(mo_module.ui.number(value=number, step=1, label=label))
            if field_type == "number":
                try:
                    number = float(value if value is not None else fallback_for_schema(resolved))
                except (TypeError, ValueError):
                    number = float(fallback_for_schema(resolved))
                return with_help(mo_module.ui.number(value=number, label=label))
            if field_type == "boolean":
                return with_help(mo_module.ui.checkbox(value=bool(value), label=label))
            if field_type == "array":
                items = schema_deref(resolved.get("items", {}), defs)
                if items.get("type") == "object" or "anyOf" in items:
                    initial = _serialize_field_value(value if value is not None else [])
                    return with_help(mo_module.ui.code_editor(
                        value=initial,
                        language="yaml",
                        label=f"{label} (YAML list)",
                        min_height=120,
                    ))
                initial = ", ".join(str(item) for item in (value or []))
                return with_help(mo_module.ui.text(
                    value=initial,
                    label=f"{label} (comma-separated)",
                ))
            if field_type == "object" and resolved.get("properties"):
                children = {}
                current_mapping = value if isinstance(value, Mapping) else {}
                required_names = set(resolved.get("required", []))
                for name, child in resolved["properties"].items():
                    if path == ("algorithm",) and name == "family":
                        continue
                    children[name] = build_field(
                        (*path, name),
                        child,
                        current_mapping.get(name),
                        name in required_names,
                    )
                return with_help(mo_module.ui.dictionary(children, label=label))

            return with_help(mo_module.ui.text(
                value=_serialize_field_value(value),
                label=f"{label} (YAML value)",
            ))

        def normalize(value: Any, node: Any, path: tuple[str, ...] = ()) -> Any:
            raw = schema_deref(node, defs)
            if is_limit_field(path, raw, defs):
                if isinstance(value, Mapping) and ("mode" in value or "__is_limit_control__" in value):
                    if value.get("mode") == "All (-1)":
                        return -1
                    limit_val = value.get("limit")
                    try:
                        return int(limit_val)
                    except (TypeError, ValueError):
                        return limit_val
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
                if isinstance(value, str):
                    s = value.strip().casefold()
                    if s in {"all", "all (-1)", "-1", "(all)"}:
                        return -1
                    try:
                        return int(s)
                    except ValueError:
                        return value
                return value

            if path == ("evaluation", "scorers"):
                if isinstance(value, Mapping) and ("__is_scorer_panel__" in value or "active" in value or any(k.startswith("block_") for k in value)):
                    active_names = list(value.get("active") or [])
                    weights_dict = value.get("weights") or {}
                    custom_name = str(value.get("custom_name") or "").strip()
                    custom_weight = value.get("custom_weight")

                    scorers_list = []
                    seen_names = set()

                    for s_name in active_names:
                        if not s_name or s_name in seen_names:
                            continue
                        seen_names.add(s_name)
                        w_val = weights_dict.get(s_name, 1.0)
                        try:
                            w_float = float(w_val) if w_val is not None else 1.0
                        except (TypeError, ValueError):
                            w_float = 1.0
                        scorers_list.append({"name": s_name, "weight": w_float})

                    if custom_name and custom_name not in seen_names:
                        seen_names.add(custom_name)
                        try:
                            cw_float = float(custom_weight) if custom_weight is not None else 1.0
                        except (TypeError, ValueError):
                            cw_float = 1.0
                        scorers_list.append({"name": custom_name, "weight": cw_float})

                    if not scorers_list:
                        fallback_name = (registered_scorers or ["exact_match"])[0]
                        scorers_list = [{"name": fallback_name, "weight": 1.0}]
                    return scorers_list
                if isinstance(value, list):
                    return value
                if isinstance(value, str):
                    parsed = _parse_editor_value(value)
                    if isinstance(parsed, list):
                        return parsed
                return value

            if schema_is_nullable(raw, defs):
                if _is_null_editor_value(value):
                    return None
                parsed = _parse_editor_value(value)
                return normalize(parsed, schema_variant_for_value(raw, parsed, defs), path)

            resolved = schema_variant_for_value(raw, value, defs)
            field_type = resolved.get("type")
            if field_type == "object":
                parsed = _parse_editor_value(value) if isinstance(value, str) else value
                if not isinstance(parsed, Mapping):
                    return parsed
                result = dict(parsed)
                required_names = set(resolved.get("required", []))
                for name, child in resolved.get("properties", {}).items():
                    if name in parsed:
                        result[name] = normalize(parsed[name], child, (*path, name))
                    elif name in required_names:
                        result[name] = None
                return result
            if field_type == "array":
                parsed = value
                if isinstance(value, str):
                    parsed = _parse_editor_value(value)
                    if not isinstance(parsed, list):
                        parsed = [
                            item.strip() for item in value.split(",") if item.strip()
                        ]
                if parsed is None:
                    return []
                if not isinstance(parsed, (list, tuple)):
                    return parsed
                item_schema = resolved.get("items", {})
                return [normalize(item, item_schema, (*path, str(idx))) for idx, item in enumerate(parsed)]
            if field_type == "integer":
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return value
            if field_type == "number":
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return value
            if field_type == "boolean" and isinstance(value, str):
                return value.strip().casefold() in {"true", "1", "yes", "on"}
            return value

        root_properties = schema.get("properties", {})
        root_required = set(schema.get("required", []))
        controls = {
            name: build_field(
                (name,),
                node,
                current_config.get(name),
                name in root_required,
            )
            for name, node in root_properties.items()
        }
        form = mo_module.ui.dictionary(controls)

        def build_schema_table(node: Mapping[str, Any], path: tuple[str, ...] = ()) -> list[dict[str, str]]:
            rows = []
            if node.get("type") == "object" and "properties" in node:
                for k, v in node["properties"].items():
                    rows.extend(build_schema_table(v, path + (k,)))
            else:
                title = str(node.get("title") or humanize(path[-1] if path else ""))
                desc = field_help(path, node).replace("\n", " ").replace("|", r"\|")
                rows.append({
                    "Field": " > ".join(path),
                    "Title": title,
                    "Description": desc
                })
            return rows

        schema_rows = build_schema_table(schema)
        schema_md = "| Field | Title | Description |\n|---|---|---|\n"
        for r in schema_rows:
            schema_md += f"| `{r['Field']}` | {r['Title']} | {r['Description']} |\n"
            
        schema_table = mo_module.md(schema_md)
        schema_accordion = mo_module.accordion({"ℹ️ Schema Documentation": schema_table})


        def normalize_form(form_value: Mapping[str, Any]) -> dict[str, Any]:
            normalized = {
                name: normalize(form_value.get(name), node, (name,))
                for name, node in root_properties.items()
            }
            algorithm = normalized.get("algorithm")
            if isinstance(algorithm, dict):
                if pipeline:
                    algorithm["family"] = pipeline
                selected_algorithm = algorithm.get("name")
                algorithm_configs = algorithm.get("configs")
                if isinstance(selected_algorithm, str) and isinstance(algorithm_configs, Mapping):
                    algorithm["configs"] = (
                        {selected_algorithm: algorithm_configs[selected_algorithm]}
                        if selected_algorithm in algorithm_configs
                        else {}
                    )

            return normalized

        return form, normalize_form, schema_accordion

    def action_button(mo_module: Any, label: str, disabled: bool = False):
        if hasattr(mo_module.ui, "run_button"):
            return mo_module.ui.run_button(label=label, disabled=disabled)
        return mo_module.ui.button(label=label, disabled=disabled)

    def pre_block(mo_module: Any, value: Any, limit: int = 12000):
        text = str(value)
        if len(text) > limit:
            text = text[:limit] + f"\n... truncated {len(str(value)) - limit} characters"
        return mo_module.Html(
            "<pre style='white-space:pre-wrap;word-break:break-word;"
            "margin:0;padding:10px 12px;border-radius:8px;"
            "font-size:12px;line-height:1.45;"
            "border:1px solid rgba(148,163,184,.35);'>"
            + html.escape(text)
            + "</pre>"
        )

    def flatten_mapping(value: Any, prefix: str = "") -> dict[str, Any]:
        if not isinstance(value, Mapping) or not value:
            return {prefix: value}
        result = {}
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            result.update(flatten_mapping(child, child_prefix))
        return result

    def changed_from_default(
        defaults: Mapping[str, Any],
        effective: Mapping[str, Any],
    ) -> list[tuple[str, Any, Any]]:
        default_flat = flatten_mapping(defaults)
        effective_flat = flatten_mapping(effective)
        changes = []
        for path in sorted(set(default_flat) | set(effective_flat)):
            before = default_flat.get(path)
            after = effective_flat.get(path)
            if before != after:
                changes.append((path, before, after))
        return changes

    def value_text(value: Any) -> str:
        if isinstance(value, (Mapping, list, tuple)):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value)

    def effective_summary(pipeline: str, config: Mapping[str, Any]) -> str:
        experiment = config.get("experiment", {})
        data = config.get("data", {})
        model = config.get("model", {})
        algorithm = config.get("algorithm", {})
        common = algorithm.get("common", {}) if isinstance(algorithm, Mapping) else {}
        runtime = config.get("runtime", {})
        tensors = config.get("tensors", {})
        evaluation = config.get("evaluation", {})
        generation = evaluation.get("generation", {}) if isinstance(evaluation, Mapping) else {}
        validation = config.get("telemetry", {}).get("validation", {})
        name = experiment.get("name") or "(derived at runtime)"
        if pipeline == "es":
            b_val = common.get('batch_size', '—')
            b_disp = "all (-1)" if b_val == -1 else b_val
            optimizer = (
                f"steps={common.get('num_steps', '—')}, "
                f"population={common.get('population_size', '—')}, "
                f"batch={b_disp}"
            )
        else:
            optimizer = (
                f"steps={common.get('num_steps', '—')}, "
                f"device batch={common.get('per_device_train_batch_size', '—')}, "
                f"grad accumulation={common.get('gradient_accumulation_steps', '—')}"
            )
        val_max = data.get("validation", {}).get("max_samples", "—")
        val_max_disp = "all (-1)" if val_max == -1 else val_max
        rows = [
            ("Pipeline", PIPELINES[pipeline]["label"]),
            ("Experiment", name),
            ("Training file", data.get("train", {}).get("file", "—")),
            ("Task", "inferred from prepared record data_source"),
            ("Model", model.get("id", "—")),
            ("Algorithm", algorithm.get("name", "—")),
            ("Optimization", optimizer),
            ("Generation", f"max tokens={generation.get('max_response_length', '—')}, temperature={generation.get('temperature', '—')}, rollouts={generation.get('num_rollouts', '—')}"),
            ("Validation", f"every {validation.get('interval', 0)} step(s), max samples={val_max_disp}"),
            (
                "Resources",
                f"cpus={runtime.get('cpus', '—')}, "
                f"gpus={runtime.get('gpus', '—')}, "
                f"model dtype={tensors.get('model_dtype', '—')}",
            ),
            ("Artifacts", config.get("storage", {}).get("artifact_root", "—")),
        ]
        lines = ["| Setting | Effective value |", "| --- | --- |"]
        for key, value in rows:
            escaped_value = value_text(value).replace("|", "\\|")
            lines.append(f"| {key} | {escaped_value} |")
        return "\n".join(lines)

    def inspect_payload(
        pipeline: str,
        payload_text: str,
        schema: Mapping[str, Any],
        defaults: Mapping[str, Any],
    ) -> dict[str, Any]:
        payload, parse_error = parse_yaml_mapping(payload_text)
        if parse_error:
            return {
                "payload": payload,
                "merged": {},
                "errors": [parse_error],
                "warnings": [],
                "parse_error": parse_error,
                "schema_available": bool(schema),
            }
        merged = deep_merge(defaults, payload)
        errors = []
        schema_available = jsonschema is not None and bool(schema)
        if not schema:
            errors.append("No tracked schema is available for the selected pipeline.")
        elif jsonschema is None:
            errors.append("The optional jsonschema package is unavailable; use pipeline preflight for authoritative validation.")
        else:
            validator = jsonschema.Draft202012Validator(schema)
            errors = [schema_error_text(error) for error in validator.iter_errors(merged)]

        warnings = []
        family = merged.get("algorithm", {}).get("family") if isinstance(merged.get("algorithm"), Mapping) else None
        if family != pipeline:
            warnings.append(
                f"The selected dashboard pipeline is {pipeline!r}, but algorithm.family resolves to {family!r}."
            )
        algorithm = merged.get("algorithm", {})
        if isinstance(algorithm, Mapping):
            selected = algorithm.get("name")
            configs = algorithm.get("configs")
            if isinstance(selected, str) and isinstance(configs, Mapping) and selected not in configs:
                warnings.append(f"algorithm.configs has no block for the selected strategy {selected!r}.")
        artifact_root = merged.get("storage", {}).get("artifact_root") if isinstance(merged.get("storage"), Mapping) else None
        if isinstance(artifact_root, str) and not Path(artifact_root).is_absolute():
            warnings.append(
                "storage.artifact_root is relative. Its base is the selected file directory for a file-backed preflight, "
                "or the repository root for a new configuration."
            )
        if not errors and not warnings:
            warnings.append("The merged document passes the tracked JSON Schema. Runtime cross-field rules are checked by the pipeline.")
        return {
            "payload": payload,
            "merged": merged,
            "errors": errors,
            "warnings": warnings,
            "parse_error": None,
            "schema_available": schema_available,
        }

    def run_preflight(
        pipeline: str,
        yaml_text: str,
        working_directory: Path,
    ) -> dict[str, Any]:
        """Run the real pipeline smoke path in a subprocess, with readable output."""
        info = PIPELINES[pipeline]
        command = [
            sys.executable,
            "-m",
            info["module"],
            "--config",
            "-",
            "--smoke-run",
            "--output-format",
            "json",
        ]
        environment = {
            **os.environ,
            "PYTHONPATH": str(WORKSPACE_ROOT),
        }
        try:
            result = subprocess.run(
                command,
                input=yaml_text,
                cwd=str(working_directory),
                env=environment,
                capture_output=True,
                text=True,
                timeout=900,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "success": False,
                "returncode": None,
                "stdout": exc.stdout or "",
                "stderr": "Pipeline preflight exceeded the 15-minute dashboard timeout.",
                "report": None,
                "command": command,
            }
        except OSError as exc:
            return {
                "success": False,
                "returncode": None,
                "stdout": "",
                "stderr": f"Could not start pipeline preflight: {exc}",
                "report": None,
                "command": command,
            }

        report = None
        for line in reversed(result.stdout.splitlines()):
            try:
                candidate = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, Mapping):
                report = dict(candidate)
                break
        return {
            "success": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "report": report,
            "command": command,
        }

    return (
        CONFIG_ROOT,
        DEFAULT_ROOT,
        PIPELINES,
        PIPELINE_OPTIONS,
        REGISTERED_SCORERS,
        NEW_CONFIG,
        SCHEMA_ROOT,
        WORKSPACE_ROOT,
        action_button,
        changed_from_default,
        deep_merge,
        display_path,
        effective_summary,
        filtered_schema_markdown,
        flatten_mapping,
        humanize,
        infer_pipeline,
        inspect_payload,
        is_limit_field,
        list_config_files,
        load_schema,
        make_config_form,
        mo,
        pre_block,
        read_yaml_mapping,
        run_preflight,
        safe_config_path,
        schema_rows,
        Path,
        json,
        yaml,
        yaml_dump,
    )


@app.cell
def _(CONFIG_ROOT, SCHEMA_ROOT, WORKSPACE_ROOT, display_path, mo):
    mo.md(
        f"""
        # RealLLMs configuration dashboard

        Build, inspect, validate, and save the YAML overlay that will be supplied to
        an ES or first-order run. The dashboard loads the tracked JSON Schema artifacts
        directly from {display_path(SCHEMA_ROOT)}; it does not depend on the launch directory or on
        importing a pipeline just to render the form.

        **Workspace:** {WORKSPACE_ROOT}

        **Configuration tree:** {display_path(CONFIG_ROOT)}

        **Tracked schemas:** {display_path(SCHEMA_ROOT)}

        The fast check below validates the merged document against the selected
        schema. The optional pipeline preflight is the authoritative check and may
        resolve a model and dataset from the network.
        """
    )
    return


@app.cell
def _(CONFIG_ROOT, NEW_CONFIG, action_button, display_path, list_config_files, mo):
    refresh_button = mo.ui.button(
        label="Refresh configuration files",
        value=0,
        on_click=lambda count: count + 1,
    )
    file_options = [NEW_CONFIG, *list_config_files()]
    file_picker = mo.ui.dropdown(
        options=file_options,
        value=NEW_CONFIG,
        label="Configuration file",
        searchable=True,
        full_width=True,
    )
    mo.vstack(
        [
            mo.hstack([file_picker, refresh_button], align="end", gap=1),
            mo.md(
                "Files are relative to "
                + display_path(CONFIG_ROOT)
                + ". Choose a file to edit it, or start from the selected pipeline defaults."
            ),
        ]
    )
    return file_picker, refresh_button


@app.cell
def _(
    CONFIG_ROOT,
    NEW_CONFIG,
    display_path,
    file_picker,
    mo,
    read_yaml_mapping,
    safe_config_path,
):
    selected_name = str(file_picker.value or NEW_CONFIG)
    selected_path = None
    selected_config = {}
    selected_text = ""
    selected_error = None
    if selected_name != NEW_CONFIG:
        selected_path = safe_config_path(selected_name)
        if selected_path is None:
            selected_error = "The selected path is not a YAML file inside configurations/."
        elif not selected_path.is_file():
            selected_error = f"Configuration file not found: {display_path(selected_path)}"
        else:
            selected_config, selected_text, selected_error = read_yaml_mapping(selected_path)

    if selected_name == NEW_CONFIG:
        source_note = "New configuration: the selected pipeline default will seed the form and preview."
    else:
        source_note = f"Loaded {display_path(selected_path)}"
        if selected_path is not None and selected_path.is_file():
            source_note += f" ({selected_path.stat().st_size:,} bytes)"
    if selected_error:
        source_note += f"\n\n⚠️ {selected_error}"
    mo.md(source_note)
    return selected_config, selected_error, selected_name, selected_path, selected_text


@app.cell
def _(PIPELINES, PIPELINE_OPTIONS, infer_pipeline, mo, selected_config, selected_name):
    inferred_pipeline = infer_pipeline(selected_config, selected_name)
    pipeline_picker = mo.ui.dropdown(
        options=PIPELINE_OPTIONS,
        value=PIPELINES[inferred_pipeline]["label"],
        label="Pipeline",
        full_width=True,
    )
    mo.md(
        "The pipeline is inferred from algorithm.family when possible. Changing it "
        "changes the schema and default used for the form; it does not rewrite the loaded file."
    )
    pipeline_picker
    return pipeline_picker


@app.cell
def _(DEFAULT_ROOT, PIPELINES, load_schema, pipeline_picker, read_yaml_mapping, refresh_button):
    refresh_button.value
    pipeline = pipeline_picker.value
    schema, schema_error, schema_path = load_schema(pipeline)
    default_path = DEFAULT_ROOT / PIPELINES[pipeline]["default"]
    default_config, default_text, default_error = read_yaml_mapping(default_path)
    defs = schema.get("$defs", {})
    return (
        default_config,
        default_error,
        default_path,
        default_text,
        defs,
        schema,
        schema_error,
        schema_path,
    )


@app.cell
def _(
    REGISTERED_SCORERS,
    SCHEMA_ROOT,
    defs,
    mo,
    pipeline_picker,
    schema,
    schema_error,
    schema_path,
    schema_rows,
    default_error,
    display_path,
):
    rows = schema_rows(schema, defs) if schema else []
    required_count = sum(row["required"] == "yes" for row in rows)
    schema_search = mo.ui.text(
        value="",
        placeholder="Filter fields by path or description",
        label="Schema reference filter",
        full_width=True,
    )
    overview = (
        f"**Schema artifact:** {display_path(schema_path)}  \n"
        f"**Fields:** {len(rows)} leaf fields ({required_count} required)  \n"
        f"**Registered scorers discovered:** {', '.join(REGISTERED_SCORERS)}"
    )
    schema_problem = schema_error or default_error
    if schema_problem:
        overview += f"  \n**Load problem:** {schema_problem}"
    mo.vstack([mo.md(overview), schema_search])
    return rows, schema_search


@app.cell
def _(filtered_schema_markdown, mo, rows, schema_search):
    mo.accordion(
        {
            "Tracked schema field reference": mo.md(
                filtered_schema_markdown(rows, schema_search.value)
            )
        }
    )
    return


@app.cell
def _(deep_merge, default_config, selected_config):
    effective_config = deep_merge(default_config, selected_config)
    return effective_config


@app.cell
def _(
    defs,
    effective_config,
    make_config_form,
    mo,
    pipeline_picker,
    REGISTERED_SCORERS,
    schema,
    yaml,
):
    if schema:
        config_form, normalize_form, schema_accordion = make_config_form(
            schema,
            defs,
            effective_config,
            mo,
            yaml,
            pipeline_picker.value,
            REGISTERED_SCORERS,
        )
    else:
        config_form = None
        normalize_form = lambda value: {}
        schema_accordion = None
    return config_form, normalize_form, schema_accordion


@app.cell
def _(config_form, html, schema_accordion, mo):
    if config_form is None:
        form_display = mo.callout(
            "The form is unavailable until the tracked schema loads.",
            kind="danger",
        )
    else:
        _form_val = getattr(config_form, "value", {})
        elements = getattr(config_form, "elements", {})

        def humanized(name: str) -> str:
            return name.replace("_", " ").title()

        def render_with_help(ui_el):
            # Limit control custom display
            if hasattr(ui_el, "elements") and "__is_limit_control__" in ui_el.elements:
                mode_el = ui_el.elements["mode"]
                limit_el = ui_el.elements["limit"]
                help_text = getattr(ui_el, "_custom_help", "")
                
                if mode_el.value == "Custom Limit":
                    limit_view = mo.hstack([mode_el, limit_el], gap=2, align="center")
                else:
                    limit_view = mo.hstack([
                        mode_el,
                        mo.md("<span style='font-size: 0.85em; opacity: 0.6;'>(Unlimited: serializes to -1)</span>")
                    ], gap=1, align="center")

                if help_text:
                    return mo.md(f'''<details style="margin-bottom: 12px;">
<summary style="list-style: none; display: block; cursor: pointer; user-select: none;">
{limit_view}
</summary>
<div style="margin-top: 4px; padding-left: 12px; border-left: 2px solid var(--gray-5); font-size: 0.85em; color: var(--gray-11); white-space: pre-wrap;">{html.escape(help_text)}</div>
</details>''')
                return limit_view

            # Scorer selection panel custom display
            if hasattr(ui_el, "elements") and "__is_scorer_panel__" in ui_el.elements:
                active_multiselect = ui_el.elements["active"]
                weights_dict = ui_el.elements["weights"].elements
                custom_name_el = ui_el.elements["custom_name"]
                custom_weight_el = ui_el.elements["custom_weight"]

                selected_names = list(active_multiselect.value or [])
                custom_name = str(custom_name_el.value or "").strip()

                active_entries = []
                for s_name in selected_names:
                    w_el = weights_dict.get(s_name)
                    w_val = 1.0
                    if w_el is not None:
                        try:
                            w_val = float(w_el.value) if w_el.value is not None and float(w_el.value) > 0 else 1.0
                        except (TypeError, ValueError):
                            w_val = 1.0
                    active_entries.append((s_name, w_el, w_val))

                if custom_name and custom_name not in selected_names:
                    try:
                        cw_val = float(custom_weight_el.value) if custom_weight_el.value is not None and float(custom_weight_el.value) > 0 else 1.0
                    except (TypeError, ValueError):
                        cw_val = 1.0
                    active_entries.append((custom_name, custom_weight_el, cw_val))

                total_weight = sum(w for _, _, w in active_entries)

                scorer_rows = []
                for s_name, w_input, w_val in active_entries:
                    norm_w = (w_val / total_weight) if total_weight > 0 else 0.0
                    badge = mo.md(
                        f"<span style='background: rgba(56, 189, 248, 0.15); color: #0284c7; "
                        f"padding: 3px 8px; border-radius: 6px; font-weight: 600; font-size: 0.85em;'>"
                        f"Normalized: {norm_w:.1%} ({norm_w:.3f})</span>"
                    )
                    row_ui = mo.hstack([
                        mo.md(f"**`{s_name}`**"),
                        w_input,
                        badge
                    ], justify="space-between", align="center", gap=2)
                    scorer_rows.append(row_ui)

                warnings = []
                if not active_entries:
                    warnings.append(mo.callout("⚠️ Please select at least one active scorer.", kind="warn"))
                elif custom_name and custom_name in selected_names:
                    warnings.append(mo.callout(f"⚠️ Custom scorer `{custom_name}` is already selected in the active list above.", kind="warn"))

                summary = mo.md(
                    f"<div style='font-size: 0.85em; opacity: 0.75; margin-top: 4px;'>"
                    f"Total weight: <b>{total_weight:.3f}</b> &bull; Normalized weights sum to 100% and are for live inspection only (not written to YAML).</div>"
                )

                custom_accordion = mo.accordion({
                    "Add Custom Scorer (Optional)": mo.hstack([custom_name_el, custom_weight_el], gap=2, align="end")
                })

                return mo.vstack([
                    active_multiselect,
                    *warnings,
                    mo.vstack(scorer_rows, gap=1) if scorer_rows else mo.md(""),
                    summary if scorer_rows else mo.md(""),
                    custom_accordion,
                ], gap=1)

            # If it's a dictionary of UI elements, recursively build its children.
            if hasattr(ui_el, "elements") and not hasattr(ui_el, "configs"):
                child_layouts = []
                for k, v in ui_el.elements.items():
                    child_layouts.append(render_with_help(v))
                
                # Check if this object itself has help text
                help_text = getattr(ui_el, "_custom_help", "")
                
                if help_text:
                    header = mo.md(f'''<details style="margin-bottom: 8px; font-size: 0.85em; color: var(--gray-11);"><summary style="cursor: pointer; opacity: 0.6; margin-left: 4px; user-select: none;">Section description</summary><div style="margin-top: 4px; padding-left: 8px; border-left: 2px solid var(--gray-5); white-space: pre-wrap;">{html.escape(help_text)}</div></details>''')
                    return mo.vstack([header, mo.vstack(child_layouts, gap=0)])
                return mo.vstack(child_layouts, gap=0)
            
            help_text = getattr(ui_el, "_custom_help", "")
            if not help_text:
                return ui_el
                
            return mo.md(f'''<details style="margin-bottom: 12px;">
<summary style="list-style: none; display: block; cursor: pointer; user-select: none;">
{ui_el}
</summary>
<div style="margin-top: 4px; padding-left: 12px; border-left: 2px solid var(--gray-5); font-size: 0.85em; color: var(--gray-11); white-space: pre-wrap;">{html.escape(help_text)}</div>
</details>''')

        def sampling_display(sampling: Any):
            sections = {}
            for name, element in getattr(sampling, "elements", {}).items():
                sections[humanized(name)] = render_with_help(element)
            return mo.accordion(sections)

        sections = {}
        for name, element in elements.items():
            if name != "algorithm":
                sections[humanized(name)] = render_with_help(element)
                continue

            algorithm_sections = {}
            algo_elements = getattr(element, "elements", {})
            
            # 1. Algorithm Selection
            if "name" in algo_elements:
                algorithm_sections["Algorithm Selection"] = render_with_help(algo_elements["name"])
                
            # 2. Common Settings
            if "common" in algo_elements:
                algorithm_sections["Common Settings"] = render_with_help(algo_elements["common"])
                
            # 3. Strategy Configuration: ONLY keys related to the chosen algorithm!
            selected_algo = None
            if "name" in algo_elements:
                selected_algo = algo_elements["name"].value
            if not selected_algo and isinstance(_form_val.get("algorithm"), dict):
                selected_algo = _form_val["algorithm"].get("name")
                
            if "configs" in algo_elements:
                configs_element = algo_elements["configs"]
                if hasattr(configs_element, "elements"):
                    if selected_algo and selected_algo in configs_element.elements:
                        active_branch = configs_element.elements[selected_algo]
                        algorithm_sections[f"Algorithm Configuration ({selected_algo})"] = render_with_help(active_branch)
                    else:
                        algorithm_sections["Algorithm Configuration"] = mo.callout(
                            f"No settings block available for {selected_algo!r}.",
                            kind="warn"
                        )
                        
            # 4. Sampling Settings (ES)
            if "sampling" in algo_elements:
                algorithm_sections["Sampling"] = sampling_display(algo_elements["sampling"])
                
            sections["Algorithm"] = mo.accordion(algorithm_sections)

        form_display = mo.vstack(
            [
                mo.md(
                    "## Schema-driven form\n\n"
                    "The form is a complete resolved view: it starts from the selected "
                    "pipeline default and overlays the selected file. Select an algorithm "
                    "name to reveal only its relevant settings. Click on the info dropdown below any field to view its description."
                ),
                schema_accordion,
                mo.accordion(sections),
            ]
        )
    return form_display


@app.cell
def _(config_form, normalize_form, yaml_dump):
    if config_form is None:
        form_value = {}
        form_yaml = ""
    else:
        form_value = normalize_form(config_form.value)
        form_yaml = yaml_dump(form_value)
    return form_value, form_yaml


@app.cell
def _(form_yaml, mo):
    payload_editor = mo.ui.code_editor(
        value=form_yaml,
        language="yaml",
        disabled=True,
    )
    preview_display = mo.vstack(
        [
            mo.md(
                "## YAML payload preview\n\n"
                "This read-only preview is generated from the schema-driven form. "
                "The form is the source of truth; the preview shows the selected "
                "algorithm and sampling settings that will be validated and saved."
            ),
            payload_editor,
        ]
    )
    return payload_editor, preview_display


@app.cell
def _(form_display, mo, preview_display):
    mo.hstack(
        [form_display, preview_display],
        justify="start",
        align="start",
        wrap=True,
        gap=1,
        widths=[1.35, 1],
    )


@app.cell
def _(default_config, inspect_payload, payload_editor, pipeline_picker, schema, selected_config, yaml_dump):
    local_report = inspect_payload(
        pipeline_picker.value,
        payload_editor.value,
        schema,
        default_config,
    )
    source_report = inspect_payload(
        pipeline_picker.value, yaml_dump(selected_config), schema, default_config,
    )
    # Unknown input fields must remain errors even when the form has no widget
    # for them. Loading an obsolete YAML does not silently migrate its fields.
    local_report["errors"].extend(
        f"Loaded YAML: {error}" for error in source_report["errors"]
        if "Additional properties are not allowed" in error
    )
    return local_report


@app.cell
def _(
    changed_from_default,
    default_config,
    effective_summary,
    local_report,
    mo,
    pipeline_picker,
    pre_block,
    yaml,
):
    errors = local_report["errors"]
    warnings = local_report["warnings"]
    merged = local_report["merged"]
    if errors:
        status = mo.callout(
            mo.md(
                "### Local validation failed\n\n"
                + "\n".join(f"- {error}" for error in errors[:80])
                + (f"\n\n... and {len(errors) - 80} more." if len(errors) > 80 else "")
            ),
            kind="danger",
        )
    else:
        status = mo.callout(
            "Local JSON Schema validation passed. The pipeline still owns cross-field and runtime checks.",
            kind="success",
        )
    warning_block = (
        mo.callout(
            mo.md("### Diagnostics\n\n" + "\n".join(f"- {warning}" for warning in warnings)),
            kind="warn",
        )
        if warnings
        else mo.md("")
    )
    if merged:
        changes = changed_from_default(default_config, merged)
        diff_lines = [
            "| Field | Default | Effective |",
            "| --- | --- | --- |",
        ]
        for path, before, after in changes[:120]:
            escaped_before = str(before).replace("|", "\\|")
            escaped_after = str(after).replace("|", "\\|")
            diff_lines.append(
                f"| {path} | {escaped_before} | {escaped_after} |"
            )
        if len(changes) > 120:
            diff_lines.append(f"| ... | {len(changes) - 120} more changes |  |")
        diff = "\n".join(diff_lines) if changes else "The effective configuration matches the selected default."
        details = mo.accordion(
            {
                "Effective run summary": mo.md(effective_summary(pipeline_picker.value, merged)),
                "Changes from selected default": mo.md(diff),
                "Merged YAML sent to the configuration model": pre_block(
                    mo,
                    yaml.safe_dump(
                        merged,
                        sort_keys=False,
                        allow_unicode=True,
                    ),
                ),
            }
        )
    else:
        details = mo.md("")
    mo.vstack([status, warning_block, details])
    return


@app.cell
def _(action_button, mo):
    preflight_button = action_button(mo, "Run actual pipeline preflight")
    mo.md(
        "## Pipeline preflight\n\n"
        "This invokes the selected module with smoke-run. It can download the "
        "configured model and dataset, but it does not initialize CUDA, Ray, vLLM, "
        "a Trainer, or a training run."
    )
    preflight_button
    return preflight_button


@app.cell
def _(
    form_yaml,
    mo,
    pipeline_picker,
    preflight_button,
    run_preflight,
    WORKSPACE_ROOT,
):
    preflight_result = None
    if preflight_button.value:
        with mo.status.spinner("Running preflight validation..."):
            preflight_result = run_preflight(
                pipeline_picker.value,
                form_yaml,
                WORKSPACE_ROOT,
            )
    return (preflight_result,)


@app.cell
def _(json, mo, pre_block, preflight_result):
    if preflight_result is None:
        preflight_display = mo.md("No pipeline preflight has been requested.")
    elif preflight_result["success"]:
        report = preflight_result.get("report") or {}
        facts = [
            f"**Status:** PASS",
            f"**Experiment:** {report.get('experiment', '—')}",
            f"**Model:** {report.get('model', '—')}",
            f"**Task:** {report.get('task', '—')}",
            f"**Training samples:** {report.get('train_samples', '—')}",
            f"**Artifact root:** {report.get('artifact_root', '—')}",
        ]
        preflight_display = mo.vstack(
            [
                mo.callout(mo.md("\n\n".join(facts)), kind="success"),
                mo.accordion(
                    {
                        "Pipeline JSON report": pre_block(mo, json.dumps(report, indent=2, ensure_ascii=False)),
                        "Standard output": pre_block(mo, preflight_result["stdout"]),
                        "Standard error": pre_block(mo, preflight_result["stderr"]),
                    }
                ),
            ]
        )
    else:
        preflight_display = mo.vstack(
            [
                mo.callout(
                    "Pipeline preflight failed. No training run was started by the dashboard.",
                    kind="danger",
                ),
                mo.accordion(
                    {
                        "Standard error": pre_block(mo, preflight_result["stderr"]),
                        "Standard output": pre_block(mo, preflight_result["stdout"]),
                    }
                ),
            ]
        )
    preflight_display


@app.cell
def _(NEW_CONFIG, action_button, local_report, mo, selected_name):
    default_save_name = "examples/new-config.yaml" if selected_name == NEW_CONFIG else selected_name
    save_name = mo.ui.text(
        value=default_save_name,
        label="Save path inside configurations/",
        full_width=True,
    )
    save_button = action_button(mo, "Save YAML", disabled=bool(local_report.get("errors")))
    delete_button = action_button(mo, "Delete selected file")
    mo.vstack(
        [
            mo.md(
                "## Save and file management\n\n"
                "Saving is enabled only when the merged document passes the tracked "
                "schema. Paths are constrained to the configurations/ tree."
            ),
            mo.hstack([save_name, save_button, delete_button], align="end", gap=1),
        ]
    )
    return delete_button, save_button, save_name


@app.cell
def _(
    CONFIG_ROOT,
    NEW_CONFIG,
    delete_button,
    display_path,
    local_report,
    mo,
    payload_editor,
    Path,
    safe_config_path,
    save_button,
    save_name,
    selected_name,
    selected_path,
):
    action_message = None
    if save_button.value:
        target_name = str(save_name.value or "").strip()
        if Path(target_name).suffix == "":
            target_name += ".yaml"
        target = safe_config_path(target_name)
        if target is None:
            action_message = mo.callout(
                "Enter a relative .yaml or .yml path inside configurations/.",
                kind="danger",
            )
        elif local_report["errors"]:
            action_message = mo.callout(
                "The YAML was not saved because local validation has errors.",
                kind="danger",
            )
        else:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                text = str(payload_editor.value)
                target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
                action_message = mo.callout(
                    f"Saved {display_path(target)}. Press Refresh configuration files to list it.",
                    kind="success",
                )
            except OSError as exc:
                action_message = mo.callout(f"Could not save configuration: {exc}", kind="danger")

    if delete_button.value:
        if selected_name == NEW_CONFIG or selected_path is None:
            action_message = mo.callout(
                "Select an existing configuration file before deleting.",
                kind="danger",
            )
        elif not selected_path.is_file():
            action_message = mo.callout("The selected file no longer exists.", kind="danger")
        else:
            try:
                selected_path.unlink()
                action_message = mo.callout(
                    f"Deleted {display_path(selected_path)}. Press Refresh configuration files to update the list.",
                    kind="warn",
                )
            except OSError as exc:
                action_message = mo.callout(f"Could not delete configuration: {exc}", kind="danger")

    action_message or mo.md("Ready to save a validated YAML payload.")
    return action_message


if __name__ == "__main__":
    app.run()
