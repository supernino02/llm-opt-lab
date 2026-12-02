"""Integration-level JSON Schemas for the two public YAML configuration surfaces."""

from __future__ import annotations

from typing import Any


_STRATEGY_DESCRIPTIONS = {
    "eggroll": (
        "EGGROLL Equation (6): raw-fitness updates from independent low-rank "
        "Gaussian factors, normalized by sqrt(rank). Uses whole-tensor execution."
    ),
    "adamezo": (
        "AdaMeZO Algorithm 3: SGD warm-up followed by chunkwise reconstruction "
        "of truncated Adam moments from seeds and scalar projections. One mirrored pair."
    ),
    "helene": (
        "HELENE Algorithms 1–2: annealed momentum, per-example A-GNB curvature, "
        "and layerwise Hessian floors. Requires one mirrored pair and per-example rewards."
    ),
    "lozo": (
        "Low-rank Gaussian central differences with lazy right-factor refresh and "
        "1/r matrix updates. Requires one mirrored pair and complete-row chunks."
    ),
    "hizoo": (
        "HiZOO Algorithm 1 with an uncentered diagonal Hessian estimate. Requires "
        "mirrored_with_anchor and population_size 3; model updates use the new Hessian."
    ),
    "hizoo_centered": (
        "HiZOO with Equation (4)'s centered u^2-1 Hessian estimator. Requires "
        "mirrored_with_anchor and population_size 3; model updates use the new Hessian."
    ),
    "s-hizoo": (
        "s-HiZOO with scalar Hessian adaptation. Requires "
        "mirrored_with_anchor and population_size 3; model updates use the new Hessian."
    ),
    "p-hizoo": "p-HiZOO permutes the updated curvature diagonal within each execution block.",
    "p-snes": "p-SNES permutes rank utilities for the scale update only.",
    "n-lozo": "n-LOZO matches the mean perturbation variance and mean update scale at every factor refresh.",
    "loren": (
        "Mirror the released LOREN optimizer: flattened layer curvature, sequential "
        "candidate updates, matrix-only heavyball momentum and decoupled weight decay."
    ),
    "loren_decoupled": (
        "Use layer-based LOREN with Appendix C's primed model and covariance "
        "learning rates; exploration is unchanged and no heavyball momentum is used."
    ),
    "es_isotropic": (
        "Use z-scored rewards with a fixed scalar exploration sigma and explicit "
        "sigma scaling of committed model updates."
    ),
    "greedy": (
        "Adopt the highest-reward population member with weight 1 only when its "
        "reward strictly exceeds the persisted best_reward; otherwise keep the model."
    ),
    "snes": (
        "Use rank-shaped utilities and a multiplicative per-parameter sigma update."
    ),
    "snes_linear": (
        "Use rank-shaped utilities and a linearized additive per-parameter sigma update."
    ),
    "z-snes": (
        "z-SNES uses population-normalized z-score utilities and a multiplicative "
        "per-parameter sigma update. Zero sigma_update_rate matches es_isotropic."
    ),
    "snes_linear_zscore": (
        "Use population-normalized z-score utilities and a linearized additive "
        "per-parameter sigma update. Zero sigma_update_rate matches es_isotropic."
    ),
    "snes_permuted_zscore": (
        "Use z-score utilities for the mean update and permute them for "
        "multiplicative sigma adaptation. Zero sigma_update_rate matches es_isotropic."
    ),
    "es_yulu": (
        "Use z-scored rewards with a fixed scalar exploration sigma and a direct "
        "learning rate; committed updates have no additional sigma scaling."
    ),
}

_STRATEGY_SETTING_DESCRIPTIONS = {
    "annealing_steps": "Positive integer T in HELENE alpha_t = beta1 + (1-beta1)*exp(-t/T), with t starting at 1.",
    "hessian_interval": "Positive integer number of updates between HELENE A-GNB refreshes, starting at the first step.",
    "clipping_radius": "Positive R defining HELENE layer floors lambda_i = R/(2*sqrt(layer parameter count)).",
    "hessian_scale": "HELENE gamma multiplying the floored Hessian in the denominator.",
    "denominator_epsilon": "Positive additive epsilon in HELENE's update denominator.",
    "hessian_smoothing": (
        "Constant Hessian EMA coefficient alpha in (0, 1]; the model step uses "
        "the updated positive diagonal. No clipping or damping is added."
    ),
    "rank": "Positive integer factor width of each low-rank Gaussian matrix direction.",
    "sampling_interval": "Positive integer number of LOZO updates between right-factor refreshes.",
    "learning_rate_decay": (
        "Per-update learning-rate multiplier in (0, 1]; 1 disables decay. "
        "Update t (zero-based) uses learning_rate * learning_rate_decay**t."
    ),
    "minimum_sigma": (
        "Lower bound for SNES sigma at initialization and after updates; "
        "the state dtype's smallest normal value also applies."
    ),
    "maximum_sigma": (
        "Upper bound for SNES sigma at initialization and after updates, "
        "limited to the state dtype's largest finite value."
    ),
    "learning_rate": (
        "Multiplier applied to the reward-weighted evolution direction; perturbation "
        "sigma is applied separately when the update is committed to the model."
    ),
    "sigma": (
        "Initial perturbation standard deviation used for candidate realization "
        "and committed model updates."
    ),
    "sigma_update_rate": (
        "Step size used to adapt each per-parameter perturbation scale."
    ),
}


def _generation_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve generation through the public tree for either pipeline."""
    evaluation_name = schema["properties"]["evaluation"]["$ref"].rsplit("/", 1)[-1]
    evaluation = schema["$defs"][evaluation_name]
    generation_name = evaluation["properties"]["generation"]["$ref"].rsplit("/", 1)[-1]
    return schema["$defs"][generation_name]


def _base_schema(model: type) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    generation = _generation_schema(schema)
    fields = generation["properties"]
    generation["allOf"] = [{
        "if": {
            "properties": {
                "num_rollouts": {"minimum": 2, "description": fields["num_rollouts"]["description"]},
            },
            "required": ["num_rollouts"],
        },
        "then": {
            "properties": {
                "temperature": {"exclusiveMinimum": 0, "description": fields["temperature"]["description"]},
            },
        },
    }]
    return schema


def zo_config_schema() -> dict[str, Any]:
    """Describe selected strategy settings and compatible inactive branches."""
    from src.pipelines.zeroth_order.catalog import load_evolution_strategies
    from src.pipelines.zeroth_order.config import ZOExperimentSpec

    strategies = load_evolution_strategies()
    schema = _base_schema(ZOExperimentSpec)
    algorithm = schema["$defs"]["ZOAlgorithmConfig"]
    algorithm["properties"]["name"].update({
        "enum": sorted(strategies),
        "description": "Registered evolution strategy selected for this run.",
    })
    strategy_properties = {}
    for name, strategy_type in sorted(strategies.items()):
        properties = {}
        required = []
        for setting, default in strategy_type.setting_defaults.items():
            entry: dict[str, Any] = {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": _STRATEGY_SETTING_DESCRIPTIONS.get(
                    setting,
                    f"Value of the {setting} setting for this evolution strategy.",
                ),
            }
            if name == "es_isotropic" and setting == "learning_rate":
                entry["description"] = (
                    "Alpha multiplying the mean z-scored reward-weighted noise "
                    "direction multiplied by sigma; effective coefficient is alpha*sigma."
                )
            elif name == "es_isotropic" and setting == "sigma":
                entry["description"] = (
                    "Fixed exploration standard deviation used to realize candidates; "
                    "committed model updates are multiplied by this value."
                )
            elif name == "es_yulu" and setting == "learning_rate":
                entry["description"] = (
                    "Direct alpha multiplying the mean z-scored reward-weighted "
                    "noise direction; no sigma or inverse-sigma factor is applied."
                )
            elif name == "eggroll" and setting == "learning_rate":
                entry["description"] = (
                    "Equation (6) alpha multiplying the mean raw-fitness-weighted "
                    "direction; no sigma or inverse-sigma factor is applied."
                )
            elif name in {"es_yulu", "eggroll"} and setting == "sigma":
                entry["description"] = (
                    "Fixed exploration standard deviation used to realize candidates; "
                    "not an explicit multiplier of committed model updates."
                )
            elif name == "adamezo":
                entry["description"] = {
                    "sigma": "Gaussian perturbation radius mu; central differences divide by 2*mu.",
                    "learning_rate": "Step size eta for warm-up SGD and adaptive updates.",
                    "horizon": "Positive integer h: number of recent seed/projection pairs retained.",
                    "warmup_steps": "Number of initial SGD steps T_w; must be at least horizon-1. Adapter default, not specified numerically by the paper.",
                    "beta1": "Decay base for the truncated first-moment sum, without an implicit (1-beta1) factor.",
                    "beta2": "Decay base for the truncated second-moment sum, without an implicit (1-beta2) factor.",
                    "cancel_factor": "Positive beta_v multiplying the adaptive step. The paper gives no numeric value; adapter default is 1.",
                    "denominator_epsilon": "Positive epsilon inside sqrt(v+epsilon). The paper gives no numeric value; adapter default is 1e-8.",
                }.get(setting, entry["description"])
            elif name in {"loren", "loren_decoupled"}:
                descriptions = {
                    "sigma": (
                        "Smoothing epsilon multiplying the learned inverse-square-root "
                        "curvature factor for candidate exploration."
                    ),
                    "damping": (
                        "Positive rho in each layer row's precision rho*I + a*a.T."
                    ),
                    "initialization_seed": (
                        "Positive 32-bit integer seed for deterministic Gaussian "
                        "curvature-factor initialization."
                    ),
                    "learning_rate": (
                        "Appendix C's primed model rate eta'; the inherited natural "
                        "mean update is multiplied by eta'*sqrt(damping)."
                        if name == "loren_decoupled" else
                        "Algorithm 1's unprimed model rate eta; the RLOO mean update "
                        "uses eta/epsilon times the learned curvature factor."
                    ),
                    "sigma_update_rate": (
                        "Appendix C's primed covariance rate nu'; the inherited "
                        "factor score is multiplied by nu'*sqrt(damping)."
                        if name == "loren_decoupled" else
                        "Algorithm 1's unprimed covariance rate nu multiplying "
                        "the RLOO likelihood-score update of the curvature vector."
                    ),
                }
                entry["description"] = descriptions.get(setting, entry["description"])
                if name == "loren":
                    entry["description"] = {
                        "sigma": "Author zero_order_eps; exploration omits the outer 1/sqrt(damping).",
                        "damping": "Author damping in the repeated, flattened layer factor.",
                        "learning_rate": "Author model SGD learning rate, applied after each candidate.",
                        "sigma_update_rate": "Author lr_cov, applied after each candidate, including epsilon squared.",
                        "beta1": "Author heavyball coefficient for matrix parameters only, applied per candidate.",
                        "weight_decay": "Author decoupled weight decay for both model and factor, applied per candidate.",
                    }.get(setting, entry["description"])
            if default is None:
                required.append(setting)
            else:
                entry["default"] = float(default)
            if setting in {"learning_rate_decay", "hessian_smoothing", "anisotropy_smoothing"}:
                entry["maximum"] = 1.0
            if name == "hizoo_rescaled_permuted" and setting == "permutation_seed":
                entry.pop("exclusiveMinimum")
                entry.update(type="integer", minimum=0, maximum=2**32 - 1)
            if setting == "rank" or (name == "lozo" and setting in {"sampling_interval", "initialization_seed"}):
                entry["type"] = "integer"
                if setting == "initialization_seed":
                    entry["maximum"] = 2**32 - 1
            if name in {"helene", "adamezo"} and setting in {"beta1", "beta2"}:
                entry.pop("exclusiveMinimum")
                entry.update(minimum=0., exclusiveMaximum=1.)
            if name == "loren" and setting in {"beta1", "weight_decay"}:
                entry.pop("exclusiveMinimum")
                entry["minimum"] = 0.
                if setting == "beta1":
                    entry["exclusiveMaximum"] = 1.
            if name in {"z-snes", "snes_linear_zscore", "snes_permuted_zscore"} and setting == "sigma_update_rate":
                entry.pop("exclusiveMinimum")
                entry["minimum"] = 0.
                entry["description"] = (
                    "Nonnegative sigma adaptation rate; 0 freezes the configured sigma "
                    "without clipping and gives the es_isotropic mean update."
                )
            if name == "helene" and setting in {"annealing_steps", "hessian_interval"}:
                entry["type"] = "integer"
            if name == "adamezo" and setting in {"horizon", "warmup_steps"}:
                entry["type"] = "integer"
                if setting == "warmup_steps":
                    entry.pop("exclusiveMinimum")
                    entry["minimum"] = 0
            properties[setting] = entry
        strategy_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
            "description": _STRATEGY_DESCRIPTIONS.get(
                name,
                f"Settings for the registered {name} evolution strategy.",
            ),
        }
        if required:
            strategy_schema["required"] = required
        strategy_properties[name] = strategy_schema
    algorithm["properties"]["configs"] = {
        "type": "object",
        "description": (
            "Settings keyed by registered strategy name. Only algorithm.name is "
            "active, and saved run YAML omits the inactive blocks."
        ),
        "properties": strategy_properties,
        "additionalProperties": False,
    }
    algorithm["properties"]["sampling"]["description"] = (
        "Population pairing and optional fixed-subspace settings."
    )
    algorithm["allOf"] = [
        {
            "if": {
                "properties": {
                    "name": {
                        "const": name,
                        "description": (
                            "Registered evolution strategy selected for this run."
                        ),
                    },
                },
                "required": ["name"],
            },
            "then": {
                "properties": {
                    "configs": {
                        "required": [name],
                        "description": (
                            "Settings keyed by registered strategy name; the selected "
                            "strategy block is required."
                        ),
                    },
                },
            },
        }
        for name in sorted(strategies)
    ]
    return schema


def fo_config_schema() -> dict[str, Any]:
    from src.pipelines.first_order.config import FOExperimentSpec

    schema = _base_schema(FOExperimentSpec)
    algorithm = schema["$defs"]["FOAlgorithmConfig"]
    algorithm["properties"]["name"]["description"] = (
        "Registered first-order algorithm selected for this run."
    )
    schema["$defs"]["FOAlgorithmConfigs"]["description"] = (
        "Algorithm-specific settings. Only algorithm.name is active, and saved run "
        "YAML omits the inactive block."
    )
    generation = _generation_schema(schema)["properties"]
    schema["allOf"] = [{
        "if": {
            "properties": {
                "algorithm": {
                    "description": "First-order algorithm selected for this run.",
                    "properties": {
                        "name": {"const": "grpo", "description": algorithm["properties"]["name"]["description"]},
                    },
                    "required": ["name"],
                },
            },
            "required": ["algorithm"],
        },
        "then": {
            "properties": {
                "evaluation": {
                    "description": "Reward scorers and response generation settings.",
                    "properties": {
                        "generation": {
                            "description": "Response generation settings; GRPO needs a sampled group.",
                            "properties": {
                                "num_rollouts": {"minimum": 2, "description": generation["num_rollouts"]["description"]},
                                "temperature": {"exclusiveMinimum": 0, "description": generation["temperature"]["description"]},
                            },
                        },
                    },
                },
            },
        },
    }]
    return schema


def configuration_schemas() -> dict[str, dict[str, Any]]:
    return {"zo": zo_config_schema(), "fo": fo_config_schema()}
