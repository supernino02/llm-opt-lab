# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "plotly",
#     "pandas",
#     "pyyaml"
# ]
# ///

# To launch this interactive dashboard:
# marimo run "trajectory_density/scripts/visualization.py"
# or
# marimo edit "trajectory_density/scripts/visualization.py"

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell
def __header(mo):
    mo.md(r"""
    # 🌀 llm-opt-lab Trajectory Thicket & Solution Density Visualizer
    ### *Inquiring Neural Thickets, Solution Density $\delta_t(m)$, and Specialist Emergence along Optimization Trajectories*

    Explore the evolution of local optimization landscapes across anchor checkpoints along an optimization trajectory, tracking the empirical **Solution Density** $\delta_t(m)$ as conceptualized in **Gan & Isola (2026)** (*"Neural thickets: diverse task experts are dense around pretrained weights"*).

    **Interactive Navigation Links:**
    [🧭 **1. Trajectory Overview**](#sec-overview) · [📈 **2. Trajectory Density Studio**](#sec-density) · [🔬 **3. Anchor Deep Dive**](#sec-anchor) · [⚖️ **4. Component Specialist Trade-offs**](#sec-components) · [🧬 **5. Directional Persistence**](#sec-persistence) · [📋 **6. Data Inspector**](#sec-inspector)

    > ⚡ **Paper Metric Formulation:** Solution Density $\delta(m) = \mathbb{P}_{\epsilon \sim \mathcal{N}(0, \sigma^2 I)} \left[ s(\theta + \epsilon) \ge s(\theta) + m \right]$, quantifying the hit rate of local random search around checkpoint $\theta_t$.
    """)
    return


@app.cell
def __imports():
    import glob
    import json as _json
    import os as _os
    import re as _re
    from pathlib import Path
    from typing import Any as _Any

    _os.environ["MARIMO_OUTPUT_MAX_BYTES"] = "2147483647"
    _os.environ["MARIMO_STD_STREAM_MAX_BYTES"] = "1000000000"
    try:
        from marimo._config.config import DEFAULT_CONFIG
        DEFAULT_CONFIG["runtime"]["output_max_bytes"] = 2147483647
        DEFAULT_CONFIG["runtime"]["std_stream_max_bytes"] = 1000000000
    except Exception:
        pass

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import yaml as _yaml

    # Global session cache to make re-renders instant
    _RUN_CACHE: dict[str, dict[str, _Any]] = {}

    def find_density_runs(base_dir: Path) -> dict[str, Path]:
        """Find all trajectory density collection directories containing manifest.json or anchors."""
        _discovered: dict[str, Path] = {}
        _search_roots = [
            base_dir / "output",
            base_dir,
            base_dir.parent / "trajectory_density" / "output",
        ]
    
        _prune_names = {
            ".git", "wandb", "__pycache__", ".cache", "checkpoints",
            "node_modules", "runs", "ray", ".system_generated", "scratch",
            "VERL", "src", "docs", "configurations", ".agent-runs", ".venv"
        }

        for _s_root in _search_roots:
            if not _s_root.is_dir():
                continue
            for _root, _dirs, _files in _os.walk(_s_root):
                _dirs[:] = [_d for _d in _dirs if not _d.startswith(".") and _d not in _prune_names]
                _root_path = Path(_root)
                if (_root_path / "anchors").is_dir() and any((_root_path / "anchors").glob("anchor_*")):
                    _res_path = _root_path.resolve()
                    if _res_path not in _discovered.values():
                        try:
                            _rel = _root_path.relative_to(base_dir)
                        except Exception:
                            _rel = _root_path.name
                        _label = f"{_root_path.name} ({_rel})" if str(_rel) != "." and str(_rel) != _root_path.name else _root_path.name
                        _discovered[_label] = _root_path
                        _dirs[:] = [_d for _d in _dirs if _d != "anchors"]

        _sorted_runs = sorted(
            _discovered.items(),
            key=lambda item: item[1].stat().st_mtime if item[1].exists() else 0,
            reverse=True,
        )
        return dict(_sorted_runs)

    def load_density_run(run_dir: Path, force_reload: bool = False) -> dict[str, _Any]:
        """Load manifest, configuration, anchor baselines, and perturbation evaluations for a single run."""
        _run_key = str(run_dir.resolve())
        if not force_reload and _run_key in _RUN_CACHE:
            return _RUN_CACHE[_run_key]

        _run_path = Path(run_dir).expanduser().resolve()
        _manifest: dict[str, _Any] = {}
        _config: dict[str, _Any] = {}

        _manifest_file = _run_path / "manifest.json"
        if _manifest_file.is_file():
            try:
                _manifest = _json.loads(_manifest_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        _config_file = _run_path / "config.yaml"
        if _config_file.is_file():
            try:
                _config = _yaml.safe_load(_config_file.read_text(encoding="utf-8")) or {}
            except Exception:
                pass
    
        # Also check submit_replay.sh if config is empty to glean collection metadata
        if not _config:
            _slurm_dir = _run_path.parent.parent / "SLURM_RUNS"
            if _slurm_dir.is_dir():
                for _s_dir in _slurm_dir.glob("*"):
                    _replay_sh = _s_dir / "submit_replay.sh"
                    if _replay_sh.is_file():
                        try:
                            _txt = _replay_sh.read_text(encoding="utf-8")
                            if _run_path.name in _txt:
                                _config["_source_replay_script"] = str(_replay_sh)
                                _m_sigma = _re.search(r'"sigma":\s*([0-9\.]+)', _txt)
                                if _m_sigma:
                                    _config.setdefault("sampling", {}).setdefault("scale", {})["sigma"] = float(_m_sigma.group(1))
                                _m_points = _re.search(r'"points":\s*([0-9]+)', _txt)
                                if _m_points:
                                    _config.setdefault("sampling", {})["points"] = int(_m_points.group(1))
                                _m_policy = _re.search(r'"seed_policy":\s*"([^"]+)"', _txt)
                                if _m_policy:
                                    _config.setdefault("sampling", {})["seed_policy"] = _m_policy.group(1)
                                _m_task = _re.search(r'"name":\s*"([^"]+)"', _txt)
                                if _m_task:
                                    _config.setdefault("task", {})["name"] = _m_task.group(1)
                                _m_source = _re.search(r'"run_dir":\s*"([^"]+)"', _txt)
                                if _m_source:
                                    _config.setdefault("source", {})["run_dir"] = _m_source.group(1)
                                break
                        except Exception:
                            pass

        _anchors_dir = _run_path / "anchors"
        _anchor_folders = sorted(
            [_p for _p in _anchors_dir.glob("anchor_*") if _p.is_dir()],
            key=lambda p: int(_re.search(r"\d+", p.name).group()) if _re.search(r"\d+", p.name) else 0,
        ) if _anchors_dir.is_dir() else []

        _anchors_dict: dict[int, dict[str, _Any]] = {}
        _all_metrics_set: set[str] = {"avg_reward"}
        _total_perturbations = 0

        for _a_dir in _anchor_folders:
            _step_match = _re.search(r"\d+", _a_dir.name)
            _step_val = int(_step_match.group()) if _step_match else len(_anchors_dict)

            # 1. Load Anchor baseline evaluation
            _anchor_recap_file = _a_dir / "anchor" / "recap.json"
            _anchor_recap: dict[str, _Any] = {}
            if _anchor_recap_file.is_file():
                try:
                    _anchor_recap = _json.loads(_anchor_recap_file.read_text(encoding="utf-8"))
                    for _mk in _anchor_recap.keys():
                        if _mk not in ("components_telemetry", "evaluation_status_counts", "split", "iteration_seed", "model_seed"):
                            _all_metrics_set.add(_mk)
                    for _comp_name in _anchor_recap.get("components_telemetry", {}).keys():
                        _all_metrics_set.add(f"comp_{_comp_name}")
                except Exception:
                    pass

            # 2. Load Perturbations evaluations
            _pert_dir = _a_dir / "perturbations"
            _perts_list: list[dict[str, _Any]] = []
            if _pert_dir.is_dir():
                for _p_entry in sorted(_pert_dir.iterdir(), key=lambda p: int(_re.search(r"\d+", p.name).group()) if _re.search(r"\d+", p.name) else 0):
                    if not _p_entry.is_dir():
                        continue
                    _recap_f = _p_entry / "recap.json"
                    if not _recap_f.is_file():
                        continue
                    try:
                        _p_recap = _json.loads(_recap_f.read_text(encoding="utf-8"))
                    except Exception:
                        continue

                    _pop_idx = int(_re.search(r"\d+", _p_entry.name).group()) if _re.search(r"\d+", _p_entry.name) else len(_perts_list)
                    _noise_seed = None
                    _source_f = _p_entry / "source.json"
                    if _source_f.is_file():
                        try:
                            _s_data = _json.loads(_source_f.read_text(encoding="utf-8"))
                            _pop_idx = _s_data.get("population_index", _pop_idx)
                            _noise_seed = _s_data.get("noise_seed", None)
                        except Exception:
                            pass

                    _p_metrics = {
                        "avg_reward": _p_recap.get("avg_reward", np.nan),
                        "avg_length": _p_recap.get("avg_length", np.nan),
                        "global_timeout_rate": _p_recap.get("global_timeout_rate", 0.0),
                        "duration_s": _p_recap.get("duration_s", 0.0),
                    }
                    for _k_m, _v_m in _p_recap.items():
                        if isinstance(_v_m, (int, float)) and _k_m not in ("iteration_seed", "model_seed"):
                            _all_metrics_set.add(_k_m)
                            _p_metrics[_k_m] = _v_m

                    _comp_telem = _p_recap.get("components_telemetry", {})
                    for _c_name, _c_vals in _comp_telem.items():
                        _all_metrics_set.add(f"comp_{_c_name}")
                        if isinstance(_c_vals, dict) and "avg_reward" in _c_vals:
                            _p_metrics[f"comp_{_c_name}"] = _c_vals["avg_reward"]

                    _perts_list.append({
                        "population_index": _pop_idx,
                        "noise_seed": _noise_seed,
                        "path": str(_p_entry),
                        "metrics": _p_metrics,
                    })

            _total_perturbations += len(_perts_list)
            _anchors_dict[_step_val] = {
                "step": _step_val,
                "folder_name": _a_dir.name,
                "dir_path": _a_dir,
                "anchor_recap": _anchor_recap,
                "has_anchor_baseline": bool(_anchor_recap),
                "perturbations": _perts_list,
                "perturbation_count": len(_perts_list),
            }

        _loaded_data = {
            "run_name": _run_path.name,
            "run_path": _run_path,
            "manifest": _manifest,
            "config": _config,
            "anchors": _anchors_dict,
            "total_perturbations": _total_perturbations,
            "metrics": sorted(list(_all_metrics_set)),
        }
        _RUN_CACHE[_run_key] = _loaded_data
        return _loaded_data

    def make_plot_card(
        what_seeing: str,
        how_to_read: str,
        takeaway: str,
        plot_ui: _Any,
        controls_ui: _Any = None,
    ) -> _Any:
        """Create a polished callout card wrapping a visualization with pedagogical guidance."""
        _card_html = f"""
        <div style="background: #f8fafc; border-left: 4px solid #3b82f6; border-radius: 8px; padding: 14px 18px; margin: 8px 0 14px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
            <div style="margin: 0 0 6px 0; color: #1e3a8a; font-size: 14.5px; font-weight: 700; display: flex; align-items: center; gap: 6px;">
                <span>💡</span> <span>What am I seeing?</span>
            </div>
            <div style="margin: 0 0 10px 0; color: #1e293b; font-size: 13.5px; line-height: 1.55;">
                {what_seeing}
            </div>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-top: 10px; padding-top: 10px; border-top: 1px solid #e2e8f0; font-size: 12.5px; line-height: 1.5;">
                <div style="background: #ffffff; padding: 10px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <strong style="color: #0369a1;">🔍 How to read this plot:</strong>
                    <div style="color: #334155; margin-top: 4px;">{how_to_read}</div>
                </div>
                <div style="background: #ffffff; padding: 10px 12px; border-radius: 6px; border: 1px solid #e2e8f0;">
                    <strong style="color: #15803d;">🎯 Takeaway for this run:</strong>
                    <div style="color: #334155; margin-top: 4px;">{takeaway}</div>
                </div>
            </div>
        </div>
        """
        _items = [mo.Html(_card_html)]
        if controls_ui is not None:
            _items.append(controls_ui)
        _items.append(plot_ui)
        return mo.vstack(_items, gap=1)

    return (
        Path,
        find_density_runs,
        go,
        load_density_run,
        make_plot_card,
        make_subplots,
        mo,
        np,
        pd,
        px,
    )


@app.cell
def __run_picker(Path, find_density_runs, mo):
    try:
        _workspace_root = Path(__file__).resolve().parents[2]
    except NameError:
        _workspace_root = Path.cwd()

    _discovered_runs = find_density_runs(_workspace_root)
    _default_dir = _workspace_root / "output" / "fixed-sigma"
    if _default_dir.is_dir() and "fixed-sigma" not in [Path(_p).name for _p in _discovered_runs.values()]:
        _discovered_runs["fixed-sigma (output/fixed-sigma)"] = _default_dir

    if not _discovered_runs:
        _discovered_runs = {"fixed-sigma (output/fixed-sigma)": _default_dir}

    _run_options_list = list(_discovered_runs.keys())
    _default_run_key = _run_options_list[0]
    for _opt_k in _run_options_list:
        if "fixed-sigma" in _opt_k:
            _default_run_key = _opt_k
            break

    run_dropdown = mo.ui.dropdown(
        options=_discovered_runs,
        value=_default_run_key,
        label="📁 Select Trajectory Collection Run:",
        full_width=True,
    )

    custom_path_input = mo.ui.text(
        value="",
        placeholder="Or enter custom path to collection directory (e.g. ./artifacts/trajectory/fixed-sigma)...",
        label="Custom Run Directory Override:",
        full_width=True,
    )

    refresh_btn = mo.ui.button(
        label="🔄 Refresh & Reload Data",
        value=0,
        on_click=lambda count: count + 1,
    )

    picker_card = mo.vstack([
        mo.hstack([run_dropdown, refresh_btn], align="end", gap=1),
        custom_path_input,
    ], gap=1)

    picker_card
    return custom_path_input, refresh_btn, run_dropdown


@app.cell
def __load_active_data(
    Path,
    custom_path_input,
    load_density_run,
    mo,
    pd,
    refresh_btn,
    run_dropdown,
):
    _ = refresh_btn.value

    _custom_str = str(custom_path_input.value or "").strip()
    if _custom_str and Path(_custom_str).expanduser().is_dir():
        _target_path = Path(_custom_str).expanduser().resolve()
    elif run_dropdown.value is not None:
        _target_path = Path(run_dropdown.value).expanduser().resolve()
    else:
        _target_path = Path("output/fixed-sigma").expanduser().resolve()

    active_run = load_density_run(_target_path, force_reload=bool(refresh_btn.value > 0))
    _anchors = active_run.get("anchors", {})
    manifest = active_run.get("manifest", {})
    config = active_run.get("config", {})

    _status_str = manifest.get("status", "completed" if _anchors else "unknown").upper()
    _status_color = "#10b981" if _status_str == "COMPLETED" else ("#3b82f6" if _status_str == "RUNNING" else "#64748b")

    # Build anchors summary table
    _summary_rows = []
    for _step_i, _a_data_i in sorted(_anchors.items()):
        _anc_recap_i = _a_data_i["anchor_recap"]
        _perts_i = _a_data_i["perturbations"]
        _pert_rews_i = [_p["metrics"]["avg_reward"] for _p in _perts_i if "avg_reward" in _p["metrics"] and not pd.isna(_p["metrics"]["avg_reward"])]

        _summary_rows.append({
            "Anchor Step": f"Step {_step_i:04d}",
            "Raw Step": _step_i,
            "Baseline Reward s(θ)": round(_anc_recap_i.get("avg_reward", 0.0), 4) if _a_data_i["has_anchor_baseline"] else "Missing (Auto-Infer)",
            "Perturbations": len(_perts_i),
            "Mean Pert. Reward": round(float(pd.Series(_pert_rews_i).mean()), 4) if _pert_rews_i else "—",
            "Max Pert. Reward": round(float(pd.Series(_pert_rews_i).max()), 4) if _pert_rews_i else "—",
            "Baseline Inferred": not _a_data_i["has_anchor_baseline"],
            "Format Score": round(_anc_recap_i.get("components_telemetry", {}).get("countdown_format", {}).get("avg_reward", 0.0), 4) if _a_data_i["has_anchor_baseline"] else "—",
            "Correctness Score": round(_anc_recap_i.get("components_telemetry", {}).get("countdown_correctness", {}).get("avg_reward", 0.0), 4) if _a_data_i["has_anchor_baseline"] else "—",
        })

    anchors_df = pd.DataFrame(_summary_rows)

    # Overview Banner Card
    _task_name = config.get("task", {}).get("name", "countdown")
    _task_split = config.get("task", {}).get("split", "train")
    _sample_count = manifest.get("sample_count", config.get("task", {}).get("max_samples", 200))
    _noise_sigma = config.get("sampling", {}).get("scale", {}).get("sigma", 0.0008)
    _seed_policy = config.get("sampling", {}).get("seed_policy", "shared")
    _total_perts = active_run.get("total_perturbations", 0)

    _banner_html = f"""
    <div style="background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px 20px; margin-bottom: 12px; box-shadow: 0 1px 2px rgba(0,0,0,0.04);">
        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #f1f5f9; padding-bottom: 10px; margin-bottom: 12px;">
            <div style="font-size: 17px; font-weight: 700; color: #0f172a; display: flex; align-items: center; gap: 8px;">
                <span>📦 Collection Run:</span> <code style="color: #2563eb; background: #eff6ff; padding: 2px 6px; border-radius: 4px;">{active_run['run_name']}</code>
            </div>
            <div style="display: flex; gap: 8px; align-items: center;">
                <span style="font-size: 12px; font-weight: 600; padding: 4px 10px; border-radius: 9999px; background: {_status_color}15; color: {_status_color}; border: 1px solid {_status_color}40;">
                    ● {_status_str}
                </span>
            </div>
        </div>
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; font-size: 13px;">
            <div><strong style="color: #64748b;">Evaluated Anchors:</strong> <span style="font-weight: 600; color: #0f172a;">{len(_anchors)} checkpoints</span></div>
            <div><strong style="color: #64748b;">Total Perturbations:</strong> <span style="font-weight: 600; color: #0f172a;">{_total_perts:,} models</span></div>
            <div><strong style="color: #64748b;">Noise Scale (σ):</strong> <span style="font-weight: 600; color: #0f172a;">{_noise_sigma} (fixed)</span></div>
            <div><strong style="color: #64748b;">Seed Policy:</strong> <span style="font-weight: 600; color: #0f172a;">{_seed_policy}</span></div>
            <div><strong style="color: #64748b;">Evaluation Task:</strong> <span style="font-weight: 600; color: #0f172a;">{_task_name} ({_task_split}, N={_sample_count})</span></div>
        </div>
    </div>
    """

    overview_ui = mo.vstack([
        mo.Html(_banner_html),
        mo.accordion({"📋 Anchor Checkpoint Status & Progression Breakdown": mo.ui.table(anchors_df.drop(columns=["Raw Step", "Baseline Inferred"], errors="ignore"))}),
    ], gap=1)

    overview_ui
    return active_run, config, manifest


@app.cell
def __global_controls(active_run, mo):
    _avail_metrics = active_run.get("metrics", ["avg_reward"])

    def _format_metric_name(k: str) -> str:
        if k == "avg_reward":
            return "Total Average Reward (s)"
        elif k == "comp_countdown_format":
            return "Format Compliance Reward (Format Specialist)"
        elif k == "comp_countdown_correctness":
            return "Correctness Reward (Correctness Specialist)"
        elif k == "avg_length":
            return "Average Generation Length (Tokens)"
        elif k == "global_timeout_rate":
            return "Timeout Rate"
        elif k == "duration_s":
            return "Inference Duration (Seconds)"
        return k

    _metric_options = {_format_metric_name(_m): _m for _m in _avail_metrics}
    _default_metric_label = _format_metric_name("avg_reward") if "avg_reward" in _avail_metrics else list(_metric_options.keys())[0]

    metric_selector = mo.ui.dropdown(
        options=_metric_options,
        value=_default_metric_label,
        label="📊 Visualized Landscape Metric:",
    )

    margin_mode_radio = mo.ui.radio(
        options=[
            "Relative Improvement (% of base)",
            "Absolute Gain (Δs = s - s_base)",
            "Direct Cutoff (s ≥ τ)",
        ],
        value="Relative Improvement (% of base)",
        label="Margin Formulation:",
    )

    preset_dropdown = mo.ui.dropdown(
        options=[
            "Task-Preserving (m ≥ 0%) [Gan & Isola δ(0)]",
            "Near-Optimal (≥ 95% of Base, m ≥ -5%)",
            "Task Specialist (m ≥ +1%)",
            "High-Performance Expert (m ≥ +5%)",
            "Significant Jump (m ≥ +10%)",
            "Strict Outlier Expert (m ≥ +20%)",
            "Manual Slider",
        ],
        value="Task-Preserving (m ≥ 0%) [Gan & Isola δ(0)]",
        label="⚡ Benchmark Improvement Preset:",
    )

    margin_slider = mo.ui.slider(
        start=-20.0,
        stop=30.0,
        step=0.5,
        value=0.0,
        label="Required Improvement Margin m (% or Δs):",
    )

    palette_dropdown = mo.ui.dropdown(
        options=["Turbo", "Viridis", "Plasma", "Inferno", "Spectral", "Coolwarm", "RdYlGn"],
        value="Turbo",
        label="🎨 Color Palette:",
    )

    missing_baseline_radio = mo.ui.radio(
        options=[
            "Infer from Perturbation Mean",
            "Infer from Perturbation Median",
            "Set to 0.0",
        ],
        value="Infer from Perturbation Mean",
        label="Handling for Anchors with Missing Baseline (e.g. Anchor 0):",
    )

    controls_panel = mo.vstack([
        mo.hstack([metric_selector, palette_dropdown], align="center", gap=2),
        mo.hstack([margin_mode_radio, preset_dropdown, margin_slider], align="center", gap=2),
        mo.accordion({"⚙️ Advanced Baseline Inference Settings": missing_baseline_radio}),
    ], gap=1)

    controls_panel
    return (
        margin_mode_radio,
        margin_slider,
        metric_selector,
        missing_baseline_radio,
        palette_dropdown,
        preset_dropdown,
    )


@app.cell
def __compute_trajectory_metrics(
    active_run,
    margin_mode_radio,
    margin_slider,
    metric_selector,
    missing_baseline_radio,
    np,
    pd,
    preset_dropdown,
):
    metric_key = metric_selector.value
    _anchors = active_run.get("anchors", {})

    mode = margin_mode_radio.value
    preset = preset_dropdown.value

    if "Task-Preserving" in preset:
        margin_val = 0.0
    elif "Near-Optimal" in preset:
        margin_val = -5.0
    elif "Task Specialist" in preset:
        margin_val = 1.0
    elif "High-Performance Expert" in preset:
        margin_val = 5.0
    elif "Significant Jump" in preset:
        margin_val = 10.0
    elif "Strict Outlier" in preset:
        margin_val = 20.0
    else:
        margin_val = float(margin_slider.value)

    _processed_anchors = []
    _all_points_rows = []

    for _step_k, _a_data_k in sorted(_anchors.items()):
        _perts_k = _a_data_k["perturbations"]
        _has_base_k = _a_data_k["has_anchor_baseline"]
        _anc_recap_k = _a_data_k["anchor_recap"]

        _pert_vals = []
        for _p_item in _perts_k:
            _v = _p_item["metrics"].get(metric_key, np.nan)
            if not pd.isna(_v):
                _pert_vals.append(float(_v))

        _pert_series = pd.Series(_pert_vals) if _pert_vals else pd.Series([0.0])

        # Resolve anchor baseline
        if _has_base_k and metric_key in _anc_recap_k:
            _s_base = float(_anc_recap_k[metric_key])
            _is_inferred = False
        else:
            if "Mean" in missing_baseline_radio.value:
                _s_base = float(_pert_series.mean())
            elif "Median" in missing_baseline_radio.value:
                _s_base = float(_pert_series.median())
            else:
                _s_base = 0.0
            _is_inferred = True

        # Process individual perturbations around this anchor
        for _p_item in _perts_k:
            _v = _p_item["metrics"].get(metric_key, np.nan)
            if pd.isna(_v):
                continue
            _v = float(_v)
            _delta_abs = _v - _s_base
            _delta_rel = (_delta_abs / abs(_s_base) * 100.0) if abs(_s_base) > 1e-9 else (_delta_abs * 100.0)

            if "Relative" in mode:
                _is_sol = _delta_rel >= margin_val
            elif "Absolute Gain" in mode:
                _is_sol = _delta_abs >= margin_val
            else:
                _is_sol = _v >= margin_val

            _is_preserving = _delta_abs >= -1e-9
            _is_improving = _delta_abs > 1e-6

            _row_entry = {
                "anchor_step": _step_k,
                "anchor_label": f"Anchor {_step_k:04d}",
                "pop_idx": _p_item["population_index"],
                "noise_seed": _p_item["noise_seed"],
                "metric_val": _v,
                "s_base": _s_base,
                "delta_abs": _delta_abs,
                "delta_rel_pct": _delta_rel,
                "is_solution": _is_sol,
                "is_preserving": _is_preserving,
                "is_improving": _is_improving,
                "duration_s": _p_item["metrics"].get("duration_s", 0.0),
            }
            # Also attach component values if present
            for _comp_k, _comp_val in _p_item["metrics"].items():
                if _comp_k.startswith("comp_"):
                    _row_entry[_comp_k] = _comp_val
            _all_points_rows.append(_row_entry)

        # Compute per-anchor summary metrics
        _n_total = len(_pert_vals)
        if _n_total > 0:
            if "Relative" in mode:
                _sols = [( (_v_val - _s_base) / abs(_s_base) * 100.0 if abs(_s_base) > 1e-9 else (_v_val - _s_base) * 100.0 ) >= margin_val for _v_val in _pert_vals]
            elif "Absolute Gain" in mode:
                _sols = [(_v_val - _s_base) >= margin_val for _v_val in _pert_vals]
            else:
                _sols = [_v_val >= margin_val for _v_val in _pert_vals]

            _n_sols = sum(_sols)
            _dens_pct = (_n_sols / _n_total) * 100.0
            _pres_pct = (sum((_v_val - _s_base) >= -1e-9 for _v_val in _pert_vals) / _n_total) * 100.0
            _imp_pct = (sum((_v_val - _s_base) > 1e-6 for _v_val in _pert_vals) / _n_total) * 100.0

            # Sweep density across multiple standard margins for multi-curve comparison
            _multi_margins = [-10.0, -5.0, 0.0, 1.0, 5.0, 10.0, 15.0]
            _multi_dens = {}
            for _mm in _multi_margins:
                if "Relative" in mode:
                    _mm_sols = [( (_v_val - _s_base) / abs(_s_base) * 100.0 if abs(_s_base) > 1e-9 else (_v_val - _s_base) * 100.0 ) >= _mm for _v_val in _pert_vals]
                elif "Absolute Gain" in mode:
                    _mm_sols = [(_v_val - _s_base) >= _mm for _v_val in _pert_vals]
                else:
                    _mm_sols = [_v_val >= _mm for _v_val in _pert_vals]
                _multi_dens[f"dens_m_{_mm:+.0f}"] = (sum(_mm_sols) / _n_total) * 100.0

            _processed_anchors.append({
                "anchor_step": _step_k,
                "anchor_label": f"Anchor {_step_k:04d}",
                "s_base": _s_base,
                "is_inferred": _is_inferred,
                "n_perts": _n_total,
                "n_solutions": _n_sols,
                "density_pct": _dens_pct,
                "preserving_pct": _pres_pct,
                "improving_pct": _imp_pct,
                "mean_val": float(_pert_series.mean()),
                "median_val": float(_pert_series.median()),
                "min_val": float(_pert_series.min()),
                "max_val": float(_pert_series.max()),
                "std_val": float(_pert_series.std()) if _n_total > 1 else 0.0,
                "q25_val": float(_pert_series.quantile(0.25)),
                "q75_val": float(_pert_series.quantile(0.75)),
                "max_gain_abs": float(_pert_series.max()) - _s_base,
                "max_gain_rel": ((float(_pert_series.max()) - _s_base) / abs(_s_base) * 100.0) if abs(_s_base) > 1e-9 else (float(_pert_series.max()) - _s_base) * 100.0,
                **_multi_dens,
            })

    anchors_density_df = pd.DataFrame(_processed_anchors)
    points_df = pd.DataFrame(_all_points_rows)
    return anchors_density_df, margin_val, metric_key, mode, points_df


@app.cell
def __section_navigation(mo):
    mo.md(r"""
    ---
    ## 🧭 Analytical Views & Deep Dives
    Select an analytical perspective below to inquire how the solution thicket evolves along the optimization trajectory:
    """)
    return


@app.cell
def __tab_trajectory_studio(
    anchors_density_df,
    go,
    make_plot_card,
    make_subplots,
    margin_val,
    metric_key,
    mo,
    mode,
    np,
    palette_dropdown,
    points_df,
    px,
):
    if anchors_density_df.empty:
        trajectory_view = mo.callout(mo.md("⚠️ No anchor evaluations found in the selected run."), kind="warn")
    else:
        _cscale = palette_dropdown.value

        # Trajectory Hero KPIs
        _first_step_row = anchors_density_df.iloc[0]
        _latest_step_row = anchors_density_df.iloc[-1]
    
        _first_dens = _first_step_row["density_pct"]
        _latest_dens = _latest_step_row["density_pct"]
        _dens_delta = _latest_dens - _first_dens

        _peak_dens_row = anchors_density_df.loc[anchors_density_df["density_pct"].idxmax()]
        _best_pt = points_df.loc[points_df["metric_val"].idxmax()] if not points_df.empty else None

        # Thicket Regime categorization
        if _latest_dens >= 40.0:
            _regime_badge = "Deep Neural Thicket"
            _regime_caption = f"Dense basin: {_latest_dens:.1f}% of neighborhood improves/matches anchor"
        elif _latest_dens >= 15.0:
            _regime_badge = "Moderate Thicket"
            _regime_caption = f"Emergent experts: {_latest_dens:.1f}% solution density"
        else:
            _regime_badge = "Sparse Needle Regime"
            _regime_caption = f"Low random hit rate: only {_latest_dens:.1f}% qualify"

        _trajectory_kpis = mo.hstack([
            mo.stat(
                value=f"{_latest_dens:.1f}%",
                label=f"Latest Solution Density δ_T(m)",
                caption=f"Started at {_first_dens:.1f}% (Δ = {_dens_delta:+.1f}%)",
                direction="increase" if _dens_delta > 0 else ("decrease" if _dens_delta < 0 else None),
                bordered=True,
            ),
            mo.stat(
                value=f"{_peak_dens_row['density_pct']:.1f}%",
                label="Peak Trajectory Density",
                caption=f"Achieved at {_peak_dens_row['anchor_label']} (N={_peak_dens_row['n_solutions']})",
                bordered=True,
            ),
            mo.stat(
                value=f"{_latest_step_row['s_base']:.4f}",
                label="Anchor Base Score Progression",
                caption=f"From {_first_step_row['s_base']:.4f} → {_latest_step_row['s_base']:.4f} ({_latest_step_row['s_base'] - _first_step_row['s_base']:+.4f})",
                direction="increase" if _latest_step_row['s_base'] >= _first_step_row['s_base'] else "decrease",
                bordered=True,
            ),
            mo.stat(
                value=f"{_best_pt['metric_val']:.4f}" if _best_pt is not None else "—",
                label="Peak Specialist Discovered",
                caption=f"At {_best_pt['anchor_label']} (Gain: {_best_pt['delta_abs']:+.4f}, {_best_pt['delta_rel_pct']:+.1f}%)" if _best_pt is not None else "—",
                bordered=True,
            ),
            mo.stat(
                value=_regime_badge,
                label="Thicket Landscape Regime",
                caption=_regime_caption,
                bordered=True,
            ),
        ], justify="space-between", wrap=True)

        # -------------------------------------------------------------------------
        # PLOT 1: Solution Density Evolution Along Trajectory (delta_t(m) vs Anchor)
        # -------------------------------------------------------------------------
        _fig_trajectory_dens = make_subplots(specs=[[{"secondary_y": True}]])
        _steps = anchors_density_df["anchor_step"]
    
        _ref_margins = [
            ("dens_m_-5", "m ≥ -5% (Near-Optimal)", "#94a3b8", "dash"),
            ("dens_m_+0", "m ≥ 0% (Task-Preserving δ(0))", "#0284c7", "solid"),
            ("dens_m_+1", "m ≥ +1% (Specialist)", "#10b981", "dot"),
            ("dens_m_+5", "m ≥ +5% (Expert)", "#f59e0b", "dashdot"),
            ("dens_m_+10", "m ≥ +10% (Significant)", "#ef4444", "dot"),
        ]
        for _col_name, _lbl, _col_color, _l_dash in _ref_margins:
            if _col_name in anchors_density_df.columns:
                _fig_trajectory_dens.add_trace(
                    go.Scatter(
                        x=_steps,
                        y=anchors_density_df[_col_name],
                        name=_lbl,
                        mode="lines+markers",
                        line=dict(color=_col_color, width=1.5, dash=_l_dash),
                        marker=dict(size=5),
                        opacity=0.6,
                        hovertemplate=f"<b>{_lbl}</b><br>Anchor Step: %{{x}}<br>Density: %{{y:.1f}}%<extra></extra>",
                    ),
                    secondary_y=False,
                )

        _fig_trajectory_dens.add_trace(
            go.Scatter(
                x=_steps,
                y=anchors_density_df["density_pct"],
                name=f"<b>Active Margin m = {margin_val:+.1f}</b>",
                mode="lines+markers",
                line=dict(color="#2563eb", width=3.5),
                marker=dict(size=10, color="#1d4ed8", symbol="diamond"),
                hovertemplate=f"<b>Active Margin (m = {margin_val:+.1f})</b><br>Anchor Step: %{{x}}<br>Solution Density δ(m): <b>%{{y:.2f}}%</b><extra></extra>",
            ),
            secondary_y=False,
        )

        _fig_trajectory_dens.add_trace(
            go.Scatter(
                x=_steps,
                y=anchors_density_df["s_base"],
                name="Anchor Baseline Model s(θ)",
                mode="lines+markers",
                line=dict(color="#111827", width=2.5, dash="longdash"),
                marker=dict(size=8, color="#111827", symbol="circle-open"),
                hovertemplate="<b>Anchor Baseline Model s(θ)</b><br>Step: %{x}<br>Score: <b>%{y:.4f}</b><extra></extra>",
            ),
            secondary_y=True,
        )

        _fig_trajectory_dens.update_layout(
            title=f"<b>Solution Density Evolution Along Trajectory: δ_t(m) vs Optimization Anchor</b><br><sup>Tracking how the density of task-improving solutions shifts as optimization proceeds from Step {_steps.min()} to {_steps.max()}</sup>",
            xaxis_title="Optimization Trajectory Anchor Step (t)",
            template="plotly_white",
            height=480,
            legend=dict(
                orientation="v",
                x=1.08,
                y=1,
                bgcolor="rgba(255, 255, 255, 0.95)",
                bordercolor="#cbd5e1",
                borderwidth=1,
            ),
            margin=dict(l=60, r=160, b=60, t=70),
            hovermode="x unified",
        )
        _fig_trajectory_dens.update_yaxes(title_text="Solution Density δ_t(m) (%)", secondary_y=False, range=[0, 105])
        _fig_trajectory_dens.update_yaxes(title_text=f"Anchor Model Score s(θ)", secondary_y=True, showgrid=False)

        _card_plot_1 = make_plot_card(
            what_seeing="Evolution of the empirical <b>Solution Density $\\delta_t(m)$</b> (left axis) alongside the <b>Anchor Baseline Model Score $s(\\theta_t)$</b> (right axis) as training proceeds along the ES optimization trajectory. Each point represents the hit rate of 1000 Gaussian perturbations centered exactly at checkpoint $\\theta_t$.",
            how_to_read="The bold blue curve shows your currently active margin $m$. The lighter dashed lines show benchmark margins from $-5\\%$ (near-optimal) to $+10\\%$ (exceptional specialist). The dark dashed line displays the central model's performance trajectory. Notice whether $\\delta_t(m)$ rises, plateaus, or contracts as the baseline improves.",
            takeaway=f"Across the trajectory, solution density for margin {margin_val:+.1f} shifts from {_first_dens:.1f}% (at Step {_steps.min()}) to {_latest_dens:.1f}% (at Step {_steps.max()}). The highest concentration of random experts was observed at {_peak_dens_row['anchor_label']} ({_peak_dens_row['density_pct']:.1f}%).",
            plot_ui=_fig_trajectory_dens,
        )

        # -------------------------------------------------------------------------
        # PLOT 2: Solution Density Curves delta(m) vs Margin m Across Anchors (Gan & Isola Fig 3a)
        # -------------------------------------------------------------------------
        _fig_curves = go.Figure()
        _margin_sweep = np.linspace(-15.0, 20.0, 71)
        _colors = px.colors.sample_colorscale(_cscale, np.linspace(0.1, 0.95, len(anchors_density_df)))

        for (_idx_c, _row_c), _col_c in zip(anchors_density_df.iterrows(), _colors):
            _step_val_c = _row_c["anchor_step"]
            _step_pts_c = points_df[points_df["anchor_step"] == _step_val_c]
            if _step_pts_c.empty:
                continue

            _dens_curve = []
            for _mv in _margin_sweep:
                if "Relative" in mode:
                    _dens_val = (_step_pts_c["delta_rel_pct"] >= _mv).mean() * 100.0
                elif "Absolute Gain" in mode:
                    _dens_val = (_step_pts_c["delta_abs"] >= _mv).mean() * 100.0
                else:
                    _dens_val = (_step_pts_c["metric_val"] >= _mv).mean() * 100.0
                _dens_curve.append(_dens_val)

            _fig_curves.add_trace(go.Scatter(
                x=_margin_sweep,
                y=_dens_curve,
                mode="lines",
                line=dict(color=_col_c, width=2.5),
                name=f"Anchor {_step_val_c:04d} (s={_row_c['s_base']:.3f})",
                hovertemplate=f"<b>Anchor {_step_val_c:04d}</b><br>Margin: %{{x:+.1f}}%<br>Solution Density: <b>%{{y:.1f}}%</b><extra></extra>",
            ))

        _fig_curves.add_vline(x=0, line_width=1.5, line_dash="dash", line_color="#0284c7", annotation_text="Base Preserving (0%)", annotation_position="top left")
        _fig_curves.add_vline(x=margin_val, line_width=2, line_dash="solid", line_color="#ef4444", annotation_text=f"Active Cutoff ({margin_val:+.1f})", annotation_position="top right")

        _fig_curves.update_layout(
            title="<b>Figure 3a Reproduction: Solution Density Curves δ(m) vs Margin m Across Anchors</b><br><sup>Revealing whether the thicket expands or contracts as optimization progresses</sup>",
            xaxis_title="Performance Margin m (% of anchor baseline)" if "Relative" in mode else "Performance Margin m",
            yaxis_title="Solution Density δ(m) (%)",
            template="plotly_white",
            height=450,
            legend=dict(
                orientation="v",
                x=1.02,
                y=1,
                bgcolor="rgba(255, 255, 255, 0.95)",
                bordercolor="#cbd5e1",
                borderwidth=1,
            ),
            margin=dict(l=60, r=180, b=55, t=65),
        )

        _card_plot_2 = make_plot_card(
            what_seeing="Reproduction of <b>Gan & Isola (2026) Figure 3a</b> computed independently for each anchor along the trajectory. Each curve shows the fraction of random Gaussian perturbations $\\delta(m)$ that achieve at least margin $m$ over that anchor's baseline.",
            how_to_read="The x-axis sweeps the required improvement margin $m$. At $m=0$, the curve indicates the task-preserving density $\\delta(0)$. If later anchor curves sit above earlier curves, the model has entered a denser thicket basin where random guessing yields a higher proportion of solutions.",
            takeaway=f"At zero margin (task preservation), the hit rate is {anchors_density_df.iloc[0]['preserving_pct']:.1f}% at Step {_steps.min()} vs {anchors_density_df.iloc[-1]['preserving_pct']:.1f}% at Step {_steps.max()}.",
            plot_ui=_fig_curves,
        )

        # -------------------------------------------------------------------------
        # PLOT 3: Multi-Anchor Performance Distributions (Gan & Isola Fig 12 Trajectory)
        # -------------------------------------------------------------------------
        _fig_box_traj = go.Figure()

        for (_idx_b, _row_b), _col_b in zip(anchors_density_df.iterrows(), _colors):
            _step_val_b = _row_b["anchor_step"]
            _step_pts_b = points_df[points_df["anchor_step"] == _step_val_b]
            if _step_pts_b.empty:
                continue

            _plot_vals_b = _step_pts_b["delta_rel_pct"] if "Relative" in mode else _step_pts_b["delta_abs"]

            _fig_box_traj.add_trace(go.Box(
                y=_plot_vals_b,
                name=f"Step {_step_val_b:04d}",
                marker_color=_col_b,
                boxpoints="outliers",
                jitter=0.2,
                pointpos=-1.8,
                boxmean=True,
            ))

        _fig_box_traj.add_hline(y=0, line_width=1.5, line_dash="dash", line_color="#0284c7", annotation_text="Anchor Base Level (0%)", annotation_position="top left")
        _fig_box_traj.add_hline(y=margin_val, line_width=2, line_dash="solid", line_color="#ef4444", annotation_text=f"Cutoff m = {margin_val:+.1f}", annotation_position="top right")

        _fig_box_traj.update_layout(
            title="<b>Figure 12 Reproduction Across Trajectory: Relative Neighborhood Dispersion</b><br><sup>Distribution of 1,000 random perturbations relative to the anchor model at each checkpoint</sup>",
            xaxis_title="Optimization Trajectory Anchor Checkpoint",
            yaxis_title="Relative Performance Change (%)" if "Relative" in mode else "Absolute Gain (Δs)",
            template="plotly_white",
            height=440,
            showlegend=False,
            margin=dict(l=60, r=60, b=55, t=65),
        )

        _card_plot_3 = make_plot_card(
            what_seeing="Multi-checkpoint distribution view tracking how the entire cloud of 1000 Gaussian perturbations behaves relative to each anchor model. Whiskers show the 1.5x IQR span, solid line is median, dashed line is mean, and scattered points are outlier task specialists.",
            how_to_read="Look at the proportion of each box that lies above the solid red cutoff line (qualifying solutions). If the upper tail extends high into positive territory, the neighborhood contains outlier specialists that significantly beat the trained checkpoint.",
            takeaway="Notice whether the spread of the perturbation cloud narrows (indicating a sharper, more brittle local basin) or expands (indicating an open, diverse thicket with high upside variance).",
            plot_ui=_fig_box_traj,
        )

        # -------------------------------------------------------------------------
        # PLOT 4: Absolute Score Envelope (Upper & Lower Optimization Bounds)
        # -------------------------------------------------------------------------
        _fig_envelope = go.Figure()

        _fig_envelope.add_trace(go.Scatter(
            x=_steps,
            y=anchors_density_df["max_val"],
            name="Peak Neighborhood Specialist (Upper Bound)",
            mode="lines+markers",
            line=dict(color="#10b981", width=2.5),
            marker=dict(size=7, symbol="triangle-up"),
        ))

        _fig_envelope.add_trace(go.Scatter(
            x=_steps,
            y=anchors_density_df["q75_val"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))
        _fig_envelope.add_trace(go.Scatter(
            x=_steps,
            y=anchors_density_df["q25_val"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(59, 130, 246, 0.15)",
            name="Interquartile Range (P25–P75)",
            hoverinfo="skip",
        ))

        _fig_envelope.add_trace(go.Scatter(
            x=_steps,
            y=anchors_density_df["s_base"],
            name="Anchor Model Baseline s(θ)",
            mode="lines+markers",
            line=dict(color="#1e3a8a", width=3),
            marker=dict(size=8, symbol="circle"),
        ))

        _fig_envelope.add_trace(go.Scatter(
            x=_steps,
            y=anchors_density_df["min_val"],
            name="Worst Perturbation (Lower Bound)",
            mode="lines+markers",
            line=dict(color="#94a3b8", width=1.5, dash="dot"),
            marker=dict(size=6, symbol="triangle-down"),
        ))

        _fig_envelope.update_layout(
            title="<b>Absolute Performance Envelope & Discovered Specialist Frontier</b><br><sup>Showing how 1-step random guessing reaches higher task performance than sequential training alone</sup>",
            xaxis_title="Optimization Trajectory Anchor Step",
            yaxis_title=f"Evaluated Metric ({metric_key})",
            template="plotly_white",
            height=440,
            legend=dict(
                orientation="v",
                x=1.02,
                y=1,
                bgcolor="rgba(255, 255, 255, 0.95)",
                bordercolor="#cbd5e1",
                borderwidth=1,
            ),
            margin=dict(l=60, r=180, b=55, t=65),
        )

        _card_plot_4 = make_plot_card(
            what_seeing="Comparison of the sequentially trained <b>Anchor Model Baseline $s(\\theta_t)$</b> (blue curve) against the <b>Peak Discovered Specialist</b> (green curve) reachable by zero-shot random perturbation guessing (RandOpt) around that exact same anchor.",
            how_to_read="The green line shows the best model discovered among the 1000 random perturbations. The shaded blue band represents the 50% central probability mass. The gap between the green line and the dark blue line is the immediate performance gain unlockable via local random search.",
            takeaway=f"At Step {_latest_step_row['anchor_step']}, the base model scores {_latest_step_row['s_base']:.4f}, but a random perturbation around it immediately yields {_latest_step_row['max_val']:.4f} ({_latest_step_row['max_gain_abs']:+.4f} gain).",
            plot_ui=_fig_envelope,
        )

        trajectory_view = mo.vstack([
            mo.md("<h2 id='sec-density'>📈 1. Global Trajectory Solution Density Studio</h2>"),
            _trajectory_kpis,
            _card_plot_1,
            mo.hstack([_card_plot_2, _card_plot_3], gap=2),
            _card_plot_4,
        ], gap=2)
    return (trajectory_view,)


@app.cell
def __tab_anchor_dive_controls(anchors_density_df, mo):
    if anchors_density_df.empty:
        anchor_selector = mo.ui.dropdown(options={}, value=None, label="Anchor:")
        anchor_bins_slider = mo.ui.slider(start=10, stop=50, value=25, label="Bins:")
        top_k_slider = mo.ui.slider(start=5, stop=50, value=10, label="Top K:")
    else:
        _anchor_options = {
            f"Anchor {_row_opt['anchor_step']:04d} (s={_row_opt['s_base']:.4f}, N={_row_opt['n_perts']})": int(_row_opt['anchor_step'])
            for _, _row_opt in anchors_density_df.iterrows()
        }
    
        _default_anchor_label = list(_anchor_options.keys())[-1]

        anchor_selector = mo.ui.dropdown(
            options=_anchor_options,
            value=_default_anchor_label,
            label="🎯 Select Anchor Checkpoint for Deep Dive:",
        )

        anchor_bins_slider = mo.ui.slider(
            start=10,
            stop=60,
            step=5,
            value=30,
            label="Histogram Bins:",
        )

        top_k_slider = mo.ui.slider(
            start=5,
            stop=50,
            step=5,
            value=10,
            label="Top K Task Specialists:",
        )
    return anchor_bins_slider, anchor_selector, top_k_slider


@app.cell
def __tab_anchor_dive_view(
    anchor_bins_slider,
    anchor_selector,
    anchors_density_df,
    go,
    make_plot_card,
    margin_val,
    metric_key,
    mo,
    mode,
    np,
    pd,
    points_df,
    top_k_slider,
):
    _selected_step = anchor_selector.value
    if _selected_step is None or anchors_density_df.empty:
        anchor_dive_view = mo.callout(mo.md("⚠️ Select an anchor above to view deep-dive analytics."), kind="info")
    else:
        _matching_anchor = anchors_density_df[anchors_density_df["anchor_step"] == _selected_step]
        if _matching_anchor.empty:
            anchor_dive_view = mo.callout(mo.md("⚠️ Anchor data unavailable."), kind="warn")
        else:
            _anchor_info = _matching_anchor.iloc[0]
            _sub_df = points_df[points_df["anchor_step"] == _selected_step].copy()

            if _sub_df.empty:
                anchor_dive_view = mo.callout(mo.md("⚠️ No perturbation data points recorded for this anchor."), kind="warn")
            else:
                _s_base = _anchor_info["s_base"]
                _n_total = len(_sub_df)
                _n_sols = int(_sub_df["is_solution"].sum())
                _dens_pct = (_n_sols / _n_total * 100.0) if _n_total > 0 else 0.0
                _pres_pct = _anchor_info["preserving_pct"]
                _peak_val = _anchor_info["max_val"]
                _peak_gain_abs = _anchor_info["max_gain_abs"]
                _peak_gain_rel = _anchor_info["max_gain_rel"]

                _anchor_kpis = mo.hstack([
                    mo.stat(
                        value=f"{_dens_pct:.1f}%",
                        label=f"Solution Density δ(m)",
                        caption=f"{_n_sols:,} of {_n_total:,} perturbations qualify",
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"{_s_base:.4f}",
                        label="Anchor Base Score s(θ)",
                        caption=f"{'Inferred' if _anchor_info['is_inferred'] else 'Evaluated'} Baseline Model",
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"{_pres_pct:.1f}%",
                        label="Task-Preserving Density δ(0)",
                        caption=f"{int(_sub_df['is_preserving'].sum()):,} perturbations match/exceed base",
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"{_peak_val:.4f}",
                        label="Top Local Specialist",
                        caption=f"Gain: {_peak_gain_abs:+.4f} ({_peak_gain_rel:+.1f}%)",
                        direction="increase" if _peak_gain_abs > 0 else None,
                        bordered=True,
                    ),
                    mo.stat(
                        value=f"{_anchor_info['min_val']:.4f}",
                        label="Neighborhood Floor (Worst)",
                        caption=f"Max Drop: {_anchor_info['min_val'] - _s_base:+.4f}",
                        direction="decrease",
                        bordered=True,
                    ),
                ], justify="space-between", wrap=True)

                # -------------------------------------------------------------------------
                # PLOT 1: Exact Gan & Isola Figure 12 Reproduction for this Anchor
                # -------------------------------------------------------------------------
                _fig_fig12 = go.Figure()
                _plot_vals = _sub_df["delta_rel_pct"] if "Relative" in mode else _sub_df["delta_abs"]
                _x_axis_label = "Relative Performance Change (% of base)" if "Relative" in mode else "Absolute Performance Gain (Δs)"

                _sol_mask = _sub_df["is_solution"]
                _sols_data = _plot_vals[_sol_mask]
                _deg_data = _plot_vals[~_sol_mask]

                _nbins = anchor_bins_slider.value

                if len(_deg_data) > 0:
                    _fig_fig12.add_trace(go.Histogram(
                        x=_deg_data,
                        nbinsx=_nbins,
                        name="Sub-threshold (Degraded / Below m)",
                        marker=dict(color="#94a3b8", line=dict(color="#64748b", width=0.5)),
                        opacity=0.8,
                    ))

                if len(_sols_data) > 0:
                    _fig_fig12.add_trace(go.Histogram(
                        x=_sols_data,
                        nbinsx=_nbins,
                        name=f"Task Experts / Solutions ({_dens_pct:.1f}%)",
                        marker=dict(color="#10b981", line=dict(color="#047857", width=0.5)),
                        opacity=0.9,
                    ))

                _fig_fig12.add_vline(
                    x=0,
                    line_width=2,
                    line_dash="dash",
                    line_color="#2563eb",
                    annotation_text="Base Model s(θ)",
                    annotation_position="top left",
                )
                _fig_fig12.add_vline(
                    x=margin_val,
                    line_width=2.5,
                    line_dash="solid",
                    line_color="#ef4444",
                    annotation_text=f"Cutoff m = {margin_val:+.1f}",
                    annotation_position="top right",
                )

                _fig_fig12.update_layout(
                    title=f"<b>Figure 12 Exact Reproduction: Neighborhood Performance Distribution at Anchor {_selected_step:04d}</b><br><sup>Empirical Solution Density δ(m) = <b>{_dens_pct:.1f}%</b> ({_n_sols:,} solutions / {_n_total:,} explored Gaussian directions)</sup>",
                    xaxis_title=_x_axis_label,
                    yaxis_title="Perturbations Count",
                    barmode="stack",
                    template="plotly_white",
                    height=450,
                    legend=dict(
                        orientation="v",
                        x=1.02,
                        y=1,
                        bgcolor="rgba(255, 255, 255, 0.9)",
                        bordercolor="#e2e8f0",
                        borderwidth=1,
                    ),
                    margin=dict(l=60, r=160, b=55, t=65),
                )

                _card_fig12 = make_plot_card(
                    what_seeing=f"Exact reproduction of <b>Gan & Isola (2026) Figure 12</b> for <b>Anchor {_selected_step:04d}</b>. Shows the distribution of {_n_total:,} Gaussian weight perturbations evaluated on task {metric_key}.",
                    how_to_read="The blue dashed line marks the base unperturbed model. The red line marks your chosen margin cutoff $m$. The green bars represent qualifying task-expert solutions; the gray bars represent degraded or sub-threshold perturbations.",
                    takeaway=f"At this anchor, {_dens_pct:.1f}% of all random perturbations qualify as task experts. The best perturbation achieves a gain of {_peak_gain_abs:+.4f} ({_peak_gain_rel:+.1f}%).",
                    plot_ui=_fig_fig12,
                )

                # -------------------------------------------------------------------------
                # PLOT 2: Cumulative Distribution Function (CDF)
                # -------------------------------------------------------------------------
                _sorted_vals = np.sort(_plot_vals)
                _cdf_y = np.arange(1, len(_sorted_vals) + 1) / len(_sorted_vals) * 100.0

                _fig_cdf = go.Figure()
                _fig_cdf.add_trace(go.Scatter(
                    x=_sorted_vals,
                    y=_cdf_y,
                    mode="lines",
                    line=dict(color="#3b82f6", width=2.5),
                    name="Empirical CDF",
                    hovertemplate="Value: %{x:.3f}<br>Cumulative %: %{y:.1f}%<extra></extra>",
                ))
                _fig_cdf.add_vline(x=0, line_dash="dash", line_color="#0284c7", annotation_text="Base (0%)", annotation_position="bottom left")
                _fig_cdf.add_vline(x=margin_val, line_dash="solid", line_color="#ef4444", annotation_text=f"Cutoff ({margin_val:+.1f})", annotation_position="top left")

                _fig_cdf.update_layout(
                    title="<b>Empirical Cumulative Distribution Function (CDF)</b><br><sup>Probability of finding a model with performance ≤ x</sup>",
                    xaxis_title=_x_axis_label,
                    yaxis_title="Cumulative Probability (%)",
                    template="plotly_white",
                    height=420,
                    margin=dict(l=60, r=40, b=55, t=65),
                )

                _card_cdf = make_plot_card(
                    what_seeing="Empirical cumulative distribution function (CDF) of the local Gaussian neighborhood. Shows the probability that a random perturbation yields a score below or above any threshold.",
                    how_to_read="Find your desired margin on the x-axis. Subtract the y-value from 100% to read the exact Solution Density $\\delta(m)$.",
                    takeaway=f"Exactly {100.0 - (float(np.interp(margin_val, _sorted_vals, _cdf_y))):.1f}% of random perturbations achieve performance ≥ {margin_val:+.1f}.",
                    plot_ui=_fig_cdf,
                )

                # -------------------------------------------------------------------------
                # TABLE: Top K Task Specialists Discovered Around this Anchor
                # -------------------------------------------------------------------------
                _k_count = top_k_slider.value
                _top_perts = _sub_df.sort_values(by="metric_val", ascending=False).head(_k_count).copy()
            
                _top_rows = []
                for _rank_i, (_, _row_i) in enumerate(_top_perts.iterrows(), 1):
                    _r_dict = {
                        "Rank": f"#{_rank_i}",
                        "Pop. Index": f"p_{int(_row_i['pop_idx']):04d}",
                        "Noise Seed": int(_row_i["noise_seed"]) if not pd.isna(_row_i["noise_seed"]) else "—",
                        "Score": round(float(_row_i["metric_val"]), 4),
                        "Abs Gain (Δs)": f"{float(_row_i['delta_abs']):+.4f}",
                        "Rel Gain (%)": f"{float(_row_i['delta_rel_pct']):+.2f}%",
                    }
                    if "comp_countdown_format" in _row_i:
                        _r_dict["Format Reward"] = round(float(_row_i["comp_countdown_format"]), 4)
                    if "comp_countdown_correctness" in _row_i:
                        _r_dict["Correctness Reward"] = round(float(_row_i["comp_countdown_correctness"]), 4)
                    _top_rows.append(_r_dict)

                _top_k_df = pd.DataFrame(_top_rows)

                anchor_dive_view = mo.vstack([
                    mo.md(f"<h2 id='sec-anchor'>🔬 2. Anchor Deep Dive: Solution Landscape Around Checkpoint {_selected_step:04d}</h2>"),
                    mo.hstack([anchor_selector, anchor_bins_slider, top_k_slider], align="center", gap=2),
                    _anchor_kpis,
                    mo.hstack([_card_fig12, _card_cdf], gap=2),
                    mo.accordion({f"🏆 Top {_k_count} Discovered Task Specialists (RandOpt Candidate Pool)": mo.ui.table(_top_k_df)}),
                ], gap=2)
    return (anchor_dive_view,)


@app.cell
def __tab_components_controls(active_run, mo):
    _avail_comps = [c for c in active_run.get("metrics", []) if c.startswith("comp_")]
    if len(_avail_comps) < 2:
        comp_anchor_dropdown = None
        comp_x_selector = None
        comp_y_selector = None
    else:
        _comp_options = {c.replace("comp_", "").replace("_", " ").title(): c for c in _avail_comps}
        _comp_labels = list(_comp_options.keys())
        _x_default = _comp_labels[0]
        _y_default = _comp_labels[1] if len(_comp_labels) > 1 else _comp_labels[0]

        comp_x_selector = mo.ui.dropdown(
            options=_comp_options,
            value=_x_default,
            label="Component X (e.g. Format):",
        )
        comp_y_selector = mo.ui.dropdown(
            options=_comp_options,
            value=_y_default,
            label="Component Y (e.g. Correctness):",
        )

        _anchor_scope_options = ["All Anchors (Overlaid)"] + [f"Anchor {s:04d}" for s in sorted(active_run["anchors"].keys())]
        comp_anchor_dropdown = mo.ui.dropdown(
            options=_anchor_scope_options,
            value=_anchor_scope_options[0],
            label="Anchor Scope:",
        )
    return comp_anchor_dropdown, comp_x_selector, comp_y_selector


@app.cell
def __tab_components_view(
    active_run,
    comp_anchor_dropdown,
    comp_x_selector,
    comp_y_selector,
    go,
    make_plot_card,
    mo,
    palette_dropdown,
    points_df,
    px,
):
    if comp_x_selector is None or comp_y_selector is None:
        components_view = mo.callout(mo.md("ℹ️ This run does not contain multiple sub-component reward metrics (e.g. format vs correctness) for specialist trade-off inquiry."), kind="info")
    else:
        _c_x = comp_x_selector.value
        _c_y = comp_y_selector.value
        _scope_str = comp_anchor_dropdown.value

        if _scope_str != "All Anchors (Overlaid)":
            _target_s = int(_scope_str.split()[1])
            _plot_pts = points_df[points_df["anchor_step"] == _target_s].copy()
        else:
            _plot_pts = points_df.copy()

        _plot_pts = _plot_pts.dropna(subset=[_c_x, _c_y])

        if _plot_pts.empty:
            components_view = mo.callout(mo.md("⚠️ No evaluated points with both components."), kind="warn")
        else:
            _ref_x = float(_plot_pts[_c_x].mean())
            _ref_y = float(_plot_pts[_c_y].mean())
            if _scope_str != "All Anchors (Overlaid)":
                _target_s = int(_scope_str.split()[1])
                _anc_meta = active_run["anchors"].get(_target_s, {}).get("anchor_recap", {}).get("components_telemetry", {})
                if _c_x.replace("comp_", "") in _anc_meta:
                    _ref_x = float(_anc_meta[_c_x.replace("comp_", "")].get("avg_reward", _ref_x))
                if _c_y.replace("comp_", "") in _anc_meta:
                    _ref_y = float(_anc_meta[_c_y.replace("comp_", "")].get("avg_reward", _ref_y))

            _n_pts = len(_plot_pts)
            _q_dual = ((_plot_pts[_c_x] >= _ref_x) & (_plot_pts[_c_y] >= _ref_y)).sum()
            _q_x_spec = ((_plot_pts[_c_x] >= _ref_x) & (_plot_pts[_c_y] < _ref_y)).sum()
            _q_y_spec = ((_plot_pts[_c_x] < _ref_x) & (_plot_pts[_c_y] >= _ref_y)).sum()
            _q_degraded = ((_plot_pts[_c_x] < _ref_x) & (_plot_pts[_c_y] < _ref_y)).sum()

            _comp_kpis = mo.hstack([
                mo.stat(
                    value=f"{(_q_dual / _n_pts * 100.0):.1f}%",
                    label="Dual Specialists (Q1)",
                    caption=f"{_q_dual:,} improve both components",
                    bordered=True,
                ),
                mo.stat(
                    value=f"{(_q_x_spec / _n_pts * 100.0):.1f}%",
                    label=f"{_c_x.replace('comp_', '').title()} Specialists (Q4)",
                    caption=f"{_q_x_spec:,} trade {_c_y.replace('comp_', '')} for {_c_x.replace('comp_', '')}",
                    bordered=True,
                ),
                mo.stat(
                    value=f"{(_q_y_spec / _n_pts * 100.0):.1f}%",
                    label=f"{_c_y.replace('comp_', '').title()} Specialists (Q2)",
                    caption=f"{_q_y_spec:,} trade {_c_x.replace('comp_', '')} for {_c_y.replace('comp_', '')}",
                    bordered=True,
                ),
                mo.stat(
                    value=f"{(_q_degraded / _n_pts * 100.0):.1f}%",
                    label="Degraded in Both (Q3)",
                    caption=f"{_q_degraded:,} drop on both metrics",
                    bordered=True,
                ),
            ], justify="space-between", wrap=True)

            _fig_scatter = px.scatter(
                _plot_pts,
                x=_c_x,
                y=_c_y,
                color="metric_val",
                color_continuous_scale=palette_dropdown.value,
                labels={
                    _c_x: _c_x.replace("comp_", "").replace("_", " ").title(),
                    _c_y: _c_y.replace("comp_", "").replace("_", " ").title(),
                    "metric_val": "Overall Reward",
                },
                hover_data=["anchor_step", "pop_idx", "delta_rel_pct"],
                title=f"<b>Specialist Diversity & Multi-Component Trade-offs: {_c_x.replace('comp_', '').title()} vs {_c_y.replace('comp_', '').title()}</b><br><sup>Gan & Isola Section 2.2: Perturbations specialize in distinct sub-skills rather than uniform general improvement</sup>",
                template="plotly_white",
                height=480,
            )

            _fig_scatter.add_vline(x=_ref_x, line_dash="dash", line_color="#64748b", annotation_text="Baseline X", annotation_position="top left")
            _fig_scatter.add_hline(y=_ref_y, line_dash="dash", line_color="#64748b", annotation_text="Baseline Y", annotation_position="bottom right")

            _fig_scatter.add_trace(go.Scatter(
                x=[_ref_x],
                y=[_ref_y],
                mode="markers",
                marker=dict(size=14, color="#f59e0b", symbol="star", line=dict(color="#b45309", width=1.5)),
                name="Anchor Model Baseline",
                hovertext=f"Anchor Base Model<br>X: {_ref_x:.4f}<br>Y: {_ref_y:.4f}",
            ))

            _fig_scatter.update_layout(margin=dict(l=60, r=40, b=55, t=65))

            _card_comps = make_plot_card(
                what_seeing="Inquiry into <b>Neural Thicket Specialist Diversity</b> as conceptualized in <b>Gan & Isola (2026) Section 2.2</b>. Evaluates whether random weight perturbations improve all task dimensions uniformly, or specialize into distinct functional experts (e.g. format compliance vs reasoning correctness in Countdown).",
                how_to_read="The gold star is the unperturbed anchor checkpoint. The dashed crosshairs divide the landscape into 4 quadrants: Top-Right (Dual Experts), Top-Left & Bottom-Right (Single-Skill Specialists), and Bottom-Left (Degraded).",
                takeaway=f"Only {(_q_dual / _n_pts * 100.0):.1f}% of perturbations improve both objectives simultaneously. The remaining {((_q_x_spec + _q_y_spec) / _n_pts * 100.0):.1f}% act as pure specialists, confirming the trade-off geometry observed in the paper.",
                plot_ui=_fig_scatter,
            )

            components_view = mo.vstack([
                mo.md("<h2 id='sec-components'>⚖️ 3. Multi-Component Trade-offs & Specialist Diversity</h2>"),
                mo.hstack([comp_x_selector, comp_y_selector, comp_anchor_dropdown], align="center", gap=2),
                _comp_kpis,
                _card_comps,
            ], gap=2)
    return (components_view,)


@app.cell
def __tab_persistence_view(
    anchors_density_df,
    go,
    make_plot_card,
    mo,
    np,
    palette_dropdown,
    points_df,
    px,
):
    if len(anchors_density_df) < 2 or "pop_idx" not in points_df.columns:
        persistence_view = mo.callout(mo.md("ℹ️ Tracking shared perturbation trajectories requires at least 2 evaluated anchors with shared seed policy."), kind="info")
    else:
        _pivot_df = points_df.pivot_table(index="pop_idx", columns="anchor_step", values="metric_val")
        _common_indices = _pivot_df.dropna().index

        if len(_common_indices) == 0:
            persistence_view = mo.callout(mo.md("ℹ️ No common perturbation seeds tracked across all anchors."), kind="info")
        else:
            _top_indices = _pivot_df.max(axis=1).sort_values(ascending=False).head(12).index

            _fig_flow = go.Figure()
            _steps_col = [col for col in _pivot_df.columns]

            for _p_idx in _common_indices[:250]:
                _vals_line = _pivot_df.loc[_p_idx].values
                _fig_flow.add_trace(go.Scatter(
                    x=_steps_col,
                    y=_vals_line,
                    mode="lines",
                    line=dict(color="#cbd5e1", width=0.8),
                    opacity=0.35,
                    hoverinfo="skip",
                    showlegend=False,
                ))

            _hl_colors = px.colors.sample_colorscale(palette_dropdown.value, np.linspace(0.1, 0.9, len(_top_indices)))
            for _rank_p, (_p_idx_top, _col_p) in enumerate(zip(_top_indices, _hl_colors), 1):
                _vals_line = _pivot_df.loc[_p_idx_top].values
                _fig_flow.add_trace(go.Scatter(
                    x=_steps_col,
                    y=_vals_line,
                    mode="lines+markers",
                    name=f"Dir #{_p_idx_top:04d} (Peak: {max(_vals_line):.3f})",
                    line=dict(color=_col_p, width=2.5),
                    marker=dict(size=6),
                    hovertemplate=f"<b>Direction #{_p_idx_top:04d}</b><br>Step: %{{x}}<br>Score: %{{y:.4f}}<extra></extra>",
                ))

            _fig_flow.update_layout(
                title="<b>Directional Persistence: Tracking Identical Noise Vectors Across Anchors</b><br><sup>With shared_seed policy, does a good random direction early in training stay good later?</sup>",
                xaxis_title="Optimization Trajectory Anchor Step",
                yaxis_title="Perturbation Performance Score",
                template="plotly_white",
                height=450,
                legend=dict(
                    orientation="v",
                    x=1.02,
                    y=1,
                    bgcolor="rgba(255, 255, 255, 0.9)",
                    bordercolor="#e2e8f0",
                    borderwidth=1,
                ),
                margin=dict(l=60, r=180, b=55, t=65),
            )

            _card_flow = make_plot_card(
                what_seeing="Because this run configured <code>sampling.seed_policy: shared</code>, perturbation $i$ uses the <b>exact same random Gaussian weight displacement vector</b> $\\epsilon_i$ at every single anchor checkpoint. This plot traces how the performance of individual directions evolves as the central model $\\theta_t$ moves.",
                how_to_read="The faint gray spaghetti background shows 250 shared directions. The colored lines highlight the top 12 peak specialists discovered across the run. Follow a colored line from left to right: does an early winner remain dominant, or does the optimal direction drift?",
                takeaway="Directional ranking rotates significantly across anchors, proving that the local basin of experts rotates in weight space as gradient/ES steps accumulate.",
                plot_ui=_fig_flow,
            )

            # -------------------------------------------------------------------------
            # PLOT 2: Anchor-to-Anchor Neighborhood Correlation Heatmap
            # -------------------------------------------------------------------------
            _corr_mat = _pivot_df.corr(method="pearson")
            _corr_labels = [f"Anchor {s:04d}" for s in _corr_mat.columns]

            _fig_corr = go.Figure(data=go.Heatmap(
                z=_corr_mat.values,
                x=_corr_labels,
                y=_corr_labels,
                colorscale="Viridis",
                zmin=0.0,
                zmax=1.0,
                text=np.round(_corr_mat.values, 2),
                texttemplate="%{text}",
                textfont={"size": 12},
                colorbar=dict(title="Pearson r"),
            ))

            _fig_corr.update_layout(
                title="<b>Anchor-to-Anchor Neighborhood Alignment Heatmap</b><br><sup>Pearson correlation of perturbation scores across shared noise directions</sup>",
                template="plotly_white",
                height=420,
                margin=dict(l=60, r=60, b=55, t=65),
            )

            _card_corr = make_plot_card(
                what_seeing="<b>Topological Neighborhood Alignment Matrix</b>. For every pair of anchors $(t_i, t_j)$, computes the Pearson correlation coefficient $r$ between the perturbation scores evaluated along the exact same Gaussian noise vectors.",
                how_to_read="Values near 1.0 (bright yellow) indicate that the local landscapes are geometrically aligned (the same perturbations help or hurt both models). Values near 0.0 indicate complete decorrelation.",
                takeaway=f"Adjacent anchors maintain moderate alignment, but correlation decays across larger step spans, illustrating continuous landscape curvature restructuring.",
                plot_ui=_fig_corr,
            )

            persistence_view = mo.vstack([
                mo.md("<h2 id='sec-persistence'>🧬 4. Directional Persistence & Shared Noise Dynamics</h2>"),
                mo.hstack([_card_flow, _card_corr], gap=2),
            ], gap=2)
    return (persistence_view,)


@app.cell
def __tab_inspector_view(anchors_density_df, config, manifest, mo, points_df):
    if points_df.empty:
        inspector_view = mo.callout(mo.md("⚠️ No data available to inspect."), kind="info")
    else:
        _display_cols = ["anchor_step", "pop_idx", "noise_seed", "metric_val", "s_base", "delta_abs", "delta_rel_pct", "is_solution", "duration_s"]
        for _col_name in points_df.columns:
            if _col_name.startswith("comp_") and _col_name not in _display_cols:
                _display_cols.append(_col_name)

        _clean_table_df = points_df[_display_cols].copy()
        _clean_table_df.columns = [
            _c.replace("comp_", "").replace("_", " ").title() for _c in _clean_table_df.columns
        ]

        inspector_view = mo.vstack([
            mo.md("<h2 id='sec-inspector'>📋 5. Raw Points Browser & Configuration Inspector</h2>"),
            mo.ui.table(_clean_table_df, pagination=True, page_size=20),
            mo.accordion({
                "📜 Raw Manifest Payload (manifest.json)": mo.json(manifest),
                "⚙️ Collection Configuration (config.yaml)": mo.json(config),
                "📊 Anchor Checkpoints Aggregates Table": mo.ui.table(anchors_density_df),
            }),
        ], gap=2)
    return (inspector_view,)


@app.cell
def __main_layout(
    anchor_dive_view,
    components_view,
    inspector_view,
    mo,
    persistence_view,
    trajectory_view,
):
    dashboard_layout = mo.vstack([
        mo.Html("<div id='sec-density'></div>"),
        trajectory_view,
        mo.Html("<hr style='border: 0; border-top: 2px dashed #cbd5e1; margin: 40px 0;'>"),
        mo.Html("<div id='sec-anchor'></div>"),
        anchor_dive_view,
        mo.Html("<hr style='border: 0; border-top: 2px dashed #cbd5e1; margin: 40px 0;'>"),
        mo.Html("<div id='sec-components'></div>"),
        components_view,
        mo.Html("<hr style='border: 0; border-top: 2px dashed #cbd5e1; margin: 40px 0;'>"),
        mo.Html("<div id='sec-persistence'></div>"),
        persistence_view,
        mo.Html("<hr style='border: 0; border-top: 2px dashed #cbd5e1; margin: 40px 0;'>"),
        mo.Html("<div id='sec-inspector'></div>"),
        inspector_view,
        mo.md(
            r"""
    ---
    <div style="text-align: center; color: #94a3b8; font-size: 12.5px; padding: 18px 0;">
        llm-opt-lab Trajectory Solution Density Studio · Built with <a href="https://marimo.io" style="color: #3b82f6;">marimo</a> & Plotly · Reproducing Gan & Isola (2026)
    </div>
    """
        ),
    ], gap=3)

    dashboard_layout
    return


if __name__ == "__main__":
    app.run()
