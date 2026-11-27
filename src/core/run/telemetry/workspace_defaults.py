"""Set run limits and compact custom-chart displays in W&B workspaces."""

from __future__ import annotations

import copy
from functools import lru_cache
import json
from typing import Any
from uuid import uuid4


DEFAULT_MAX_RUNS = 100
_COMPACT_PRESET_PREFIXES = (
    "reallms-perturbation-min-max-v",
    "reallms-profiler-phase-time-share-v",
    "reallms-min-mean-max-v",
)

_WORKSPACES_QUERY = """
    query TelemetryWorkspaces($entity: String, $project: String, $user: String) {
        project(name: $project, entityName: $entity) {
            allViews(viewType: "project-view", userName: $user) {
                edges { node { id name displayName spec updatedAt } }
            }
        }
    }
"""
_SAVE_WORKSPACE = """
    mutation TelemetryWorkspaceDefaults($input: UpsertViewInput!) {
        upsertView(input: $input) { view { id name } }
    }
"""


def _limit_query(config: dict[str, Any]) -> None:
    """Limit runs, leaving table rows, history sampling, and filters intact."""
    def visit(fields: list[dict[str, Any]]) -> None:
        for field in fields:
            if field.get("name") == "runSets":
                args = field.get("args") or []
                field["args"] = args
                limits = [arg for arg in args if arg.get("name") == "limit"]
                if limits:
                    for arg in limits:
                        arg["value"] = DEFAULT_MAX_RUNS
                else:
                    args.append({"name": "limit", "value": DEFAULT_MAX_RUNS})
            visit(field.get("fields") or [])

    visit((config.get("userQuery") or {}).get("queryFields") or [])


def workspace_run_defaults(spec: dict[str, Any]) -> dict[str, Any]:
    """Copy a view, limit runs, and hide selectors on our custom charts."""
    result = copy.deepcopy(spec)
    section = result["section"]
    settings = section.get("workspaceSettings") or {}
    section["workspaceSettings"] = settings
    for kind in ("linePlot", "media"):
        settings[kind] = settings.get(kind) or {}
        settings[kind]["maxRuns"] = DEFAULT_MAX_RUNS

    def limit_settings(value: dict[str, Any] | None) -> None:
        if value is None:
            return
        if "maxRuns" in value:
            value["maxRuns"] = DEFAULT_MAX_RUNS
        for kind in ("linePlot", "media"):
            if kind in value:
                limit_settings(value[kind])

    def limit_panel(panel: dict[str, Any] | None) -> None:
        if panel is None:
            return
        config = panel.get("config") or {}
        if "maxRuns" in config:
            config["maxRuns"] = DEFAULT_MAX_RUNS
        if (
            panel.get("viewType") in {"Run History Line Plot", "Bar Chart"}
            or "metrics" in config
        ) and "limit" in config:
            config["limit"] = DEFAULT_MAX_RUNS
        _limit_query(config)
        preset = config.get("panelDefId") or ""
        title = (config.get("stringSettings") or {}).get("title") or ""
        if preset.rsplit("/", 1)[-1].startswith(_COMPACT_PRESET_PREFIXES) or (
            preset == "wandb/lineseries/v0"
            and (title in ("trained_parameters", "step")
                 or title.startswith(("trained_parameters/", "step/")))
        ):
            _hide_chart_selectors(config)

    if "settings" in section:
        limit_settings(section["settings"])
    for key in ("panelBankConfig", "panelBankSectionConfig"):
        bank = section.get(key) or {}
        for item in [bank, *(bank.get("sections") or [])]:
            for setting in ("sectionSettings", "localPanelSettings"):
                if setting in item:
                    limit_settings(item[setting])
            for panel in item.get("panels") or []:
                limit_panel(panel)
        for panel in (bank.get("panelConfigOverrides") or {}).values():
            limit_panel(panel)
    return result


def _new_workspace(template: dict[str, Any]) -> dict[str, Any]:
    """A personal automatic workspace for a project with no saved view yet."""
    settings = {
        "shouldAutoGeneratePanels": True,
        "scatterDefaultByWorkspaceType": True,
        **copy.deepcopy(template.get("workspaceLayoutSettings") or {}),
        "linePlot": copy.deepcopy(template.get("linePlotSettings") or {}),
    }
    return {
        "vizExpanded": False,
        "libraryExpanded": True,
        "section": {
            "name": "",
            "version": 1,
            "openRunSet": 0,
            "openViz": True,
            "runSets": [{
                "id": uuid4().hex[:9],
                "name": "Run set",
                "enabled": True,
                "search": {"query": ""},
                "filters": {"filterFormat": "filterV2", "filters": []},
                "grouping": [],
                "sort": {"keys": [{
                    "key": {"section": "run", "name": "createdAt"},
                    "ascending": False,
                }]},
                "selections": {"root": 0, "bounds": [], "tree": []},
            }],
            "panelBankConfig": {"state": 0, "settings": {}, "sections": []},
            "panelBankSectionConfig": {"name": "Report Panels", "panels": []},
            "customRunColors": {},
            "customRunNames": {},
            "workspaceSettings": settings,
        },
    }


def ensure_workspace_run_defaults(module: Any, entity: str, project: str) -> None:
    """Configure the authenticated user's default workspace once at run start."""
    api = module.Api()
    service = api._service_api
    username = service.execute_graphql(
        "query TelemetryWorkspaceViewer { viewer { username } }", timeout=10,
    )["viewer"]["username"]
    # This is the app's personal project-workspace name, not a shared workspace.
    name = f"nw-nwuser{username}-w"
    variables = {"entity": entity, "project": project, "user": username}

    def read() -> dict[str, Any] | None:
        response = service.execute_graphql(
            _WORKSPACES_QUERY, variables=variables, timeout=10,
        )
        if response.get("project") is None:
            raise ValueError(f"W&B project {entity}/{project} is unavailable.")
        views = response["project"]["allViews"]["edges"]
        return next(
            (edge["node"] for edge in views if edge["node"]["name"] == name), None,
        )

    # Re-read before saving to avoid replacing a workspace edited during setup.
    for _ in range(3):
        view = read()
        if view:
            original = json.loads(view["spec"])
        else:
            profile = service.execute_graphql(
                "query TelemetryWorkspaceTemplate { viewer { profileView { spec } } }",
                timeout=10,
            )["viewer"].get("profileView")
            template = json.loads(profile["spec"]) if profile and profile.get("spec") else {}
            original = _new_workspace(template)
        updated = workspace_run_defaults(original)
        if view and updated == original:
            return
        latest = read()
        if latest != view:
            continue
        payload = {
            "entityName": entity,
            "projectName": project,
            "type": "project-view",
            "name": view["name"] if view else name,
            "spec": json.dumps(updated),
            "createdUsing": "WANDB_SDK",
        }
        if view:
            payload["id"] = view["id"]
            payload["lastUpdatedAt"] = view["updatedAt"]
        else:
            payload["displayName"] = f"{username}'s workspace"
        service.execute_graphql(
            _SAVE_WORKSPACE, variables={"input": payload}, timeout=10,
        )
        return
    raise RuntimeError("W&B workspace kept changing during setup.")


@lru_cache(maxsize=None)
def _limited_spec_type(base: type) -> type:
    class RunLimitedSpec(base):
        @property
        def config_value(self) -> dict[str, Any]:
            config = super().config_value
            _limit_query(config["panel_config"])
            _hide_chart_selectors(config["panel_config"])
            return config

    return RunLimitedSpec


def with_chart_run_defaults(chart: Any) -> Any:
    """Retain native serialization, limit runs, and hide chart selectors."""
    spec = chart.spec
    chart.spec = _limited_spec_type(type(spec))(**vars(spec))
    return chart


def _hide_chart_selectors(config: dict[str, Any]) -> None:
    """Hide W&B's panel controls without filtering the plotted table rows."""
    config["showRunSelector"] = False
    config["showStepSelector"] = False
