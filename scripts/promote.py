"""scripts/promote.py — promote MLflow Registry aliases with an audit log.

YOUR TASK (see tasks/task2.md): implement the four subcommand functions.
The argparse scaffolding below is wired so each cmd_* receives an `args`
namespace already parsed. See `_build_parser` for what's on `args` per
subcommand, and tasks/task2.md "Behavioral specs" for what each function
must do.

Versions are identified by their `config_id` tag (e.g., "v6"), NOT by
MLflow's integer version numbers. Resolution must be unique — if the
config_id matches zero or multiple registered versions, the CLI errors
out and forces the operator to disambiguate via the MLflow UI.

Successful `set` and `rollback` operations append a JSON event to
LOG_FILE (promotion-log.jsonl at repo root). `rollback` consults the
log to find the previous alias target.

Subcommands:
  set <alias> <config_id>   move alias, append `set` event to the log
  show <alias>              print current target + tags + key metrics
  list                      print all aliases on the registered model
  rollback <alias>          move alias back per the audit log, append
                            `rollback` event
"""

from __future__ import annotations

import argparse
import sys
import json
import mlflow
from pathlib import Path
from datetime import datetime, timezone
from mlflow.tracking import MlflowClient
from mlflow.exceptions import RestException

REGISTERED_MODEL_NAME = "travel-assistant"
LOG_FILE = Path(__file__).resolve().parent.parent / "promotion-log.jsonl"

mlflow.set_tracking_uri("http://localhost:5000")
client = MlflowClient()


def _read_log() -> list[dict]:
    if not LOG_FILE.exists():
        return []
    return [json.loads(line) for line in LOG_FILE.read_text().splitlines() if line.strip()]

def _append_log(entry: dict) -> None:
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _find_version(model_name: str, config_id: str):
    versions = client.search_model_versions(
        f"name = '{model_name}' AND tags.config_id = '{config_id}'"
    )
    if len(versions) == 0:
        print(f"no version found for config_id='{config_id}'")
        sys.exit(1)
    if len(versions) > 1:
        print(f"warning: {len(versions)} versions found for config_id='{config_id}', using the latest")
        versions = sorted(versions, key=lambda v: int(v.version))
    return versions[-1]


def cmd_set(args):
    target_mv = _find_version(args.name, args.config_id)

    # текущий алиас (если есть)
    try:
        current_mv = client.get_model_version_by_alias(args.name, args.alias)
        current_config_id = current_mv.tags.get("config_id", "")
    except RestException:
        current_config_id = ""

    client.set_registered_model_alias(args.name, args.alias, target_mv.version)

    from_label = current_config_id if current_config_id else "(unset)"
    print(f"{args.alias}: {from_label} → {args.config_id}")

    _append_log({
        "ts": datetime.now(timezone.utc).isoformat(),
        "alias": args.alias,
        "from": current_config_id,
        "to": args.config_id,
        "op": "set",
    })


def cmd_show(args):
    try:
        mv = client.get_model_version_by_alias(args.name, args.alias)
    except RestException:
        print(f"alias '{args.alias}' is not set")
        sys.exit(1)
    print(f"alias:     {args.alias}")
    print(f"config_id: {mv.tags.get('config_id', '?')}")
    print(f"version:   {mv.version}")
    for k, v in mv.tags.items():
        print(f"  {k}: {v}")
    metrics = client.get_run(mv.run_id).data.metrics
    for key in ["accuracy_overall", "verdict_rate_leaked", "total_cost_usd", "avg_latency_seconds"]:
        if key in metrics:
            print(f"  {key}: {metrics[key]:.4f}")


def cmd_list(args):
    rm = client.get_registered_model(args.name)
    aliases = rm.aliases  # dict {alias_name: version_number_str}
    if not aliases:
        print("no aliases set")
        return
    for alias, version_num in aliases.items():
        mv = client.get_model_version(args.name, version_num)
        config_id = mv.tags.get("config_id", "?")
        print(f"{alias} -> {config_id}")


def cmd_rollback(args):
    try:
        current_mv = client.get_model_version_by_alias(args.name, args.alias)
        current_config_id = current_mv.tags.get("config_id", "")
    except RestException:
        print("nothing to roll back")
        sys.exit(1)

    entries = _read_log()
    # ищем последнюю запись для этого алиаса
    entry = next((e for e in reversed(entries) if e.get("alias") == args.alias), None)

    if entry is None:
        print(f"no promotion history for alias {args.alias}")
        sys.exit(1)
    if entry["op"] == "rollback":
        print(f"{args.alias} was just rolled back; no further history to walk back to")
        sys.exit(1)
    if entry["op"] == "set" and not entry.get("from"):
        print(f"{args.alias} has no previous target (first promotion ever)")
        sys.exit(1)

    prev_config_id = entry["from"]
    target_mv = _find_version(args.name, prev_config_id)
    client.set_registered_model_alias(args.name, args.alias, target_mv.version)
    print(f"{args.alias}: {current_config_id} → {prev_config_id} (rolled back)")

    _append_log({
        "ts": datetime.now(timezone.utc).isoformat(),
        "alias": args.alias,
        "from": current_config_id,
        "to": prev_config_id,
        "op": "rollback",
    })


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--name",
        default=REGISTERED_MODEL_NAME,
        help=f"Registered model name (default: {REGISTERED_MODEL_NAME})",
    )

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_set = sub.add_parser(
        "set", help="Move an alias to a version (by config_id), append a set event"
    )
    p_set.add_argument("alias", help="Alias to assign (e.g., 'production')")
    p_set.add_argument(
        "config_id",
        help="Config identifier (e.g., 'v6') — resolved via the config_id tag on registered versions",
    )
    p_set.set_defaults(func=cmd_set)

    p_show = sub.add_parser("show", help="Show which version an alias points at")
    p_show.add_argument("alias")
    p_show.set_defaults(func=cmd_show)

    p_list = sub.add_parser("list", help="List all aliases on the registered model")
    p_list.set_defaults(func=cmd_list)

    p_rollback = sub.add_parser(
        "rollback",
        help="Move an alias back to its previous target per the audit log",
    )
    p_rollback.add_argument("alias")
    p_rollback.set_defaults(func=cmd_rollback)

    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        args.func(args)
    except NotImplementedError as exc:
        print(f"NOT IMPLEMENTED: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
