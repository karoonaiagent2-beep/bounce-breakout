"""Typed JSON contracts shared by all agents.

Every agent exposes:   NAME, INPUT (schema), OUTPUT (schema), run(inp: dict) -> dict
A schema is a dict {field: type | (type, ...) | "?type"} checked by validate().
The Producer validates input before and output after every call and logs both.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "libraries"


def data_dir() -> Path:
    """Registry location. BB_DATA_DIR lets a dry run use a sandbox."""
    return Path(os.environ.get("BB_DATA_DIR", ROOT / "data"))


class ContractError(ValueError):
    pass


_TYPES = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list, "dict": dict, "any": object}


def validate(obj: dict, schema: dict, where: str = "") -> dict:
    if not isinstance(obj, dict):
        raise ContractError(f"{where}: expected object, got {type(obj).__name__}")
    for key, typ in schema.items():
        optional = isinstance(typ, str) and typ.startswith("?")
        tname = typ[1:] if optional else typ
        if key not in obj or obj[key] is None:
            if optional:
                continue
            raise ContractError(f"{where}: missing field '{key}'")
        py = _TYPES[tname] if isinstance(tname, str) else tname
        if not isinstance(obj[key], py) or (tname == "int" and isinstance(obj[key], bool)):
            raise ContractError(f"{where}: field '{key}' should be {tname}, got {type(obj[key]).__name__}")
    return obj


def load_lib(name: str):
    return json.loads((LIB / name).read_text())


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def append_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def config() -> dict:
    return json.loads((ROOT / "config.json").read_text())
