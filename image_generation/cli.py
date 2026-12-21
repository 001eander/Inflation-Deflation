"""Unified CLI entry point for the image-generation experiment package.

Subcommands live in ``image_generation/commands/*.py``.  Each module exposes
``register(subparsers)`` and attaches its handler via
``parser.set_defaults(handler=handler)``; discovery is automatic so parallel
tickets do not need to edit this file.
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import sys
from collections.abc import Callable, Sequence

import image_generation.commands as commands_package


def iter_command_modules():
    for module_info in sorted(
        pkgutil.iter_modules(commands_package.__path__),
        key=lambda info: info.name,
    ):
        if module_info.name.startswith("_"):
            continue
        yield importlib.import_module(f"{commands_package.__name__}.{module_info.name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m image_generation",
        description="Geometry-aware Inflation-Deflation latent image generation experiments",
    )
    parser.add_argument(
        "--version",
        action="version",
        version="image_generation 0.1.0",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    registered = 0
    for module in iter_command_modules():
        register: Callable[[argparse._SubParsersAction], None] | None = getattr(
            module, "register", None
        )
        if register is None:
            continue
        register(subparsers)
        registered += 1
    if registered == 0:
        subparsers.required = False
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help(sys.stderr)
        return 2
    try:
        result = args.handler(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI converts failures to exit codes
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return int(result) if result is not None else 0


if __name__ == "__main__":
    sys.exit(main())
