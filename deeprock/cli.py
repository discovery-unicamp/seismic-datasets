"""Command-line interface (CLI) for the DeepRock benchmark library."""

from pathlib import Path, PosixPath
import sys
from typing import Any, Dict, List, Optional
import yaml
import pandas as pd

from deeprock.main import benchmark
from jsonargparse import auto_cli, capture_parser, strip_meta


def path_representer(dumper, data):
    """Represent Path objects as strings in YAML dumps."""
    return dumper.represent_str(str(data))


yaml.add_representer(Path, path_representer)
yaml.add_representer(PosixPath, path_representer)


def get_parser():
    """Create and capture the jsonargparse CLI argument parser for benchmark."""
    return capture_parser(
        lambda: auto_cli(benchmark, as_positional=False, fail_untyped=True)
    )


def main(args: Optional[List[Any]] = None):
    """Parse command-line arguments and run the benchmark entrypoint.

    Parameters
    ----------
    args : List[Any], optional
        List of command-line argument strings. If ``None``, uses ``sys.argv[1:]``.
    """
    parser = get_parser()
    args = parser.parse_args(args=args, with_meta=False)
    args = strip_meta(args)
    objects = parser.instantiate_classes(args).as_dict()
    objects.pop("config", None)  # Remove config if it exists

    if "train" in objects["stages"]:
        args.pop("config", None)  # Remove config from args if it exists
        objects["experiment_metadata"] = parser.dump(args, format="parser_mode")

    benchmark(**objects)


if __name__ == "__main__":
    main()
