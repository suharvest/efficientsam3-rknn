"""Verify and benchmark a frozen EfficientSAM3 deployment bundle."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory


COMPATIBLE = {"rk3576": b"rockchip,rk3576", "rk3588": b"rockchip,rk3588"}
DEVICE_TREE = Path("/proc/device-tree/compatible")
DEFAULT_BUNDLES = {"rk3576": "rk3576-hybrid-dma", "rk3588": "rk3588-fp16-r1"}
ROCK_5T_AFFINITY = set(range(4, 8))


def board_compatible():
    return set(DEVICE_TREE.read_bytes().split(b"\0"))


def default_profile(profiles_dir, compatible):
    targets = [target for target, marker in COMPATIBLE.items() if marker in compatible]
    if len(targets) != 1:
        raise ValueError("device tree must identify exactly one supported Rockchip target to select a default")
    root = profiles_dir if profiles_dir is not None else Path.home() / "es3rk" / "profiles"
    return root / DEFAULT_BUNDLES[targets[0]] / "profile.json"


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def require_fields(value, fields, name):
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} must contain exactly {', '.join(sorted(fields))}")


def relative_name(name):
    if (not name or any(part in {"", ".", ".."} for part in name.split("/"))
            or any(char in name for char in "\\\0{}")):
        raise ValueError(f"invalid bundle path: {name!r}")
    return name


def inspect_tree(root, profile):
    files = set()
    dirs = set()
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            mode = path.lstat().st_mode
            name = path.relative_to(root).as_posix()
            if stat.S_ISDIR(mode):
                dirs.add(name)
                pending.append(path)
            elif stat.S_ISREG(mode):
                if path != profile:
                    files.add(name)
            else:
                raise ValueError(f"bundle contains a symlink or special file: {name}")
    return files, dirs


def verify(profile, *, compatible=None):
    if not stat.S_ISDIR(profile.parent.lstat().st_mode):
        raise ValueError("bundle root must be a directory, without a symlink alias")
    if not stat.S_ISREG(profile.lstat().st_mode):
        raise ValueError("profile must be a regular file")
    profile = profile.resolve(strict=True)
    root = profile.parent
    config = json.loads(profile.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    require_fields(config, {"schema_version", "target", "files", "benchmark"}, "profile")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("unsupported profile schema version")
    target = config["target"]
    if not isinstance(target, str) or target not in COMPATIBLE:
        raise ValueError(f"invalid profile target: {target!r}")
    if compatible is None:
        compatible = board_compatible()
    if compatible.intersection(COMPATIBLE.values()) != {COMPATIBLE[target]}:
        raise ValueError(f"device tree compatible does not identify {target}")

    pins = config["files"]
    if not isinstance(pins, dict) or not pins:
        raise ValueError("files must be a nonempty path-to-SHA256 object")
    for name, digest in pins.items():
        relative_name(name)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid SHA256 for {name}")
    files, dirs = inspect_tree(root, profile)
    if files != pins.keys():
        raise ValueError(f"bundle inventory mismatch (missing: {sorted(pins.keys() - files)}, "
                         f"unlisted: {sorted(files - pins.keys())})")

    spec = config["benchmark"]
    require_fields(spec, {"entrypoint", "argv"}, "benchmark")
    script, args = spec["entrypoint"], spec["argv"]
    if not isinstance(script, str) or script not in files or not script.endswith(".py"):
        raise ValueError("benchmark entrypoint must be a pinned Python file")
    if not isinstance(args, list) or any(not isinstance(arg, str) or not arg or "\0" in arg for arg in args):
        raise ValueError("benchmark argv must be a list of nonempty strings")
    if args.count("{report}") != 1 or args.count("{masks}") > 1:
        raise ValueError("benchmark argv must have one {report} and at most one {masks}")
    for arg in args:
        if arg.startswith("{bundle}/"):
            name = relative_name(arg.removeprefix("{bundle}/"))
            if name not in files and name not in dirs:
                raise ValueError(f"benchmark argv references an absent path: {name}")
        elif arg not in {"{report}", "{masks}"} and any(char in arg for char in "{}\\/"):
            raise ValueError(f"invalid benchmark argument: {arg!r}")

    for name, expected in pins.items():
        with (root / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"SHA256 mismatch: {name} (expected {expected}, got {actual})")
    return root, target, script, args, len(files)


def output_path(path, root):
    if path.is_symlink() or path.exists():
        raise ValueError(f"output already exists: {path}")
    parent = path.parent.resolve(strict=True)
    if not parent.is_dir() or parent.is_relative_to(root):
        raise ValueError(f"output parent must be a directory outside the bundle: {path}")
    if path.name in {"", ".", ".."}:
        raise ValueError(f"invalid output filename: {path}")
    return parent / path.name


def run_benchmark(root, script, template, outputs, *, pin_rock_5t=False):
    command_prefix = []
    if pin_rock_5t:
        if not ROCK_5T_AFFINITY.issubset(os.sched_getaffinity(0)):
            raise ValueError("the default ROCK 5T benchmark requires CPUs 4–7 in the process affinity")
        command_prefix = ["taskset", "-c", "4-7"]
    with ExitStack() as rollback:
        with ExitStack() as cleanup:
            staging = {}
            for destination in outputs.values():
                if destination.parent not in staging:
                    staging[destination.parent] = Path(cleanup.enter_context(
                        TemporaryDirectory(prefix=".es3-benchmark-", dir=destination.parent)
                    ))
            staged = {token: staging[path.parent] / path.name for token, path in outputs.items()}
            command = [*command_prefix, sys.executable, "-B", str(root / script)]
            command.extend(str(root / arg.removeprefix("{bundle}/")) if arg.startswith("{bundle}/")
                           else str(staged.get(arg, arg)) for arg in template)
            result = subprocess.run(command, cwd=root, check=False)
            if result.returncode:
                return result.returncode if result.returncode > 0 else 128 - result.returncode
            for token, path in staged.items():
                if not path.exists() or not stat.S_ISREG(path.lstat().st_mode) or not path.stat().st_size:
                    raise ValueError(f"benchmark did not produce a nonempty regular {token} output")
            for token in ("{masks}", "{report}"):
                if token in staged:
                    os.link(staged[token], outputs[token])
                    rollback.callback(outputs[token].unlink)
        rollback.pop_all()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="verify the profile, board and bundle inventory")
    bench = commands.add_parser("benchmark", help="verify the bundle and run its frozen benchmark")
    for command in (check, bench):
        command.add_argument("profile", type=Path, nargs="?", help="explicit profile path")
        command.add_argument("--profiles-dir", type=Path,
                             help="directory of default bundles (defaults to ~/es3rk/profiles)")
    bench.add_argument("--report", type=Path, required=True)
    bench.add_argument("--masks", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.profile is not None and args.profiles_dir is not None:
            raise ValueError("--profiles-dir applies only when no explicit profile is given")
        compatible = board_compatible()
        profile = args.profile if args.profile is not None else default_profile(args.profiles_dir, compatible)
        root, target, script, template, count = verify(profile, compatible=compatible)
        if args.command == "verify":
            print(f"Verified {target} bundle ({count} files): {root}")
            return 0

        if ("{masks}" in template) != (args.masks is not None):
            raise ValueError("--masks must be supplied exactly when the profile uses {masks}")
        outputs = {"{report}": output_path(args.report, root)}
        if args.masks is not None:
            outputs["{masks}"] = output_path(args.masks, root)
            if args.masks.suffix != ".npz" or outputs["{masks}"] == outputs["{report}"]:
                raise ValueError("mask output must end in .npz and differ from report")
        pin_rock_5t = args.profile is None and target == "rk3588" and b"radxa,rock-5t" in compatible
        return run_benchmark(root, script, template, outputs, pin_rock_5t=pin_rock_5t)
    except (OSError, ValueError) as error:
        print(f"deployment: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
