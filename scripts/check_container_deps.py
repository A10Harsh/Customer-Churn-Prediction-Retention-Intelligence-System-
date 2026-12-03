"""Check service manifests against the frozen lock and installed Linux closures."""

import argparse
from importlib import metadata

from check_deps_consistency import ROOT, closure, lock_pins
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

SERVICES = ("api", "dashboard", "monitoring")


def roots(path):
    result = []
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("-r "):
            result.extend(roots(path.parent / line[3:]))
        else:
            result.append(line)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--installed", choices=SERVICES)
    args = parser.parse_args()
    pins = lock_pins()
    # Existing hash-pinned CPU wheel exposes the identical XGBoost version.
    cpu = ROOT / "docker" / "requirements-xgboost-cpu.txt"
    if args.installed != "dashboard" and (
        f"xgboost-cpu=={pins['xgboost']} " not in cpu.read_text()
    ):
        raise SystemExit("CPU XGBoost version differs from frozen lock")
    pins["xgboost-cpu"] = pins["xgboost"]
    for service in (args.installed,) if args.installed else SERVICES:
        selected = roots(ROOT / "docker" / f"requirements-{service}.txt")
        for raw in selected:
            req = Requirement(raw)
            name = canonicalize_name(req.name)
            if str(req.specifier) != f"=={pins.get(name)}":
                raise SystemExit(f"Unpinned container dependency: {raw}")
        if args.installed:
            if service != "dashboard":
                selected.append("xgboost-cpu")
            required = closure(selected, pins)
            installed = {
                canonicalize_name(d.metadata["Name"]) for d in metadata.distributions()
            }
            if installed != required:
                raise SystemExit(
                    f"Unexpected packages: {sorted(installed - required)}; "
                    f"missing packages: {sorted(required - installed)}"
                )
            print(f"{service}: {len(required)} installed packages match locked closure")
        else:
            print(f"{service}: direct pins match frozen lock")


if __name__ == "__main__":
    main()
