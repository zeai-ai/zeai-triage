"""Write THIRD_PARTY_NOTICES from requirements.lock and installed metadata.

Fields come only from importlib.metadata. Missing metadata, and any pinned
package that is not installed, is written as UNKNOWN.
"""

from __future__ import annotations

import sys
import tomllib
from importlib.metadata import PackageNotFoundError, distribution, distributions
from pathlib import Path

from packaging.markers import UndefinedComparison, UndefinedEnvironmentName
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "requirements.lock"
PYPROJECT_PATH = ROOT / "pyproject.toml"
OUTPUT_PATH = ROOT / "THIRD_PARTY_NOTICES"
PREFERRED_URLS = ("homepage", "source", "repository")
HEADER = """\
Third-party notices for packages pinned in requirements.lock.
Each entry is read from the installed distribution's metadata. Anything not found, and any package that is not installed, is UNKNOWN.

Scope labels:
- runtime: direct runtime dependencies from pyproject.toml, plus their transitive Requires-Dist dependencies. Extras are ignored. Environment markers that do not apply are ignored.
- dev-only: every other package in the lock. Dev-only packages are not needed to use the tool.
"""


def parse_lock(path: Path) -> list[tuple[str, str]]:
    pins: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "==" not in stripped:
            pins.append((stripped, "UNKNOWN"))
            continue
        name, version = stripped.split("==", 1)
        pins.append((name.strip(), version.strip()))
    return pins


def direct_runtime_names(path: Path) -> list[str]:
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    return [Requirement(dep).name for dep in data["project"]["dependencies"]]


def marker_applies(req: Requirement) -> bool:
    if req.marker is None:
        return True
    try:
        return bool(req.marker.evaluate())
    except (UndefinedComparison, UndefinedEnvironmentName) as exc:
        print(f"marker not applied: {req} ({exc})", file=sys.stderr)
        return False


def runtime_names(direct: list[str]) -> set[str]:
    runtime: set[str] = set()
    queue = [canonicalize_name(name) for name in direct]
    while queue:
        name = queue.pop()
        if name in runtime:
            continue
        runtime.add(name)
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        for raw in dist.requires or []:
            req = Requirement(raw)
            if not marker_applies(req):
                continue
            queue.append(canonicalize_name(req.name))
    return runtime


def license_value(metadata: object) -> str:
    expression = metadata.get("License-Expression")
    if expression and expression.strip():
        return expression.strip()
    raw = metadata.get("License")
    if not raw or not raw.strip():
        return "UNKNOWN"
    text = raw.strip()
    first = text.splitlines()[0].strip()
    if "\n" in text or len(text) > 80:
        return f"{first} (full text in package metadata)"
    return first


def classifier_value(metadata: object) -> str:
    found = [
        item.strip()
        for item in (metadata.get_all("Classifier") or [])
        if item.startswith("License ::")
    ]
    if not found:
        return "UNKNOWN"
    return "; ".join(found)


def url_value(metadata: object) -> str:
    home = metadata.get("Home-page")
    if home and home.strip():
        return home.strip()
    parsed: list[tuple[str, str]] = []
    for entry in metadata.get_all("Project-URL") or []:
        if "," in entry:
            label, url = entry.split(",", 1)
            parsed.append((label.strip(), url.strip()))
        elif entry.strip():
            parsed.append(("", entry.strip()))
    chosen: list[tuple[str, str]] = []
    for preferred in PREFERRED_URLS:
        for label, url in parsed:
            if label.casefold() == preferred and url:
                chosen.append((label, url))
    if not chosen:
        chosen = [(label, url) for label, url in parsed if url]
    if not chosen:
        return "UNKNOWN"
    parts = [f"{label}: {url}" if label else url for label, url in chosen]
    return "; ".join(parts)


def version_value(installed: str | None, locked: str) -> str:
    if installed is None:
        return f"UNKNOWN (lock {locked})"
    if installed != locked:
        return f"{installed} (lock {locked}; MISMATCH)"
    return f"{installed} (lock {locked})"


def render_block(
    name: str,
    version: str,
    license_text: str,
    classifiers: str,
    url: str,
    scope: str,
) -> str:
    return (
        f"Name: {name}\n"
        f"Version: {version}\n"
        f"License: {license_text}\n"
        f"Classifiers: {classifiers}\n"
        f"URL: {url}\n"
        f"Scope: {scope}"
    )


def installed_runtime_missing(runtime: set[str], locked: set[str]) -> list[str]:
    missing: list[str] = []
    seen: set[str] = set()
    for dist in distributions():
        name = dist.metadata["Name"]
        canonical = canonicalize_name(name)
        if canonical not in runtime or canonical in locked or canonical in seen:
            continue
        seen.add(canonical)
        missing.append(f"{name} {dist.version}")
    return sorted(missing, key=str.casefold)


def main() -> int:
    pins = parse_lock(LOCK_PATH)
    runtime = runtime_names(direct_runtime_names(PYPROJECT_PATH))
    locked = {canonicalize_name(name) for name, _version in pins}
    blocks: list[tuple[str, str]] = []
    mismatches: list[str] = []
    unknown_fields: list[str] = []

    for lock_name, lock_version in pins:
        scope = "runtime" if canonicalize_name(lock_name) in runtime else "dev-only"
        try:
            dist = distribution(lock_name)
        except PackageNotFoundError:
            display = lock_name
            version = version_value(None, lock_version)
            license_text = "UNKNOWN"
            classifiers = "UNKNOWN"
            url = "UNKNOWN"
            unknown_fields.extend(
                [
                    f"{display}: Version",
                    f"{display}: License",
                    f"{display}: Classifiers",
                    f"{display}: URL",
                ]
            )
        else:
            metadata = dist.metadata
            display = metadata["Name"]
            version = version_value(dist.version, lock_version)
            if dist.version != lock_version:
                mismatches.append(f"{display}: installed {dist.version}, lock {lock_version}")
            license_text = license_value(metadata)
            classifiers = classifier_value(metadata)
            url = url_value(metadata)
            for field, value in (
                ("License", license_text),
                ("Classifiers", classifiers),
                ("URL", url),
            ):
                if value == "UNKNOWN":
                    unknown_fields.append(f"{display}: {field}")
        blocks.append(
            (
                display,
                render_block(display, version, license_text, classifiers, url, scope),
            )
        )

    blocks.sort(key=lambda item: item[0].casefold())
    text = HEADER.rstrip("\n") + "\n\n" + "\n\n".join(block for _name, block in blocks) + "\n"
    OUTPUT_PATH.write_text(text, encoding="utf-8")

    print("lock/installed mismatches:")
    if mismatches:
        for item in mismatches:
            print(f"- {item}")
    else:
        print("- none")
    print("runtime dependencies installed but not in requirements.lock:")
    missing = installed_runtime_missing(runtime, locked)
    if missing:
        for item in missing:
            print(f"- {item}")
    else:
        print("- none")
    print("UNKNOWN fields:")
    if unknown_fields:
        for item in sorted(unknown_fields, key=str.casefold):
            print(f"- {item}")
    else:
        print("- none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
