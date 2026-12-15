"""Lambda packages of the incident responder: one locked bundle per entry point.

The worker, the HTTP API and the remote events analyst all ship the `incident-responder`
workspace member, but each bundle carries only what its entry point needs: the analyst adds
the `analyst` extra (Strands and A2A), the others leave it out. A bundle holds the locked
dependencies installed for Lambda on arm64 Python 3.13, the app's SLO and app config files
under `config/`, and, for entries served over HTTP through the Lambda Web Adapter, an
executable `run.sh` that starts uvicorn on the adapter's port.

Dependencies are exported from the workspace lock with the workspace members as local
paths, so the bundle carries exactly the tested versions and the members are built from
source; everything else must come as manylinux_2_28 aarch64 wheels, which the Lambda
Python 3.13 runtime (Amazon Linux 2023) accepts.
"""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shlex import join, quote
from shutil import copyfile
from subprocess import CompletedProcess
from subprocess import run as run_process
from sys import argv, exit
from tempfile import TemporaryDirectory
from typing import Any

from aws_cdk import AssetHashType, BundlingOptions, ILocalBundling
from aws_cdk.aws_lambda import Code, Runtime
from jsii import implements

from infra.target import ASSET_EXCLUDES, LOCK_FILE, UV_VERSION, WORKSPACE_ROOT, service_asset_hash

APP_PACKAGE = "incident-responder"
APP_DIR = WORKSPACE_ROOT / "apps" / "incident_responder"
SOURCE_DIRS = (
    APP_DIR,
    WORKSPACE_ROOT / "packages" / "primitives",
    WORKSPACE_ROOT / "packages" / "adapters-aws",
)
WORKSPACE_PACKAGES = (APP_PACKAGE, "primitives", "primitives-aws")
CONFIG_FILES = ("slos.yaml", "app.yaml")
CONFIG_DIR = "config"
RUN_SCRIPT = "run.sh"
PLATFORM = "aarch64-manylinux_2_28"
TASK_ROOT = "/var/task"
BUNDLE_LIMIT_MB = 230
EDITABLE_PATTERNS = ("_editable_impl_*.pth", "__editable__*.pth")
LAYER_ESTIMATE_MB = 10
MEGABYTE = 1024 * 1024


@dataclass(frozen=True)
class AgentEntry:
    """One Lambda entry point of the app.

    extra is the optional dependency group its bundle adds; server is the uvicorn app
    factory (`module:function`) it serves behind the Lambda Web Adapter, None when the
    entry is a plain Lambda handler.
    """

    name: str
    extra: str | None = None
    server: str | None = None


WORKER = AgentEntry("worker")
API = AgentEntry("api", server="incident_responder.aws.api:app_from_environ")
ANALYST = AgentEntry("analyst", extra="analyst", server="incident_responder.aws.analyst_server:app")


def config_path(name: str) -> str:
    """Where the shipped config file name lives inside a deployed bundle."""
    return f"{TASK_ROOT}/{CONFIG_DIR}/{name}"


def run_script(entry: AgentEntry) -> str:
    """The Lambda Web Adapter start script of an HTTP entry: uvicorn on AWS_LWA_PORT."""
    return (
        "#!/bin/bash\n"
        "PATH=$PATH:$LAMBDA_TASK_ROOT/bin "
        "PYTHONPATH=$PYTHONPATH:/opt/python:$LAMBDA_RUNTIME_DIR "
        f"exec python -m uvicorn --factory --port=$AWS_LWA_PORT {entry.server}\n"
    )


def _uv_steps(
    entry: AgentEntry, requirements: str, output_dir: str, uv: str = "uv"
) -> list[list[str]]:
    """The uv commands that install the entry's locked dependency closure into output_dir.

    Both run from the workspace root: the export names the workspace members by their
    relative paths.
    """
    extra = ["--extra", entry.extra] if entry.extra is not None else []
    no_binary = [arg for package in WORKSPACE_PACKAGES for arg in ("--no-binary", package)]
    return [
        [
            uv,
            "export",
            "--frozen",
            "--package",
            APP_PACKAGE,
            *extra,
            "--no-dev",
            "--no-editable",
            "--no-hashes",
            "--quiet",
            "--output-file",
            requirements,
        ],
        [
            uv,
            "pip",
            "install",
            "--quiet",
            "--target",
            output_dir,
            "--python-version",
            "3.13",
            "--python-platform",
            PLATFORM,
            "--only-binary",
            ":all:",
            *no_binary,
            "--no-sources",
            "--no-cache",
            "--requirements",
            requirements,
        ],
    ]


def _stage(entry: AgentEntry, output_dir: Path) -> None:
    """Copy the config files into output_dir and write the run script of an HTTP entry."""
    config = output_dir / CONFIG_DIR
    config.mkdir(parents=True, exist_ok=True)
    for name in CONFIG_FILES:
        copyfile(APP_DIR / CONFIG_DIR / name, config / name)
    if entry.server is not None:
        script = output_dir / RUN_SCRIPT
        script.write_text(run_script(entry))
        script.chmod(0o755)


class EditableBundleError(RuntimeError):
    """A bundle that links workspace packages to this machine instead of shipping them."""


def editable_installs(output_dir: Path) -> list[str]:
    """The editable-install path files in output_dir, sorted; none in a shippable bundle.

    An editable install leaves only a .pth file pointing at a local source folder, which
    does not exist on Lambda, so the import fails at the first cold start.
    """
    names = {path.name for pattern in EDITABLE_PATTERNS for path in output_dir.glob(pattern)}
    return sorted(names)


@implements(ILocalBundling)
class AgentLocalBundler:
    """Bundle one entry of the app for Lambda on arm64 Python 3.13 with local uv commands.

    When uv is missing or a command fails, try_bundle returns False before staging
    anything and CDK falls back to the Docker bundling command, which runs the same steps.
    """

    def __init__(
        self, entry: AgentEntry, run: Callable[..., CompletedProcess] = run_process
    ) -> None:
        """Bundle entry, running commands through run (subprocess.run by default)."""
        self._entry = entry
        self._run = run

    def try_bundle(self, output_dir: str, *args: Any, **kwargs: Any) -> bool:
        """Install the entry into output_dir; True on success, False to fall back to Docker."""
        with TemporaryDirectory() as workdir:
            requirements = str(Path(workdir) / "requirements.txt")
            steps = _uv_steps(self._entry, requirements, output_dir)
            if not all(self._succeeds(command) for command in steps):
                return False
        leaked = editable_installs(Path(output_dir))
        if leaked:
            raise EditableBundleError(f"{self._entry.name} bundle has editable installs: {leaked}")
        _stage(self._entry, Path(output_dir))
        return True

    def _succeeds(self, command: list[str]) -> bool:
        """Run command in the workspace root and tell whether it exited cleanly."""
        try:
            return self._run(command, cwd=WORKSPACE_ROOT, check=False).returncode == 0
        except OSError:
            return False


def agent_bundling(entry: AgentEntry) -> BundlingOptions:
    """Bundling options for entry with the workspace root as the asset source.

    Bundling runs locally with AgentLocalBundler; the Docker fallback (arm64 Python 3.13
    build image) installs a pinned uv and runs the same locked steps and staging against
    the mounted workspace.
    """
    uv = "/tmp/uv/bin/uv"
    app = APP_DIR.relative_to(WORKSPACE_ROOT).as_posix()
    staging = [
        f"mkdir -p /asset-output/{CONFIG_DIR}",
        *(f"cp {app}/{CONFIG_DIR}/{name} /asset-output/{CONFIG_DIR}/" for name in CONFIG_FILES),
    ]
    if entry.server is not None:
        staging += [
            f"printf %s {quote(run_script(entry))} > /asset-output/{RUN_SCRIPT}",
            f"chmod 755 /asset-output/{RUN_SCRIPT}",
        ]
    script = " && ".join(
        [
            "export HOME=/tmp UV_CACHE_DIR=/tmp/uv-cache",
            f"pip install --quiet --no-cache-dir --target /tmp/uv uv=={UV_VERSION}",
            *(
                join(step)
                for step in _uv_steps(entry, "/tmp/requirements.txt", "/asset-output", uv)
            ),
            *staging,
        ]
    )
    return BundlingOptions(
        image=Runtime.PYTHON_3_13.bundling_image,
        platform="linux/arm64",
        command=["bash", "-c", script],
        local=AgentLocalBundler(entry),
    )


def agent_asset_hash(entry: AgentEntry) -> str:
    """Fingerprint of entry's bundle: name, extra, server, install steps and shipped sources."""
    digest = sha256(f"{entry.name}\0{entry.extra}\0{entry.server}\0{UV_VERSION}".encode())
    for step in _uv_steps(entry, "requirements.txt", "output"):
        digest.update("\0".join(step).encode())
    for source in SOURCE_DIRS:
        digest.update(service_asset_hash(source, LOCK_FILE).encode())
    return digest.hexdigest()


def agent_code(entry: AgentEntry, bundling: bool) -> Code:
    """The entry's function code: its locked bundle, or the bare app source without bundling."""
    if not bundling:
        return Code.from_asset(str(APP_DIR / "src"), exclude=ASSET_EXCLUDES)
    return Code.from_asset(
        str(WORKSPACE_ROOT),
        asset_hash_type=AssetHashType.CUSTOM,
        asset_hash=agent_asset_hash(entry),
        bundling=agent_bundling(entry),
    )


def oversized_bundles(
    assembly: Path, limit_mb: float = BUNDLE_LIMIT_MB, layer_mb: float = LAYER_ESTIMATE_MB
) -> list[tuple[str, float]]:
    """The asset folders of a cloud assembly whose unzipped size exceeds limit_mb.

    Each folder's size is the sum of its files plus layer_mb, an estimate of the Lambda Web
    Adapter layer, since Lambda's 250 MB unzipped limit counts layers too. Sizes are in MB,
    largest first; a missing assembly has none.
    """
    if not assembly.is_dir():
        return []
    found = []
    for folder in sorted(assembly.glob("asset.*")):
        if not folder.is_dir():
            continue
        size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / MEGABYTE
        if size + layer_mb > limit_mb:
            found.append((folder.name, size + layer_mb))
    return sorted(found, key=lambda item: item[1], reverse=True)


def main(args: list[str]) -> int:
    """Report the oversized bundles of the assembly folder args[0]; 1 when there are any."""
    found = oversized_bundles(Path(args[0]))
    for name, size in found:
        print(f"{name}: {size:.1f} MB unzipped with the layer estimate, over {BUNDLE_LIMIT_MB} MB")
    return 1 if found else 0


if __name__ == "__main__":
    exit(main(argv[1:]))
