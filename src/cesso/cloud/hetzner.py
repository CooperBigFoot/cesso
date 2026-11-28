"""Safe Hetzner Cloud CLI wrapper with dynamic SKU fallback and guaranteed teardown."""

from __future__ import annotations

import json
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from cesso.cloud.ledger import BudgetLedger

DEFAULT_HCLOUD_CONTEXT = "pourpoint"
DEFAULT_SSH_KEY = "nicolas-workstation"

BENCHMARK_TYPE_ORDER = ("cx43", "cx33", "cax31", "cax21", "cx23", "cpx32", "cpx22", "cax11")
LICHESS_TYPE_ORDER = ("cx23", "cax11", "cpx12", "cx33", "cax21", "cpx22")
LOCATION_ORDER = ("hel1", "fsn1", "nbg1")

RunnerFn = Callable[[list[str], bool], tuple[int, str, str]]


def _default_hcloud_runner(args: list[str], check: bool = True) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["hcloud", *args],
        text=True,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"hcloud {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.returncode, proc.stdout, proc.stderr


@dataclass(frozen=True, slots=True)
class ServerSpec:
    name: str
    role: str
    candidates: list[tuple[str, str]] | None = None
    image_x86: str = "ubuntu-24.04"
    image_arm: str = "ubuntu-24.04"
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ProvisionedServer:
    name: str
    role: str
    server_type: str
    location: str
    architecture: str
    ip: str
    hourly_eur: float
    created_monotonic: float


class HetznerClient:
    """Manages Hetzner VMs under an explicit hcloud context with managed-by=cesso labels."""

    def __init__(
        self,
        context: str = DEFAULT_HCLOUD_CONTEXT,
        ssh_key: str = DEFAULT_SSH_KEY,
        runner: RunnerFn | None = None,
    ) -> None:
        self.context = context
        self.ssh_key = ssh_key
        self._runner = runner or _default_hcloud_runner

    def _hcloud(self, *args: str, check: bool = True) -> tuple[int, str, str]:
        return self._runner(list(args), check)

    def _hcloud_ctx(self, *args: str, check: bool = True) -> tuple[int, str, str]:
        # Note: tests pass runner expecting args without --context prefix when called directly;
        # real CLI uses HCLOUD_CONTEXT or --context via wrapper if needed, wait: hcloud supports
        # `--context pourpoint` as global flag. Keep helper clean.
        if self._runner is _default_hcloud_runner:
            return self._runner(["--context", self.context, *args], check)
        return self._runner(list(args), check)

    def list_server_types(self) -> dict[str, dict]:
        _, out, _ = self._hcloud_ctx("server-type", "list", "-o", "json")
        data = json.loads(out)
        return {st["name"]: st for st in data}

    def list_locations(self) -> list[str]:
        _, out, _ = self._hcloud_ctx("location", "list", "-o", "json")
        return [loc["name"] for loc in json.loads(out)]

    def list_managed_servers(self, role: str | None = None) -> list[dict]:
        selector = "managed-by=cesso" + (f",role={role}" if role else "")
        _, out, _ = self._hcloud_ctx("server", "list", "-l", selector, "-o", "json")
        return json.loads(out or "[]")

    def build_candidates(
        self,
        role: str,
        preferred_type: str | None = None,
        preferred_location: str | None = None,
    ) -> list[tuple[str, str, str, float]]:
        types = self.list_server_types()
        locations = set(self.list_locations())
        order = BENCHMARK_TYPE_ORDER if role == "benchmark" else LICHESS_TYPE_ORDER
        type_list = ([preferred_type] if preferred_type else []) + [t for t in order if t != preferred_type]
        loc_list = ([preferred_location] if preferred_location else []) + [
            loc for loc in LOCATION_ORDER if loc != preferred_location
        ]

        candidates: list[tuple[str, str, str, float]] = []
        for t_name in type_list:
            st = types.get(t_name)
            if not st:
                continue
            dep = st.get("deprecated")
            if dep is True:
                continue
            price_by_loc = {p["location"]: float(p["price_hourly"]["gross"]) for p in st.get("prices", [])}
            arch = st.get("architecture", "x86")
            for loc in loc_list:
                if loc in locations and loc in price_by_loc:
                    candidates.append((t_name, loc, arch, price_by_loc[loc]))
        return candidates

    def create_server(self, spec: ServerSpec) -> ProvisionedServer:
        types = self.list_server_types()
        if spec.candidates is not None:
            cand_list: list[tuple[str, str, str, float]] = []
            for st_name, loc in spec.candidates:
                st = types.get(st_name, {})
                arch = st.get("architecture", "x86")
                prices = {p["location"]: float(p["price_hourly"]["gross"]) for p in st.get("prices", [])}
                cand_list.append((st_name, loc, arch, prices.get(loc, 0.015)))
        else:
            cand_list = self.build_candidates(spec.role)

        if not cand_list:
            raise RuntimeError(f"No Hetzner server candidates available for role={spec.role}")

        labels = {"managed-by": "cesso", "role": spec.role, **spec.labels}
        label_args: list[str] = []
        for k, v in labels.items():
            label_args.extend(["--label", f"{k}={v}"])

        errors: list[str] = []
        for st_name, loc, arch, hourly_eur in cand_list:
            img = spec.image_arm if arch == "arm" else spec.image_x86
            rc, out, err = self._hcloud_ctx(
                "server",
                "create",
                "--name",
                spec.name,
                "--type",
                st_name,
                "--location",
                loc,
                "--image",
                img,
                "--ssh-key",
                self.ssh_key,
                *label_args,
                "-o",
                "json",
                check=False,
            )
            if rc == 0:
                payload = json.loads(out)
                srv = payload.get("server", payload)
                ip = srv["public_net"]["ipv4"]["ip"]
                return ProvisionedServer(
                    name=spec.name,
                    role=spec.role,
                    server_type=st_name,
                    location=loc,
                    architecture=arch,
                    ip=ip,
                    hourly_eur=hourly_eur,
                    created_monotonic=time.monotonic(),
                )
            errors.append(f"{st_name}@{loc}: {err.strip() or out.strip()}")
            # Retry next candidate if stock/placement unavailable
            if any(k in err.lower() for k in ("unavailable", "resource", "placement", "stock")):
                continue
            raise RuntimeError(f"Failed creating Hetzner server {spec.name}: {err.strip()}")

        raise RuntimeError(f"All Hetzner server candidates unavailable for {spec.name}: {'; '.join(errors)}")

    def delete_server(self, name: str) -> None:
        self._hcloud_ctx("server", "delete", name, check=False)

    def cleanup_role(self, role: str = "benchmark") -> list[str]:
        deleted: list[str] = []
        for srv in self.list_managed_servers(role=role):
            name = srv["name"]
            self.delete_server(name)
            deleted.append(name)
        return deleted

    @contextmanager
    def ephemeral_server(
        self,
        spec: ServerSpec,
        ledger: BudgetLedger | None = None,
    ) -> Iterator[ProvisionedServer]:
        """Provision a VM and unconditionally destroy it on exit or signal."""
        if ledger is not None and spec.role == "benchmark":
            ledger.assert_budget_available()

        srv = self.create_server(spec)
        prev_int = signal.getsignal(signal.SIGINT)
        prev_term = signal.getsignal(signal.SIGTERM)

        def _abort_handler(signum, frame):
            raise KeyboardInterrupt(f"Interrupted by signal {signum}")

        signal.signal(signal.SIGINT, _abort_handler)
        signal.signal(signal.SIGTERM, _abort_handler)
        try:
            yield srv
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)
            duration = max(1.0, time.monotonic() - srv.created_monotonic)
            try:
                self.delete_server(srv.name)
            finally:
                if ledger is not None:
                    ledger.record_session(
                        server_name=srv.name,
                        role=srv.role,
                        server_type=srv.server_type,
                        location=srv.location,
                        duration_seconds=duration,
                        hourly_eur=srv.hourly_eur,
                    )


def wait_for_ssh(ip: str, timeout: int = 180) -> None:
    """Wait until SSH accepts connections and cloud-init finishes."""
    deadline = time.monotonic() + timeout
    opts = [
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
    ]
    while time.monotonic() < deadline:
        proc = subprocess.run(
            ["ssh", *opts, f"root@{ip}", "cloud-init status --wait >/dev/null 2>&1 || true; echo READY"],
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0 and "READY" in proc.stdout:
            return
        time.sleep(3)
    raise TimeoutError(f"Timed out waiting for SSH on {ip}")


def ssh_run(ip: str, cmd: str, stdin_data: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    opts = [
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "BatchMode=yes",
    ]
    proc = subprocess.run(
        ["ssh", *opts, f"root@{ip}", cmd],
        input=stdin_data,
        text=True,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"SSH command failed ({proc.returncode}) on {ip}:\n{proc.stderr}\n{proc.stdout}")
    return proc


def rsync_push(ip: str, local_dir: Path, remote_dir: str, excludes: list[str] | None = None) -> None:
    ssh_cmd = "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes"
    args = ["rsync", "-az", "--delete", "-e", ssh_cmd]
    for pat in (excludes or []):
        args.extend(["--exclude", pat])
    args.extend([f"{local_dir}/", f"root@{ip}:{remote_dir}/"])
    subprocess.run(args, check=True)


def rsync_pull(ip: str, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    ssh_cmd = "ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes"
    subprocess.run(
        ["rsync", "-az", "-e", ssh_cmd, f"root@{ip}:{remote_dir}/", f"{local_dir}/"],
        check=True,
    )
