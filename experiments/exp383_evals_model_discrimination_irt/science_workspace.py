"""Native harness wrapper: expose declared solver inputs in the actual shell cwd.

TaskCompendium installs worker resources at /<resource.path>. This wrapper adds
verified cwd aliases rather than moving/changing inputs or exposing verifier data.
All setup code is authored harness code and executes only inside the actor.
"""

import base64
import hashlib
import json
from dataclasses import dataclass

from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.core import HarnessContext, ModelSession
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import ContextRecovery, RolloutLimits
from shellbox.backends.iris.machine import IrisMachineFactory
from shellbox.machine import Command
from taskcompendium.models import TaskSpec

STAGE = """import hashlib,json,os
from pathlib import Path
payload=json.loads(__import__('sys').stdin.read())
for entry in payload:
    src=Path(entry['source']);dst=Path.cwd()/entry['relative']
    assert src.is_file(), 'declared solver input missing'
    assert hashlib.sha256(src.read_bytes()).hexdigest()==entry['sha256'], 'solver input changed'
    if src!=dst:
        dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists() and not dst.is_symlink():
            dst.symlink_to(src)
    assert dst.is_file(), 'solver input not reachable from cwd'
    assert hashlib.sha256(dst.read_bytes()).hexdigest()==entry['sha256'], 'cwd alias differs'
print('solver-workspace-verified',len(payload))
"""


@dataclass(frozen=True)
class WorkspaceHarness:
    """Bind and hash-check every declared worker input before any model request."""

    inner: ShellHarness
    context_recovery = ContextRecovery.NEVER

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        self.inner.check(task, limits)
        if "shell" not in task.environment_requirements.capabilities:
            raise ValueError("This study requires a real solver shell")

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        if context.machine is None:
            raise ValueError("Missing solver machine")
        entries = [
            {
                "source": "/" + r.path,
                "relative": r.path,
                "sha256": hashlib.sha256(base64.b64decode(r.source.content_base64)).hexdigest(),
            }
            for r in context.task.resources.worker
        ]
        result = await context.machine.run(
            Command(("python3", "-c", STAGE), stdin=json.dumps(entries).encode(), timeout=30.0)
        )
        if result.exit_code != 0:
            raise RuntimeError("Solver-visible workspace validation failed: " + result.stderr.decode(errors="replace"))
        await self.inner.run(context, session)


def engine_for(factory: IrisMachineFactory) -> RolloutEngine:
    """Use the exposed native harness API, not runtime patches of library methods."""
    return RolloutEngine(
        {factory.backend.value: factory}, {"tools": WorkspaceHarness(ShellHarness(command_timeout=60.0))}
    )
