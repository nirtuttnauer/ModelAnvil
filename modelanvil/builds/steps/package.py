from __future__ import annotations

from modelanvil.builds import progress
from modelanvil.builds.steps.base import Step


class Package(Step):
    """Nothing to do yet: the model answers as trained."""
    id = 'package'
    title = 'Package'

    def run(self, build, ctx):
        progress.move_on(build, 'package', 'skipped', 'It answers from this computer as trained. Export a smaller file from Models when you need one for another device.')
