from __future__ import annotations

from modelanvil.builds import progress
from modelanvil.builds.steps.base import Step


class Approve(Step):
    """A person checks the blind test, unless the build was started without a review."""
    id = 'approve'
    title = 'Approve test cases'

    def run(self, build, ctx):
        if build.review == 'skip':
            progress.move_on(build, 'approve', 'skipped', 'The test was approved before.' if build.test_version_id else 'Review was skipped when the build started.')
        elif build.approved_at:
            progress.approve(build)
        else:
            progress.mark(build, 'approve', 'waiting', 'Check the blind test cases, then approve.' + (' Training examples are written meanwhile.' if progress.tests_first(build) else ''))
            build.status = 'waiting'
