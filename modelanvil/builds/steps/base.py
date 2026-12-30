"""What the runner needs to know about a step (docs/decisions/006-one-object-for-each-build-step.md)."""


class Step:
    """One kind of step of a model build. It keeps nothing itself: everything is saved in the build, so another process can carry it on."""
    id = ''
    title = ''
    own_title = ''  # in a build from the person's own rows, when it differs
    preview_title = ''  # for a job that gets no score, when it differs
    heavy = False  # asks models many questions, so only a runner does it, never a web request that reads the build

    def run(self, build, ctx):
        """Do one unit of work and move the build on.

        ``StepError`` stops the build and says why. ``Paused`` makes it wait and carry on by itself."""
        raise NotImplementedError

    def works_elsewhere(self, build):
        """Whether another process goes on working on this step between two passes of the runner."""
        return False

    def try_again(self, build):
        """Forget what must not be used again when a build that failed on this step carries on."""

    def cancel(self, build):
        """Stop what this step started and what would otherwise outlive a cancelled build."""
