"""Run a ModelAnvil worker from operator-provisioned container or batch-job environment.

``MODELANVIL_WORKER_MODE=agent`` (the default) runs the outbound HTTP agent, which has no
database access. ``database`` runs the full worker against the installation's database and
artifact storage, which training needs; the operator provides those settings through a
Kubernetes Secret or a Slurm env file inside their own cluster.
"""
import os
import sys


def command(environ):
    mode = environ.get("MODELANVIL_WORKER_MODE", "agent")
    if mode == "database":
        argv = ["manage.py", "run_worker", "--worker-id", environ["MODELANVIL_WORKER_ID"]]
        profile = environ.get("MODELANVIL_WORKER_PROFILE")
        return argv + (["--profile", profile] if profile else ["--executor", environ["MODELANVIL_WORKER_EXECUTOR"]])
    if mode != "agent":
        raise SystemExit("MODELANVIL_WORKER_MODE must be agent or database.")
    return [
        "--endpoint", environ["MODELANVIL_WORKER_ENDPOINT"],
        "--worker-id", environ["MODELANVIL_WORKER_ID"],
        "--pool", environ["MODELANVIL_WORKER_POOL"],
        "--executor", environ["MODELANVIL_WORKER_EXECUTOR"],
        "--result-egress", environ["MODELANVIL_RESULT_EGRESS"],
    ]


def main():
    argv = command(os.environ)
    if argv[0] == "manage.py":
        os.environ.setdefault("DJANGO_SETTINGS_MODULE", "modelanvil.settings")
        from django.core.management import execute_from_command_line
        execute_from_command_line(argv)
        return 0
    from modelanvil.worker_agent import main as agent_main
    return agent_main(argv)


if __name__ == "__main__":
    sys.exit(main())
