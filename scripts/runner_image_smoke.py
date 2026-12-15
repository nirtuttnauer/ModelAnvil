"""In-image runner smoke test: load a trusted executor and mock one claim."""
import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from modelanvil.worker_agent import RemoteWorkerAgent, load_executor, main


def run():
    # No database/Django executor is implicitly selected by the outbound agent.
    try:
        load_executor("modelanvil.runners.training.executor:training_worker_executor")
    except ValueError:
        pass
    else:
        raise AssertionError("The runner image unexpectedly loaded the database executor")

    executor = load_executor("modelanvil.worker_agent:detect_hardware_capabilities")
    assert callable(executor)
    claims = []

    def post(_agent, operation, payload):
        assert operation == "claim/"
        claims.append(payload)
        return {"claimed": False}

    output = io.StringIO()
    environment = {
        "MODELANVIL_WORKER_TOKEN": "mkw_" + "a" * 43,
        "MODELANVIL_WORKER_ID": "7",
        "MODELANVIL_POOL": "smoke",
        "MODELANVIL_EXECUTOR": "modelanvil.worker_agent:detect_hardware_capabilities",
    }
    with patch.dict(os.environ, environment, clear=True), \
            patch.object(RemoteWorkerAgent, "_post", post), \
            redirect_stdout(output), redirect_stderr(io.StringIO()):
        code = main(["--endpoint", "https://control.example", "--once"])
    assert code == 0, code
    assert claims == [{"worker_id": 7, "pool": "smoke"}], claims
    assert json.loads(output.getvalue()) == {"claimed": False}
    print("runner image smoke: executor loaded; mocked claim completed")


if __name__ == "__main__":
    run()
