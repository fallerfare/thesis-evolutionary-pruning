import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs the real Qwen2.5-0.5B checkpoint/GPU")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("EVOHYBRID_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="set EVOHYBRID_SLOW=1 to run real-checkpoint tests")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
