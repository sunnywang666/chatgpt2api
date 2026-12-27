"""Keep tests away from the checkout's persisted provider data by default."""
import atexit
import os
import tempfile


if not os.environ.get("PROVIDER_DATA_DIR"):
    _provider_data = tempfile.TemporaryDirectory(prefix="chatgpt2api-test-data-")
    os.environ["PROVIDER_DATA_DIR"] = _provider_data.name
    atexit.register(_provider_data.cleanup)
