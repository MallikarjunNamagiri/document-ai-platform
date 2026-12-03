"""The frontend and backend share one Vercel domain, so vercel.json must send /api/* to FastAPI.
Without it every upload returns the Next.js 404 page."""
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent


def _config() -> dict:
    path = REPO / "vercel.json"
    assert path.is_file(), "vercel.json is missing: Vercel would deploy only the frontend"
    return json.loads(path.read_text(encoding="utf-8"))


def _service_for(url_path: str) -> str:
    """Vercel applies the first matching rewrite."""
    for rule in _config()["rewrites"]:
        if re.fullmatch(rule["source"], url_path):
            return rule["destination"]["service"]
    raise AssertionError(f"no rewrite matches {url_path}")


def test_api_requests_go_to_the_backend_and_pages_to_the_frontend():
    assert _service_for("/api/upload") == "backend"
    assert _service_for("/api/chat/stream") == "backend"
    assert _service_for("/") == "frontend"


def test_services_point_at_the_real_project_folders():
    services = _config()["services"]
    assert services["frontend"]["framework"] == "nextjs"
    assert (REPO / services["frontend"]["root"] / "package.json").is_file()
    assert services["backend"]["framework"] == "fastapi"
    assert (REPO / services["backend"]["root"] / "requirements.txt").is_file()


def test_backend_entrypoint_serves_the_upload_route_with_its_api_prefix():
    module_name, attribute = _config()["services"]["backend"]["entrypoint"].split(":")
    app = getattr(importlib.import_module(module_name), attribute)
    assert "post" in app.openapi()["paths"]["/api/upload"]


def test_no_top_level_keys_that_vercel_rejects_alongside_services():
    rejected = {"functions", "framework", "installCommand", "buildCommand", "devCommand", "outputDirectory"}
    assert not rejected & _config().keys()


def _hf_paths_after_booting_the_app(vercel: bool) -> list[str]:
    """Fresh interpreter: huggingface_hub reads its cache locations once, at import time."""
    env = {k: v for k, v in os.environ.items() if k not in ("VERCEL", "HF_HOME", "HF_XET_CACHE", "HF_HUB_CACHE")}
    if vercel:
        env["VERCEL"] = "1"
    code = (
        "import src.main\n"
        "from huggingface_hub import constants as c\n"
        "print(c.HF_HOME); print(c.HF_HUB_CACHE); print(c.HF_XET_CACHE)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO / "backend", env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-1500:]
    return [Path(line).as_posix() for line in result.stdout.splitlines()[-3:]]


def test_on_vercel_model_downloads_only_write_under_tmp():
    # Everything outside /tmp is read-only there, so the embedding model download fails.
    for path in _hf_paths_after_booting_the_app(vercel=True):
        assert path.startswith("/tmp/"), path


def test_off_vercel_the_default_model_cache_is_left_alone():
    for path in _hf_paths_after_booting_the_app(vercel=False):
        assert not path.startswith("/tmp/"), path
