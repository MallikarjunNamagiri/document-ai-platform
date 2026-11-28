"""The frontend and backend share one Vercel domain, so vercel.json must send /api/* to FastAPI.
Without it every upload returns the Next.js 404 page."""
import importlib
import json
import re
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
