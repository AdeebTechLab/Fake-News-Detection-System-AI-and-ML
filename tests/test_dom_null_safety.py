"""Regression guard: "Cannot set properties of null (setting 'hidden')".

Cause: a browser holding cached HTML from an older build while loading
newer JS that referenced sections the old HTML did not have yet (the
overall banner).  Fixes guarded here: null-safe byId()/setHidden(),
every JS id exists in the template, and cache-busting asset URLs.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent
JS = (ROOT / "static/js/app.js").read_text(encoding="utf-8")
HTML = (ROOT / "templates/index.html").read_text(encoding="utf-8")


def test_no_raw_hidden_assignments_outside_helper():
    offenders = [line for line in JS.splitlines()
                 if ".hidden =" in line
                 and "node.hidden = Boolean(value)" not in line]
    assert offenders == []


def test_no_direct_get_element_by_id_outside_helper():
    # Only the byId() helper itself may call document.getElementById.
    assert JS.count("document.getElementById") == 1
    assert "function byId(id)" in JS
    assert "function setHidden(node, value)" in JS


def test_every_js_id_exists_in_template():
    js_ids = set(re.findall(r'byId\("([^"]+)"\)', JS))
    html_ids = set(re.findall(r'id="([^"]+)"', HTML))
    assert js_ids <= html_ids, sorted(js_ids - html_ids)


def test_assets_are_cache_busted_and_page_not_cached():
    from app import create_app
    app = create_app(evidence=False)
    app.config["TESTING"] = True
    response = app.test_client().get("/")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    assert "js/app.js?v=" in body
    assert "css/style.css?v=" in body
    assert response.headers.get("Cache-Control") == "no-cache"
