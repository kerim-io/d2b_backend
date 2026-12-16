"""Route-table assertions for the admin ML API: the new endpoints exist on
the real app, the public forecast route is untouched, and the package-level
admin guard covers the ML routes. Imports main only — no DB, no TestClient."""

import api.dependencies
import main

EXPECTED_ML_ROUTES = [
    ("/admin/api/ml/status", "GET"),
    ("/admin/api/ml/users/{user_id}/connections", "GET"),
    ("/admin/api/ml/pair", "GET"),
    ("/admin/api/ml/users/{user_id}/insights", "GET"),
    ("/admin/api/ml/venues/search", "GET"),
    ("/admin/api/ml/venues/{place_id}/forecast", "GET"),
    ("/admin/api/ml/simulate", "POST"),
]


def _route_table():
    return {
        (route.path, method)
        for route in main.app.routes
        for method in (getattr(route, "methods", None) or ())
    }


def test_ml_routes_registered():
    table = _route_table()
    for path, method in EXPECTED_ML_ROUTES:
        assert (path, method) in table, f"missing {method} {path}"


def test_public_forecast_unchanged():
    assert ("/venues/forecast", "GET") in _route_table()


def test_ml_routes_admin_guarded():
    route = next(
        r for r in main.app.routes
        if getattr(r, "path", None) == "/admin/api/ml/status"
    )
    assert any(
        dep.call is api.dependencies.get_admin_user_api
        for dep in route.dependant.dependencies
    )
