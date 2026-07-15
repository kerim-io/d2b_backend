"""Unit tests for the admin foundation deliverables (be-foundation).

Covers only the three pieces owned by this layer:
  * api.dependencies.resolve_admin_from_token / get_admin_user_api
  * api.routes.websocket.publish_admin_event
  * api.routes.websocket /ws/admin handshake

Kept deliberately unit-level: no real database, Redis, or app lifespan. The
token decode and user load are stubbed; the WS session factory and resolver are
monkeypatched so the handshake exercises only its own gating logic.
"""

import asyncio
import warnings

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from jose import JWTError
from starlette.websockets import WebSocketDisconnect

import api.dependencies as deps
import api.routes.websocket as ws
from api.routes.websocket import publish_admin_event


# --------------------------------------------------------------------------- #
# Stubs
# --------------------------------------------------------------------------- #

class _FakeUser:
    """Minimal stand-in for db.models.User with the attributes the auth code
    touches."""

    def __init__(self, id=1, is_active=True, is_admin=False):
        self.id = id
        self.is_active = is_active
        self.is_admin = is_admin


class _FakeResult:
    def __init__(self, obj):
        self._obj = obj

    def scalar_one_or_none(self):
        return self._obj


class _FakeSession:
    """Async session whose single query returns a preconfigured user (or None)."""

    def __init__(self, user=None):
        self._user = user

    async def execute(self, *args, **kwargs):
        return _FakeResult(self._user)


class _FakeSessionCtx:
    """Async context manager mimicking create_async_session()."""

    async def __aenter__(self):
        return _FakeSession()

    async def __aexit__(self, *exc):
        return False


def _decode_sub(sub):
    """Build a fake decode_access_token that returns the given sub."""
    return lambda _token: {"sub": str(sub)}


def _decode_raises(_token):
    raise JWTError("bad token")


# --------------------------------------------------------------------------- #
# resolve_admin_from_token
# --------------------------------------------------------------------------- #

def test_resolve_none_token_returns_none():
    result = asyncio.run(
        deps.resolve_admin_from_token(None, _FakeSession(_FakeUser()))
    )
    assert result is None


def test_resolve_garbage_token_returns_none(monkeypatch):
    monkeypatch.setattr(deps, "decode_access_token", _decode_raises)
    result = asyncio.run(
        deps.resolve_admin_from_token("garbage", _FakeSession(_FakeUser()))
    )
    assert result is None


def test_resolve_missing_user_returns_none(monkeypatch):
    monkeypatch.setattr(deps, "decode_access_token", _decode_sub(999))
    result = asyncio.run(
        deps.resolve_admin_from_token("tok", _FakeSession(None))
    )
    assert result is None


def test_resolve_inactive_user_returns_none(monkeypatch):
    monkeypatch.setattr(deps, "decode_access_token", _decode_sub(1))
    result = asyncio.run(
        deps.resolve_admin_from_token("tok", _FakeSession(_FakeUser(is_active=False)))
    )
    assert result is None


def test_resolve_returns_non_admin_user(monkeypatch):
    # A valid, active, non-admin user is returned so callers can decide to 403.
    monkeypatch.setattr(deps, "decode_access_token", _decode_sub(7))
    user = _FakeUser(id=7, is_admin=False)
    result = asyncio.run(deps.resolve_admin_from_token("tok", _FakeSession(user)))
    assert result is user
    assert result.is_admin is False


def test_resolve_returns_admin_user(monkeypatch):
    monkeypatch.setattr(deps, "decode_access_token", _decode_sub(1))
    admin = _FakeUser(id=1, is_admin=True)
    result = asyncio.run(deps.resolve_admin_from_token("tok", _FakeSession(admin)))
    assert result is admin
    assert result.is_admin is True


# --------------------------------------------------------------------------- #
# get_admin_user_api (FastAPI dependency)
# --------------------------------------------------------------------------- #

def _build_api_app(session_user, monkeypatch, decode):
    """Minimal app with one route guarded by get_admin_user_api.

    Overrides get_async_session with a fake session and stubs token decoding —
    main.py's app is intentionally NOT imported (it starts lifespan tasks).
    """
    monkeypatch.setattr(deps, "decode_access_token", decode)

    app = FastAPI()

    async def _fake_session_dep():
        return _FakeSession(session_user)

    app.dependency_overrides[deps.get_async_session] = _fake_session_dep

    @app.get("/whoami")
    async def whoami(user=Depends(deps.get_admin_user_api)):
        return {"id": user.id, "is_admin": user.is_admin}

    return app


def test_api_no_cookie_returns_401(monkeypatch):
    app = _build_api_app(_FakeUser(is_admin=True), monkeypatch, _decode_sub(1))
    client = TestClient(app)
    resp = client.get("/whoami")
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Not authenticated"


def test_api_invalid_token_returns_401(monkeypatch):
    app = _build_api_app(_FakeUser(is_admin=True), monkeypatch, _decode_raises)
    client = TestClient(app)
    client.cookies.set("admin_token", "bad")
    resp = client.get("/whoami")
    assert resp.status_code == 401
    assert resp.json()["detail"] == "Not authenticated"


def test_api_non_admin_returns_403(monkeypatch):
    app = _build_api_app(_FakeUser(id=3, is_admin=False), monkeypatch, _decode_sub(3))
    client = TestClient(app)
    client.cookies.set("admin_token", "ok")
    resp = client.get("/whoami")
    assert resp.status_code == 403
    assert resp.json()["detail"] == "Admin access required"


def test_api_admin_passes_through(monkeypatch):
    app = _build_api_app(_FakeUser(id=9, is_admin=True), monkeypatch, _decode_sub(9))
    client = TestClient(app)
    client.cookies.set("admin_token", "ok")
    resp = client.get("/whoami")
    assert resp.status_code == 200
    assert resp.json() == {"id": 9, "is_admin": True}


# --------------------------------------------------------------------------- #
# publish_admin_event
# --------------------------------------------------------------------------- #

def test_publish_admin_event_no_running_loop_is_silent(monkeypatch):
    calls = []

    async def _spy(message):
        calls.append(message)

    monkeypatch.setattr(ws.manager, "send_to_admins", _spy)

    # Called from a sync context (no running loop): returns silently, schedules
    # nothing, and emits no warning (no coroutine is created).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = publish_admin_event("location", {"user_id": 1})

    assert result is None
    assert calls == []


def test_publish_admin_event_schedules_send(monkeypatch):
    calls = []

    async def _spy(message):
        calls.append(message)

    monkeypatch.setattr(ws.manager, "send_to_admins", _spy)

    async def scenario():
        publish_admin_event("entity", {"entity": "user", "op": "create", "id": 5})
        # Let the fire-and-forget task run.
        for _ in range(5):
            await asyncio.sleep(0)

    asyncio.run(scenario())

    assert len(calls) == 1
    msg = calls[0]
    assert msg["type"] == "entity"
    assert msg["data"] == {"entity": "user", "op": "create", "id": 5}
    assert isinstance(msg["ts"], str) and "T" in msg["ts"]


# --------------------------------------------------------------------------- #
# /ws/admin handshake
# --------------------------------------------------------------------------- #

def _build_ws_app():
    app = FastAPI()
    app.include_router(ws.router)
    return app


def _patch_ws(monkeypatch, resolver):
    """Isolate the handshake from DB: fake session factory + stubbed resolver."""
    monkeypatch.setattr("db.database.create_async_session", lambda: _FakeSessionCtx())
    monkeypatch.setattr(deps, "resolve_admin_from_token", resolver)


def test_ws_admin_denies_without_valid_cookie(monkeypatch):
    async def _deny(token, db):
        return None

    _patch_ws(monkeypatch, _deny)
    client = TestClient(_build_ws_app())

    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws/admin"):
            pass
    assert exc.value.code == 4401


def test_ws_admin_denies_non_admin(monkeypatch):
    async def _non_admin(token, db):
        return _FakeUser(id=2, is_admin=False)

    _patch_ws(monkeypatch, _non_admin)
    client = TestClient(_build_ws_app())

    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws/admin"):
            pass
    assert exc.value.code == 4403


def test_ws_admin_accepts_admin_and_answers_ping(monkeypatch):
    async def _admin(token, db):
        return _FakeUser(id=9, is_admin=True)

    _patch_ws(monkeypatch, _admin)
    client = TestClient(_build_ws_app())

    before = len(ws.manager.admin_connections)
    with client.websocket_connect("/ws/admin") as conn:
        assert conn.receive_json() == {"type": "connected"}
        # By the time "connected" arrives, connect_admin has tracked the socket.
        assert len(ws.manager.admin_connections) == before + 1

        conn.send_text("ping")
        assert conn.receive_json() == {"type": "pong"}

        conn.send_json({"type": "ping"})
        assert conn.receive_json() == {"type": "pong"}
