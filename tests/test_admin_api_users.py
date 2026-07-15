"""Tests for the admin JSON API user + stats endpoints.

Scope: api/routes/admin_api/users.py and stats.py (owned by be-api-users).
Builds a standalone FastAPI app around the admin_api router — never main.py's
app, to avoid lifespan/Redis side effects. Backed by an in-memory SQLite
database (only the four tables these endpoints touch are created; the rest of
the schema uses Postgres-only column types). Redis and the WS publish hook are
stubbed/spied via monkeypatch.
"""

from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.dependencies import get_admin_user_api
from core.config import settings
from db.database import Base, get_async_session
from db.models import CheckIn, CheckInHistory, Follow, User

pytestmark = pytest.mark.asyncio

NOW = datetime.now(timezone.utc)


def _make_user(**kwargs) -> User:
    """User with sensible non-null defaults for the required flag columns."""
    defaults = dict(
        is_active=True,
        is_admin=False,
        can_post=False,
        is_private=False,
        instagram_verified=False,
        phone_visible=False,
        email_visible=False,
    )
    defaults.update(kwargs)
    return User(**defaults)


class Ctx:
    """Bundle passed to tests: the HTTP client, seeding session maker,
    the acting admin's id, and the recorded WS publish events."""

    def __init__(self, client, session_maker, admin_id, events):
        self.client = client
        self.session_maker = session_maker
        self.admin_id = admin_id
        self.events = events


@pytest_asyncio.fixture
async def ctx(monkeypatch):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    # Every table except anonymous_locations, which uses the Postgres-only
    # UUID column type and won't compile on SQLite. The endpoints under test
    # need users/follows/check_ins/check_in_history directly, plus bounces/
    # places for the /stats counts and the User delete cascade.
    tables = [
        t for t in Base.metadata.sorted_tables if t.name != "anonymous_locations"
    ]
    async with engine.begin() as conn:
        await conn.run_sync(lambda c: Base.metadata.create_all(c, tables=tables))

    session_maker = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_maker() as s:
        admin = _make_user(
            apple_user_id="admin-root",
            nickname="root",
            email="root@admin.test",
            first_name="Root",
            last_name="Admin",
            is_admin=True,
            created_at=NOW,
        )
        s.add(admin)
        await s.commit()
        await s.refresh(admin)
        admin_id = admin.id

    async def override_session():
        async with session_maker() as session:
            yield session

    app = FastAPI()
    # Imported here so the router is assembled after our stubs are in place.
    from api.routes.admin_api import router

    app.include_router(router)
    app.dependency_overrides[get_async_session] = override_session
    app.dependency_overrides[get_admin_user_api] = lambda: admin

    events = []

    def _spy_publish(event_type, data):
        events.append((event_type, data))

    monkeypatch.setattr(
        "api.routes.admin_api.users.publish_admin_event", _spy_publish
    )

    class _StubRedis:
        async def mget(self, keys):
            return [None] * len(keys)

    async def _stub_get_redis():
        return _StubRedis()

    monkeypatch.setattr("api.routes.admin_api.users.get_redis", _stub_get_redis)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield Ctx(client, session_maker, admin_id, events)

    await engine.dispose()


async def _seed_users(session_maker, specs):
    """Seed a batch of users; returns their ids in the order given."""
    ids = []
    async with session_maker() as s:
        objs = [_make_user(**spec) for spec in specs]
        s.add_all(objs)
        await s.commit()
        for o in objs:
            await s.refresh(o)
            ids.append(o.id)
    return ids


async def _seed_follow(session_maker, follower_id, following_id, **kwargs):
    async with session_maker() as s:
        f = Follow(follower_id=follower_id, following_id=following_id, **kwargs)
        s.add(f)
        await s.commit()
        await s.refresh(f)
        return f.id


# ---------------------------------------------------------------------------
# stats / me / config
# ---------------------------------------------------------------------------

async def test_me_returns_overridden_admin(ctx):
    resp = await ctx.client.get("/admin/api/me")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == ctx.admin_id
    assert body["is_admin"] is True
    assert body["name"] == "Root Admin"


async def test_config_returns_maps_key(ctx):
    resp = await ctx.client.get("/admin/api/config")
    assert resp.status_code == 200
    assert resp.json() == {"google_maps_api_key": settings.GOOGLE_MAPS_API_KEY}


async def test_stats_returns_eight_counts(ctx):
    await _seed_users(
        ctx.session_maker,
        [
            dict(apple_user_id="u-a", nickname="a", created_at=NOW),
            dict(apple_user_id="u-b", nickname="b", created_at=NOW),
        ],
    )
    resp = await ctx.client.get("/admin/api/stats")
    assert resp.status_code == 200
    body = resp.json()
    expected_keys = {
        "users",
        "checkins",
        "bounces",
        "places",
        "follows",
        "active_checkins",
        "active_bounces",
        "recent_users",
    }
    assert set(body) == expected_keys
    # admin + 2 seeded
    assert body["users"] == 3
    assert body["recent_users"] == 3


# ---------------------------------------------------------------------------
# users list
# ---------------------------------------------------------------------------

async def test_users_list_envelope_and_pagination(ctx):
    await _seed_users(
        ctx.session_maker,
        [
            dict(apple_user_id=f"u-{i}", nickname=f"user{i}", created_at=NOW)
            for i in range(5)
        ],
    )
    resp = await ctx.client.get("/admin/api/users?page=1&per_page=3")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"items", "total", "page", "pages"}
    assert body["total"] == 6  # admin + 5
    assert body["page"] == 1
    assert body["pages"] == 2
    assert len(body["items"]) == 3
    # list-item DTO shape
    item = body["items"][0]
    for key in (
        "id",
        "is_active",
        "is_admin",
        "instagram_handle",
        "follower_count",
        "following_count",
        "created_at",
    ):
        assert key in item


async def test_users_list_search_filter(ctx):
    await _seed_users(
        ctx.session_maker,
        [
            dict(apple_user_id="u-alice", nickname="alice", created_at=NOW),
            dict(apple_user_id="u-bob", nickname="bob", created_at=NOW),
        ],
    )
    resp = await ctx.client.get("/admin/api/users?search=alic")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 1
    assert body["items"][0]["nickname"] == "alice"


async def test_users_list_follow_counts(ctx):
    a, b, c = await _seed_users(
        ctx.session_maker,
        [
            dict(apple_user_id="u-a", nickname="a", created_at=NOW),
            dict(apple_user_id="u-b", nickname="b", created_at=NOW),
            dict(apple_user_id="u-c", nickname="c", created_at=NOW),
        ],
    )
    # a follows b and c; c follows a  -> a: 2 following, 1 follower
    await _seed_follow(ctx.session_maker, a, b)
    await _seed_follow(ctx.session_maker, a, c)
    await _seed_follow(ctx.session_maker, c, a)

    resp = await ctx.client.get("/admin/api/users?search=a&per_page=100")
    body = resp.json()
    row = next(r for r in body["items"] if r["id"] == a)
    assert row["following_count"] == 2
    assert row["follower_count"] == 1


# ---------------------------------------------------------------------------
# users search
# ---------------------------------------------------------------------------

async def test_users_search_by_name_and_id(ctx):
    ids = await _seed_users(
        ctx.session_maker,
        [dict(apple_user_id="u-zoe", nickname="zoe", created_at=NOW)],
    )
    resp = await ctx.client.get("/admin/api/users/search?q=zoe")
    assert resp.status_code == 200
    assert any(u["nickname"] == "zoe" for u in resp.json())

    # digit query matches by id
    resp = await ctx.client.get(f"/admin/api/users/search?q={ids[0]}")
    assert any(u["id"] == ids[0] for u in resp.json())

    # empty query -> empty list
    resp = await ctx.client.get("/admin/api/users/search?q=")
    assert resp.json() == []


# ---------------------------------------------------------------------------
# create / patch / delete round-trip + publish spy
# ---------------------------------------------------------------------------

async def test_create_user_synthetic_apple_id_and_event(ctx):
    resp = await ctx.client.post(
        "/admin/api/users",
        json={"nickname": "created", "email": "c@x.test", "can_post": True},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["apple_user_id"].startswith("admin-")
    assert body["nickname"] == "created"
    assert body["can_post"] is True
    assert body["followers"] == []
    assert body["following"] == []
    assert ("entity", {"entity": "user", "op": "create", "id": body["id"]}) in ctx.events


async def test_patch_exclude_unset_and_empty_string(ctx):
    (uid,) = await _seed_users(
        ctx.session_maker,
        [
            dict(
                apple_user_id="u-p",
                nickname="patchme",
                email="keep@x.test",
                bio="original bio",
                can_post=True,
                created_at=NOW,
            )
        ],
    )
    # Send only nickname + empty bio; email/can_post must be untouched.
    resp = await ctx.client.patch(
        f"/admin/api/users/{uid}",
        json={"nickname": "patched", "bio": ""},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["nickname"] == "patched"
    assert body["bio"] is None  # empty string cleaned to None
    assert body["email"] == "keep@x.test"  # untouched
    assert body["can_post"] is True  # untouched
    assert ("entity", {"entity": "user", "op": "update", "id": uid}) in ctx.events


async def test_delete_user_then_404_and_event(ctx):
    (uid,) = await _seed_users(
        ctx.session_maker,
        [dict(apple_user_id="u-del", nickname="delme", created_at=NOW)],
    )
    resp = await ctx.client.delete(f"/admin/api/users/{uid}")
    assert resp.status_code == 204
    assert ("entity", {"entity": "user", "op": "delete", "id": uid}) in ctx.events

    resp = await ctx.client.get(f"/admin/api/users/{uid}")
    assert resp.status_code == 404


async def test_delete_self_forbidden(ctx):
    resp = await ctx.client.delete(f"/admin/api/users/{ctx.admin_id}")
    assert resp.status_code == 400
    # no delete event fired
    assert not any(
        e[1].get("op") == "delete" and e[1].get("id") == ctx.admin_id
        for e in ctx.events
    )


# ---------------------------------------------------------------------------
# detail
# ---------------------------------------------------------------------------

async def test_detail_follow_edges_and_last_location(ctx):
    subject, follower, followee = await _seed_users(
        ctx.session_maker,
        [
            dict(
                apple_user_id="u-subj",
                nickname="subject",
                last_location_lat=25.76,
                last_location_lon=-80.19,
                last_location_update=NOW,
                created_at=NOW,
            ),
            dict(apple_user_id="u-flwr", nickname="follower", created_at=NOW),
            dict(apple_user_id="u-flwe", nickname="followee", created_at=NOW),
        ],
    )
    # follower -> subject (a follower edge); subject -> followee (a following edge)
    await _seed_follow(
        ctx.session_maker, follower, subject, is_sharing_location=True
    )
    await _seed_follow(
        ctx.session_maker, subject, followee, close_friend_status="accepted"
    )

    resp = await ctx.client.get(f"/admin/api/users/{subject}")
    assert resp.status_code == 200
    body = resp.json()

    assert body["last_location"] == {
        "latitude": 25.76,
        "longitude": -80.19,
        "updated_at": body["last_location"]["updated_at"],
    }
    assert body["last_location"]["updated_at"] is not None

    assert len(body["followers"]) == 1
    edge = body["followers"][0]
    assert edge["user"]["nickname"] == "follower"
    assert edge["is_sharing_location"] is True
    assert set(edge) == {
        "follow_id",
        "user",
        "created_at",
        "is_sharing_location",
        "close_friend_status",
    }

    assert len(body["following"]) == 1
    assert body["following"][0]["user"]["nickname"] == "followee"
    assert body["following"][0]["close_friend_status"] == "accepted"


async def test_detail_last_location_null(ctx):
    (uid,) = await _seed_users(
        ctx.session_maker,
        [dict(apple_user_id="u-noloc", nickname="noloc", created_at=NOW)],
    )
    resp = await ctx.client.get(f"/admin/api/users/{uid}")
    assert resp.status_code == 200
    assert resp.json()["last_location"] is None


# ---------------------------------------------------------------------------
# locations
# ---------------------------------------------------------------------------

async def test_locations_stale_from_last_location(ctx):
    (uid,) = await _seed_users(
        ctx.session_maker,
        [
            dict(
                apple_user_id="u-loc",
                nickname="located",
                last_location_lat=25.5,
                last_location_lon=-80.1,
                last_location_update=NOW - timedelta(hours=2),
                created_at=NOW,
            )
        ],
    )
    resp = await ctx.client.get("/admin/api/users/locations")
    assert resp.status_code == 200
    rows = resp.json()
    row = next(r for r in rows if r["id"] == uid)
    assert row["status"] == "stale"  # no redis alive flag, older than 60min
    assert row["source"] == "location"
    assert row["is_online"] is False
    assert row["latitude"] == 25.5


async def test_locations_checkin_fallback(ctx):
    (uid,) = await _seed_users(
        ctx.session_maker,
        [dict(apple_user_id="u-ci", nickname="checked", created_at=NOW)],
    )
    async with ctx.session_maker() as s:
        s.add(
            CheckInHistory(
                user_id=uid,
                place_id="place-xyz",
                venue_name="The Venue",
                latitude=26.0,
                longitude=-80.3,
                checked_in_at=NOW - timedelta(hours=3),
            )
        )
        await s.commit()

    resp = await ctx.client.get("/admin/api/users/locations")
    rows = resp.json()
    row = next(r for r in rows if r["id"] == uid)
    assert row["source"] == "checkin"
    assert row["venue_name"] == "The Venue"
    assert row["place_id"] == "place-xyz"
    assert row["latitude"] == 26.0
    assert row["status"] == "stale"
