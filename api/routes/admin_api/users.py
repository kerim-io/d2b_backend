"""Admin API: user CRUD, search, and the live-map location snapshot.

Static paths (``/users/search``, ``/users/locations``) are declared BEFORE
``/users/{user_id}`` so the path param does not swallow them.
"""

import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_admin_user_api
from api.routes.websocket import publish_admin_event
from db.database import get_async_session
from db.models import CheckIn, CheckInHistory, Follow, User
from services.redis import get_redis

from .schemas import (
    AdminUserCreate,
    AdminUserDetail,
    AdminUserListItem,
    AdminUserUpdate,
    Paginated,
    UserLocationRow,
    UserSummary,
)

router = APIRouter()


def _clean(value: Optional[str]) -> Optional[str]:
    """Normalize text input: strip whitespace, empty string -> None."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


async def _follow_counts(db: AsyncSession, user_ids: List[int]):
    """Batched follower/following counts for a set of user ids."""
    follower_counts: dict = {}
    following_counts: dict = {}
    if not user_ids:
        return follower_counts, following_counts
    res = await db.execute(
        select(Follow.following_id, func.count(Follow.id))
        .where(Follow.following_id.in_(user_ids))
        .group_by(Follow.following_id)
    )
    follower_counts = dict(res.all())
    res = await db.execute(
        select(Follow.follower_id, func.count(Follow.id))
        .where(Follow.follower_id.in_(user_ids))
        .group_by(Follow.follower_id)
    )
    following_counts = dict(res.all())
    return follower_counts, following_counts


async def _build_detail(db: AsyncSession, user_id: int) -> AdminUserDetail:
    """Load a user with its follower/following edges and build the detail DTO.

    Raises 404 if the user does not exist.
    """
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    followers_result = await db.execute(
        select(Follow)
        .options(selectinload(Follow.follower))
        .where(Follow.following_id == user_id)
        .order_by(Follow.created_at.desc())
    )
    followers = followers_result.scalars().all()

    following_result = await db.execute(
        select(Follow)
        .options(selectinload(Follow.following))
        .where(Follow.follower_id == user_id)
        .order_by(Follow.created_at.desc())
    )
    following = following_result.scalars().all()

    return AdminUserDetail.build(user, followers, following)


@router.get("/users", response_model=Paginated[AdminUserListItem])
async def list_users(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    search: str = "",
    db: AsyncSession = Depends(get_async_session),
) -> Paginated[AdminUserListItem]:
    """Paginated user list with optional search + batched follow counts."""
    offset = (page - 1) * per_page

    query = select(User)
    count_query = select(func.count(User.id))

    search = search.strip()
    if search:
        search_filter = (
            User.nickname.ilike(f"%{search}%")
            | User.email.ilike(f"%{search}%")
            | User.first_name.ilike(f"%{search}%")
            | User.last_name.ilike(f"%{search}%")
        )
        query = query.where(search_filter)
        count_query = count_query.where(search_filter)

    total = await db.scalar(count_query) or 0
    pages = (total + per_page - 1) // per_page

    result = await db.execute(
        query.order_by(User.created_at.desc()).offset(offset).limit(per_page)
    )
    users = result.scalars().all()

    user_ids = [u.id for u in users]
    follower_counts, following_counts = await _follow_counts(db, user_ids)

    items = [
        AdminUserListItem.from_user(
            u,
            follower_count=follower_counts.get(u.id, 0),
            following_count=following_counts.get(u.id, 0),
        )
        for u in users
    ]
    return Paginated(items=items, total=total, page=page, pages=pages)


@router.post("/users", response_model=AdminUserDetail, status_code=201)
async def create_user(
    payload: AdminUserCreate,
    db: AsyncSession = Depends(get_async_session),
) -> AdminUserDetail:
    """Create a user with a synthetic apple_user_id (admin-created account)."""
    data = payload.model_dump(exclude_unset=True)
    string_fields = {
        "nickname",
        "email",
        "first_name",
        "last_name",
        "phone",
        "instagram_handle",
        "linkedin_handle",
        "employer",
        "bio",
    }
    for field in string_fields:
        if field in data:
            data[field] = _clean(data[field])

    user = User(apple_user_id=f"admin-{uuid.uuid4().hex}", **data)
    db.add(user)
    await db.commit()
    await db.refresh(user)

    detail = await _build_detail(db, user.id)
    publish_admin_event(
        "entity", {"entity": "user", "op": "create", "id": user.id}
    )
    return detail


@router.get("/users/search", response_model=List[UserSummary])
async def search_users(
    q: str = "",
    db: AsyncSession = Depends(get_async_session),
) -> List[UserSummary]:
    """Autocomplete: match users by id, nickname, email, or name (limit 10)."""
    q = q.strip()
    if not q:
        return []

    search_filter = (
        User.nickname.ilike(f"%{q}%")
        | User.email.ilike(f"%{q}%")
        | User.first_name.ilike(f"%{q}%")
        | User.last_name.ilike(f"%{q}%")
    )
    if q.isdigit():
        search_filter = search_filter | (User.id == int(q))

    result = await db.execute(
        select(User).where(search_filter).order_by(User.nickname).limit(10)
    )
    return [UserSummary.from_user(u) for u in result.scalars().all()]


@router.get("/users/locations", response_model=List[UserLocationRow])
async def user_locations(
    db: AsyncSession = Depends(get_async_session),
) -> List[dict]:
    """Every placeable user for the live map + presence snapshot.

    Placement source, in order of preference:
      - last reported location (heartbeat / location update)
      - latest venue check-in from history, for users who never reported one
    Status: 'live' (Redis alive flag, ~90s heartbeat TTL), 'recent' (activity
    within the last hour), else 'stale'.
    """
    result = await db.execute(select(User))
    all_users = result.scalars().all()
    located = [u for u in all_users if u.last_location_lat is not None]
    missing_ids = [u.id for u in all_users if u.last_location_lat is None]

    # Fallback: latest check-in-history coords for users with no stored location
    fallback: dict = {}
    if missing_ids:
        res = await db.execute(
            select(CheckInHistory)
            .where(CheckInHistory.user_id.in_(missing_ids))
            .order_by(CheckInHistory.user_id, CheckInHistory.checked_in_at.desc())
        )
        for row in res.scalars().all():
            if row.user_id not in fallback:
                fallback[row.user_id] = row

    if not located and not fallback:
        return []

    # Bulk-fetch active check-ins with venue info
    active_checkins_result = await db.execute(
        select(CheckIn).where(CheckIn.is_active == True)  # noqa: E712
    )
    active_checkins = {
        ci.user_id: ci for ci in active_checkins_result.scalars().all()
    }

    # Bulk-check Redis online flags
    mapped_ids = [u.id for u in located] + list(fallback.keys())
    r = await get_redis()
    keys = [f"user:alive:{uid}" for uid in mapped_ids]
    alive_values = await r.mget(keys)
    alive_set = {uid for uid, val in zip(mapped_ids, alive_values) if val}

    now = datetime.now(timezone.utc)

    def status_for(uid: int, last_seen: Optional[datetime]) -> str:
        if uid in alive_set:
            return "live"
        last_seen = _as_utc(last_seen)
        if last_seen and (now - last_seen) <= timedelta(minutes=60):
            return "recent"
        return "stale"

    users_by_id = {u.id: u for u in all_users}
    out: List[dict] = []
    for u in located:
        ci = active_checkins.get(u.id)
        last_seen = _as_utc(u.last_location_update)
        out.append(
            {
                "id": u.id,
                "nickname": u.nickname,
                "profile_pic": u.profile_picture or u.instagram_profile_pic,
                "latitude": u.last_location_lat,
                "longitude": u.last_location_lon,
                "status": status_for(u.id, u.last_location_update),
                "is_online": u.id in alive_set,
                "source": "location",
                "last_seen": last_seen.isoformat() if last_seen else None,
                "venue_name": ci.location_name if ci else None,
                "place_id": ci.place_id if ci else None,
            }
        )
    for uid, hist in fallback.items():
        u = users_by_id[uid]
        ci = active_checkins.get(uid)
        last_seen = _as_utc(hist.checked_in_at)
        out.append(
            {
                "id": u.id,
                "nickname": u.nickname,
                "profile_pic": u.profile_picture or u.instagram_profile_pic,
                "latitude": hist.latitude,
                "longitude": hist.longitude,
                "status": status_for(uid, hist.checked_in_at),
                "is_online": uid in alive_set,
                "source": "checkin",
                "last_seen": last_seen.isoformat() if last_seen else None,
                "venue_name": ci.location_name if ci else hist.venue_name,
                "place_id": ci.place_id if ci else hist.place_id,
            }
        )

    return out


@router.get("/users/{user_id}", response_model=AdminUserDetail)
async def get_user(
    user_id: int,
    db: AsyncSession = Depends(get_async_session),
) -> AdminUserDetail:
    """Full user profile with follower/following edges and last location."""
    return await _build_detail(db, user_id)


@router.patch("/users/{user_id}", response_model=AdminUserDetail)
async def update_user(
    user_id: int,
    payload: AdminUserUpdate,
    db: AsyncSession = Depends(get_async_session),
) -> AdminUserDetail:
    """Apply only the fields present in the request (partial update)."""
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    data = payload.model_dump(exclude_unset=True)
    string_fields = {
        "nickname",
        "email",
        "first_name",
        "last_name",
        "phone",
        "instagram_handle",
        "linkedin_handle",
        "employer",
        "bio",
    }
    for field, value in data.items():
        if field in string_fields:
            value = _clean(value)
        setattr(user, field, value)

    await db.commit()

    detail = await _build_detail(db, user_id)
    publish_admin_event(
        "entity", {"entity": "user", "op": "update", "id": user_id}
    )
    return detail


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_user(
    user_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user_api),
) -> None:
    """Delete a user (cannot delete the acting admin)."""
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot delete yourself")

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    await db.delete(user)
    await db.commit()

    publish_admin_event(
        "entity", {"entity": "user", "op": "delete", "id": user_id}
    )
