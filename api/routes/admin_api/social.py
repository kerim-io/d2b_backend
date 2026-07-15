"""Admin JSON API: follows + check-ins.

Auth is enforced at the package router level (see __init__.py) — endpoints here
never re-check it. Response models are declared inline per repo convention; field
names mirror admin-ui/src/api/types.ts (FollowRow, FollowCreate, CheckinRow).
"""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload

from api.routes.websocket import publish_admin_event
from db.database import get_async_session
from db.models import CheckIn, Follow, User
from sqlalchemy.ext.asyncio import AsyncSession

from .schemas import Paginated, UserSummary

router = APIRouter()


# ---------------------------------------------------------------------------
# Response models (mirror admin-ui/src/api/types.ts)
# ---------------------------------------------------------------------------

class FollowRow(BaseModel):
    id: int
    follower: UserSummary
    following: UserSummary
    is_sharing_location: bool
    close_friend_status: str
    created_at: Optional[datetime] = None


class FollowCreate(BaseModel):
    follower_id: int
    following_id: int


class CheckinRow(BaseModel):
    id: int
    user: UserSummary
    place_id: Optional[str] = None
    venue_name: Optional[str] = None
    latitude: float
    longitude: float
    is_active: bool
    created_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None


def _follow_row(follow: Follow) -> FollowRow:
    return FollowRow(
        id=follow.id,
        follower=UserSummary.from_user(follow.follower),
        following=UserSummary.from_user(follow.following),
        is_sharing_location=follow.is_sharing_location,
        close_friend_status=str(follow.close_friend_status),
        created_at=follow.created_at,
    )


# ---------------------------------------------------------------------------
# Follows
# ---------------------------------------------------------------------------

@router.get("/follows", response_model=Paginated[FollowRow])
async def list_follows(
    page: int = 1,
    per_page: int = 20,
    db: AsyncSession = Depends(get_async_session),
):
    """Paginated follow edges, newest first, with both users embedded."""
    page = max(page, 1)
    per_page = max(1, min(per_page, 100))
    offset = (page - 1) * per_page

    total = await db.scalar(select(func.count(Follow.id))) or 0
    result = await db.execute(
        select(Follow)
        .options(selectinload(Follow.follower), selectinload(Follow.following))
        .order_by(Follow.created_at.desc(), Follow.id.desc())
        .offset(offset)
        .limit(per_page)
    )
    follows = result.scalars().all()

    return Paginated[FollowRow](
        items=[_follow_row(f) for f in follows],
        total=total,
        page=page,
        pages=(total + per_page - 1) // per_page,
    )


@router.post("/follows", response_model=FollowRow, status_code=status.HTTP_201_CREATED)
async def create_follow(
    body: FollowCreate,
    db: AsyncSession = Depends(get_async_session),
):
    """Create a follow edge. 400 self-follow, 404 unknown user, 409 duplicate."""
    if body.follower_id == body.following_id:
        raise HTTPException(status_code=400, detail="A user cannot follow themselves")

    result = await db.execute(
        select(User).where(User.id.in_([body.follower_id, body.following_id]))
    )
    users = {u.id: u for u in result.scalars().all()}
    follower = users.get(body.follower_id)
    following = users.get(body.following_id)
    if not follower or not following:
        raise HTTPException(status_code=404, detail="Follower or following user not found")

    existing = await db.execute(
        select(Follow).where(
            Follow.follower_id == body.follower_id,
            Follow.following_id == body.following_id,
        )
    )
    if existing.scalars().first():
        raise HTTPException(status_code=409, detail="That follow already exists")

    follow = Follow(follower_id=body.follower_id, following_id=body.following_id)
    db.add(follow)
    await db.commit()
    await db.refresh(follow)

    publish_admin_event("entity", {
        "entity": "follow",
        "op": "create",
        "id": follow.id,
        "user_ids": [body.follower_id, body.following_id],
    })

    return FollowRow(
        id=follow.id,
        follower=UserSummary.from_user(follower),
        following=UserSummary.from_user(following),
        is_sharing_location=follow.is_sharing_location,
        close_friend_status=str(follow.close_friend_status),
        created_at=follow.created_at,
    )


@router.delete("/follows/{follow_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_follow(
    follow_id: int,
    db: AsyncSession = Depends(get_async_session),
):
    """Delete a follow edge. 404 if missing."""
    result = await db.execute(select(Follow).where(Follow.id == follow_id))
    follow = result.scalar_one_or_none()
    if not follow:
        raise HTTPException(status_code=404, detail="Follow not found")

    user_ids = [follow.follower_id, follow.following_id]
    await db.delete(follow)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "follow",
        "op": "delete",
        "id": follow_id,
        "user_ids": user_ids,
    })

    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Check-ins
# ---------------------------------------------------------------------------

@router.get("/checkins", response_model=Paginated[CheckinRow])
async def list_checkins(
    page: int = 1,
    per_page: int = 20,
    active_only: bool = False,
    db: AsyncSession = Depends(get_async_session),
):
    """Paginated check-ins, newest first, with the user embedded."""
    page = max(page, 1)
    per_page = max(1, min(per_page, 100))
    offset = (page - 1) * per_page

    count_query = select(func.count(CheckIn.id))
    query = select(CheckIn).options(selectinload(CheckIn.user))
    if active_only:
        count_query = count_query.where(CheckIn.is_active == True)  # noqa: E712
        query = query.where(CheckIn.is_active == True)  # noqa: E712

    total = await db.scalar(count_query) or 0
    result = await db.execute(
        query.order_by(CheckIn.created_at.desc(), CheckIn.id.desc())
        .offset(offset)
        .limit(per_page)
    )
    checkins = result.scalars().all()

    items = [
        CheckinRow(
            id=ci.id,
            user=UserSummary.from_user(ci.user),
            place_id=ci.place_id,
            venue_name=ci.location_name,
            latitude=ci.latitude,
            longitude=ci.longitude,
            is_active=bool(ci.is_active),
            created_at=ci.created_at,
            last_seen_at=ci.last_seen_at,
        )
        for ci in checkins
    ]

    return Paginated[CheckinRow](
        items=items,
        total=total,
        page=page,
        pages=(total + per_page - 1) // per_page,
    )


@router.delete("/checkins/{checkin_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_checkin(
    checkin_id: int,
    db: AsyncSession = Depends(get_async_session),
):
    """Delete a check-in. 404 if missing."""
    result = await db.execute(select(CheckIn).where(CheckIn.id == checkin_id))
    checkin = result.scalar_one_or_none()
    if not checkin:
        raise HTTPException(status_code=404, detail="Check-in not found")

    user_id = checkin.user_id
    await db.delete(checkin)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "checkin",
        "op": "delete",
        "id": checkin_id,
        "user_ids": [user_id],
    })

    return Response(status_code=status.HTTP_204_NO_CONTENT)
