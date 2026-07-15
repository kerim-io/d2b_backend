"""Admin JSON API: bounces, places, featured venues.

Auth is enforced at the package router level (see __init__.py) — endpoints here
never re-check it. Response models are declared inline per repo convention; field
names mirror admin-ui/src/api/types.ts (BounceRow, BounceDetail, PlaceRow,
FeaturedRow, GooglePlaceResult, ...).
"""

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.routes.websocket import publish_admin_event
from db.database import get_async_session
from db.models import (
    Bounce,
    BounceAttendee,
    BounceInvite,
    FeaturedPlace,
    Place,
)
from services.places import get_place_with_photos, google_text_search

from .schemas import Paginated, UserSummary

router = APIRouter()


# ---------------------------------------------------------------------------
# Response models (mirror admin-ui/src/api/types.ts)
# ---------------------------------------------------------------------------

class BounceRow(BaseModel):
    id: int
    creator: UserSummary
    venue_name: str
    venue_address: Optional[str] = None
    latitude: float
    longitude: float
    place_id: Optional[str] = None
    status: str
    is_public: bool
    is_now: bool
    message: Optional[str] = None
    bounce_time: Optional[datetime] = None
    created_at: Optional[datetime] = None
    invite_count: int


class BounceInviteRow(BaseModel):
    id: int
    user: UserSummary
    status: str
    created_at: Optional[datetime] = None


class BounceAttendeeRow(BaseModel):
    id: int
    user: UserSummary
    joined_at: Optional[datetime] = None
    last_seen_at: Optional[datetime] = None


class BounceDetail(BounceRow):
    share_token: Optional[str] = None
    invites: List[BounceInviteRow] = []
    attendees: List[BounceAttendeeRow] = []


class BounceUpdate(BaseModel):
    venue_name: Optional[str] = None
    status: Optional[str] = None
    is_public: Optional[bool] = None
    is_now: Optional[bool] = None


class PlaceRow(BaseModel):
    id: int
    place_id: str
    name: str
    address: Optional[str] = None
    latitude: float
    longitude: float
    bounce_count: int
    created_at: Optional[datetime] = None


class FeaturedRow(BaseModel):
    id: int
    city: str
    rank: int
    is_active: bool
    place: PlaceRow


class FeaturedCreate(BaseModel):
    place_id: str
    name: str
    address: Optional[str] = None
    latitude: float
    longitude: float
    city: str
    rank: int = 0


class FeaturedUpdate(BaseModel):
    is_active: Optional[bool] = None
    rank: Optional[int] = None


class GooglePlaceResult(BaseModel):
    place_id: str
    name: str
    address: str
    latitude: float
    longitude: float


def _place_row(place: Place) -> PlaceRow:
    return PlaceRow(
        id=place.id,
        place_id=place.place_id,
        name=place.name,
        address=place.address,
        latitude=place.latitude,
        longitude=place.longitude,
        bounce_count=place.bounce_count,
        created_at=place.created_at,
    )


def _bounce_row(bounce: Bounce) -> BounceRow:
    return BounceRow(
        id=bounce.id,
        creator=UserSummary.from_user(bounce.creator),
        venue_name=bounce.venue_name,
        venue_address=bounce.venue_address,
        latitude=bounce.latitude,
        longitude=bounce.longitude,
        place_id=bounce.place_id,
        status=bounce.status,
        is_public=bounce.is_public,
        is_now=bounce.is_now,
        message=bounce.message,
        bounce_time=bounce.bounce_time,
        created_at=bounce.created_at,
        invite_count=len(bounce.invites),
    )


def _bounce_detail(bounce: Bounce) -> BounceDetail:
    return BounceDetail(
        **_bounce_row(bounce).model_dump(),
        share_token=bounce.share_token,
        invites=[
            BounceInviteRow(
                id=inv.id,
                user=UserSummary.from_user(inv.user),
                status=inv.status,
                created_at=inv.created_at,
            )
            for inv in bounce.invites
        ],
        attendees=[
            BounceAttendeeRow(
                id=att.id,
                user=UserSummary.from_user(att.user),
                joined_at=att.joined_at,
                last_seen_at=att.last_seen_at,
            )
            for att in bounce.attendees
        ],
    )


async def _load_bounce_detail(db: AsyncSession, bounce_id: int) -> Bounce:
    result = await db.execute(
        select(Bounce)
        .options(
            selectinload(Bounce.creator),
            selectinload(Bounce.invites).selectinload(BounceInvite.user),
            selectinload(Bounce.attendees).selectinload(BounceAttendee.user),
        )
        .where(Bounce.id == bounce_id)
    )
    bounce = result.scalar_one_or_none()
    if not bounce:
        raise HTTPException(status_code=404, detail="Bounce not found")
    return bounce


# ---------------------------------------------------------------------------
# Bounces
# ---------------------------------------------------------------------------

@router.get("/bounces", response_model=Paginated[BounceRow])
async def list_bounces(
    page: int = 1,
    per_page: int = 20,
    status: str = "",
    db: AsyncSession = Depends(get_async_session),
):
    """Paginated bounces, newest first, creator + invite count embedded."""
    page = max(page, 1)
    per_page = max(1, min(per_page, 100))
    offset = (page - 1) * per_page

    count_query = select(func.count(Bounce.id))
    query = select(Bounce).options(
        selectinload(Bounce.creator), selectinload(Bounce.invites)
    )
    if status:
        count_query = count_query.where(Bounce.status == status)
        query = query.where(Bounce.status == status)

    total = await db.scalar(count_query) or 0
    result = await db.execute(
        query.order_by(Bounce.created_at.desc(), Bounce.id.desc())
        .offset(offset)
        .limit(per_page)
    )
    bounces = result.scalars().all()

    return Paginated[BounceRow](
        items=[_bounce_row(b) for b in bounces],
        total=total,
        page=page,
        pages=(total + per_page - 1) // per_page,
    )


@router.get("/bounces/{bounce_id}", response_model=BounceDetail)
async def get_bounce(
    bounce_id: int,
    db: AsyncSession = Depends(get_async_session),
):
    """Full bounce detail including invites and attendees."""
    bounce = await _load_bounce_detail(db, bounce_id)
    return _bounce_detail(bounce)


@router.patch("/bounces/{bounce_id}", response_model=BounceDetail)
async def update_bounce(
    bounce_id: int,
    body: BounceUpdate,
    db: AsyncSession = Depends(get_async_session),
):
    """Update editable bounce fields (exclude_unset); returns full detail."""
    bounce = await _load_bounce_detail(db, bounce_id)

    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(bounce, field, value)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "bounce",
        "op": "update",
        "id": bounce_id,
    })

    bounce = await _load_bounce_detail(db, bounce_id)
    return _bounce_detail(bounce)


@router.delete("/bounces/{bounce_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_bounce(
    bounce_id: int,
    db: AsyncSession = Depends(get_async_session),
):
    """Delete a bounce. 404 if missing."""
    result = await db.execute(select(Bounce).where(Bounce.id == bounce_id))
    bounce = result.scalar_one_or_none()
    if not bounce:
        raise HTTPException(status_code=404, detail="Bounce not found")

    await db.delete(bounce)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "bounce",
        "op": "delete",
        "id": bounce_id,
    })

    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------------------------------------------------------------------------
# Places
# ---------------------------------------------------------------------------

@router.get("/places", response_model=Paginated[PlaceRow])
async def list_places(
    page: int = 1,
    per_page: int = 20,
    search: str = "",
    db: AsyncSession = Depends(get_async_session),
):
    """Paginated places, ordered by bounce_count desc then created_at desc."""
    page = max(page, 1)
    per_page = max(1, min(per_page, 100))
    offset = (page - 1) * per_page

    count_query = select(func.count(Place.id))
    query = select(Place)
    if search:
        search_filter = Place.name.ilike(f"%{search}%") | Place.address.ilike(f"%{search}%")
        count_query = count_query.where(search_filter)
        query = query.where(search_filter)

    total = await db.scalar(count_query) or 0
    result = await db.execute(
        query.order_by(Place.bounce_count.desc(), Place.created_at.desc())
        .offset(offset)
        .limit(per_page)
    )
    places = result.scalars().all()

    return Paginated[PlaceRow](
        items=[_place_row(p) for p in places],
        total=total,
        page=page,
        pages=(total + per_page - 1) // per_page,
    )


# ---------------------------------------------------------------------------
# Featured venues
# NOTE: /featured/google-search must be declared BEFORE /featured/{featured_id}.
# ---------------------------------------------------------------------------

@router.get("/featured", response_model=List[FeaturedRow])
async def list_featured(
    db: AsyncSession = Depends(get_async_session),
):
    """All featured venues (joined Place), ordered city / rank / id."""
    result = await db.execute(
        select(FeaturedPlace, Place)
        .join(Place, FeaturedPlace.place_fk_id == Place.id)
        .order_by(FeaturedPlace.city, FeaturedPlace.rank, FeaturedPlace.id)
    )
    return [
        FeaturedRow(
            id=fp.id,
            city=fp.city,
            rank=fp.rank,
            is_active=fp.is_active,
            place=_place_row(place),
        )
        for fp, place in result.all()
    ]


@router.get("/featured/google-search", response_model=List[GooglePlaceResult])
async def featured_google_search(q: str = ""):
    """Google Places free-text search for venues to feature."""
    q = q.strip()
    if not q:
        return []
    return await google_text_search(q)


@router.post("/featured", response_model=FeaturedRow, status_code=status.HTTP_201_CREATED)
async def create_featured(
    body: FeaturedCreate,
    db: AsyncSession = Depends(get_async_session),
):
    """Feature a venue — creates the Place record (with photos) if it's new."""
    place = await get_place_with_photos(
        db,
        body.place_id,
        body.name,
        body.address,
        body.latitude,
        body.longitude,
        source="checkin",
    )
    if not place:
        raise HTTPException(status_code=502, detail="Failed to create place record")

    existing = await db.execute(
        select(FeaturedPlace).where(FeaturedPlace.place_fk_id == place.id)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="That place is already featured")

    featured = FeaturedPlace(
        place_fk_id=place.id,
        city=body.city.strip().lower(),
        rank=body.rank,
        is_active=True,
    )
    db.add(featured)
    await db.commit()
    await db.refresh(featured)

    publish_admin_event("entity", {
        "entity": "featured",
        "op": "create",
        "id": featured.id,
    })

    return FeaturedRow(
        id=featured.id,
        city=featured.city,
        rank=featured.rank,
        is_active=featured.is_active,
        place=_place_row(place),
    )


@router.patch("/featured/{featured_id}", response_model=FeaturedRow)
async def update_featured(
    featured_id: int,
    body: FeaturedUpdate,
    db: AsyncSession = Depends(get_async_session),
):
    """Set is_active and/or rank explicitly (exclude_unset, idempotent)."""
    result = await db.execute(
        select(FeaturedPlace, Place)
        .join(Place, FeaturedPlace.place_fk_id == Place.id)
        .where(FeaturedPlace.id == featured_id)
    )
    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Featured place not found")
    featured, place = row

    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(featured, field, value)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "featured",
        "op": "update",
        "id": featured_id,
    })

    return FeaturedRow(
        id=featured.id,
        city=featured.city,
        rank=featured.rank,
        is_active=featured.is_active,
        place=_place_row(place),
    )


@router.delete("/featured/{featured_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_featured(
    featured_id: int,
    db: AsyncSession = Depends(get_async_session),
):
    """Remove a featured venue. 404 if missing."""
    result = await db.execute(
        select(FeaturedPlace).where(FeaturedPlace.id == featured_id)
    )
    featured = result.scalar_one_or_none()
    if not featured:
        raise HTTPException(status_code=404, detail="Featured place not found")

    await db.delete(featured)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "featured",
        "op": "delete",
        "id": featured_id,
    })

    return Response(status_code=status.HTTP_204_NO_CONTENT)
