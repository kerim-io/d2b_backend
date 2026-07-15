"""Admin API: session/config/dashboard endpoints."""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_admin_user_api
from core.config import settings
from db.database import get_async_session
from db.models import Bounce, CheckIn, Follow, Place, User

from .schemas import AdminConfig, AdminMe, DashboardStats

router = APIRouter()


@router.get("/me", response_model=AdminMe)
async def admin_me(admin: User = Depends(get_admin_user_api)) -> AdminMe:
    """Return the acting admin — the SPA's session check (401 → login)."""
    name = " ".join(filter(None, [admin.first_name, admin.last_name])) or None
    return AdminMe(
        id=admin.id,
        nickname=admin.nickname,
        email=admin.email,
        name=name,
        profile_pic=admin.profile_picture or admin.instagram_profile_pic,
        is_admin=bool(admin.is_admin),
    )


@router.get("/config", response_model=AdminConfig)
async def admin_config() -> AdminConfig:
    """Client config for the SPA (Google Maps key fetched at runtime)."""
    return AdminConfig(google_maps_api_key=settings.GOOGLE_MAPS_API_KEY)


@router.get("/stats", response_model=DashboardStats)
async def admin_stats(
    db: AsyncSession = Depends(get_async_session),
) -> DashboardStats:
    """Dashboard counts overview."""
    user_count = await db.scalar(select(func.count(User.id)))
    checkin_count = await db.scalar(select(func.count(CheckIn.id)))
    bounce_count = await db.scalar(select(func.count(Bounce.id)))
    place_count = await db.scalar(select(func.count(Place.id)))
    follow_count = await db.scalar(select(func.count(Follow.id)))
    active_checkins = await db.scalar(
        select(func.count(CheckIn.id)).where(CheckIn.is_active == True)  # noqa: E712
    )
    active_bounces = await db.scalar(
        select(func.count(Bounce.id)).where(Bounce.status == "active")
    )
    week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    recent_users = await db.scalar(
        select(func.count(User.id)).where(User.created_at >= week_ago)
    )

    return DashboardStats(
        users=user_count or 0,
        checkins=checkin_count or 0,
        bounces=bounce_count or 0,
        places=place_count or 0,
        follows=follow_count or 0,
        active_checkins=active_checkins or 0,
        active_bounces=active_bounces or 0,
        recent_users=recent_users or 0,
    )
