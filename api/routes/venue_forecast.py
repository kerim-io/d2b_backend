from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_current_user
from db.database import get_async_session
from db.models import User
from services.venue_forecast import load_venue_forecasts

router = APIRouter(prefix="/venues", tags=["venue-forecast"])


@router.get("/forecast")
async def get_venue_forecasts(
    lat: Optional[float] = Query(None),
    lng: Optional[float] = Query(None),
    radius_m: float = Query(5000.0, gt=0, le=100000),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session),
):
    """Attendance forecasts for venues with bounces in [now - 3h, now + 24h]:
    Poisson-binomial expected headcount with a ~90% interval, per-bounce
    breakdown, and a cumulative arrival timeline. Updates live as invitees
    hit the venue geofence. Pass lat/lng (+ optional radius_m) to only get
    nearby venues."""
    venues = await load_venue_forecasts(db, lat=lat, lng=lng, radius_m=radius_m)
    return {"venues": venues}
