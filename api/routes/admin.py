import uuid
from urllib.parse import quote_plus

from fastapi import APIRouter, Depends, HTTPException, status, Request, Form, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, delete
from sqlalchemy.orm import selectinload
from typing import Optional
from datetime import datetime, timezone, timedelta

from db.database import get_async_session
from db.models import User, CheckIn, Bounce, BounceInvite, BounceAttendee, Follow, Place, CheckInHistory
from api.dependencies import get_admin_user
from services.auth_service import create_access_token
from services.redis import get_redis
from core.config import settings

router = APIRouter(prefix="/admin", tags=["admin"])
templates = Jinja2Templates(directory="templates")


# ============================================================================
# LOGIN / LOGOUT
# ============================================================================

@router.get("/login", response_class=HTMLResponse)
async def admin_login_page(request: Request):
    """Render admin login page."""
    return templates.TemplateResponse("admin/login.html", {"request": request})


@router.post("/login")
async def admin_login(
    request: Request,
    response: Response,
    email: str = Form(...),
    password: str = Form(...),
    db: AsyncSession = Depends(get_async_session)
):
    """Process admin login."""
    # Look up user by email
    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    # For security, use a simple password check (in production, use proper hashing)
    # The password should be the user's apple_user_id for now (as a simple auth)
    if not user or not user.is_admin:
        return templates.TemplateResponse(
            "admin/login.html",
            {"request": request, "error": "Invalid credentials or not an admin"},
            status_code=401
        )

    # Check password (using apple_user_id as password for simplicity)
    if password != user.apple_user_id:
        return templates.TemplateResponse(
            "admin/login.html",
            {"request": request, "error": "Invalid credentials"},
            status_code=401
        )

    # Create JWT token
    token = create_access_token(data={"sub": str(user.id)})

    # Set cookie and redirect to dashboard
    response = RedirectResponse(url="/admin/", status_code=302)
    response.set_cookie(
        key="admin_token",
        value=token,
        httponly=True,
        secure=True,
        samesite="lax",
        max_age=60 * 60 * 24  # 24 hours
    )
    return response


@router.get("/logout")
async def admin_logout():
    """Logout and clear session cookie."""
    response = RedirectResponse(url="/admin/login", status_code=302)
    response.delete_cookie(key="admin_token")
    return response


# ============================================================================
# DASHBOARD
# ============================================================================

@router.get("/", response_class=HTMLResponse)
async def admin_dashboard(
    request: Request,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Admin dashboard with stats overview."""
    # Get counts
    user_count = await db.scalar(select(func.count(User.id)))
    checkin_count = await db.scalar(select(func.count(CheckIn.id)))
    bounce_count = await db.scalar(select(func.count(Bounce.id)))
    place_count = await db.scalar(select(func.count(Place.id)))
    follow_count = await db.scalar(select(func.count(Follow.id)))

    # Active checkins (is_active=True)
    active_checkins = await db.scalar(
        select(func.count(CheckIn.id)).where(CheckIn.is_active == True)
    )

    # Active bounces
    active_bounces = await db.scalar(
        select(func.count(Bounce.id)).where(Bounce.status == 'active')
    )

    # Recent users (last 7 days)
    from datetime import timedelta
    week_ago = datetime.now(timezone.utc) - timedelta(days=7)
    recent_users = await db.scalar(
        select(func.count(User.id)).where(User.created_at >= week_ago)
    )

    stats = {
        "users": user_count or 0,
        "checkins": checkin_count or 0,
        "bounces": bounce_count or 0,
        "places": place_count or 0,
        "follows": follow_count or 0,
        "active_checkins": active_checkins or 0,
        "active_bounces": active_bounces or 0,
        "recent_users": recent_users or 0
    }

    return templates.TemplateResponse(
        "admin/dashboard.html",
        {"request": request, "admin": admin, "stats": stats}
    )


# ============================================================================
# USERS
# ============================================================================
# NOTE: static paths (/users/new, /users/map, /api/...) must be declared
# BEFORE /users/{user_id}, otherwise the path param swallows them.

def _clean(value: Optional[str]) -> Optional[str]:
    """Normalize form text input: strip whitespace, empty string -> None."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def _as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@router.get("/users", response_class=HTMLResponse)
async def admin_users_list(
    request: Request,
    page: int = 1,
    search: str = "",
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """List all users with pagination and search."""
    per_page = 20
    offset = (page - 1) * per_page

    # Build query
    query = select(User)
    count_query = select(func.count(User.id))

    if search:
        search_filter = (
            User.nickname.ilike(f"%{search}%") |
            User.email.ilike(f"%{search}%") |
            User.first_name.ilike(f"%{search}%") |
            User.last_name.ilike(f"%{search}%")
        )
        query = query.where(search_filter)
        count_query = count_query.where(search_filter)

    # Get total count
    total = await db.scalar(count_query) or 0
    total_pages = (total + per_page - 1) // per_page

    # Get users
    query = query.order_by(User.created_at.desc()).offset(offset).limit(per_page)
    result = await db.execute(query)
    users = result.scalars().all()

    # Follower/following counts for the users on this page
    user_ids = [u.id for u in users]
    follower_counts, following_counts = {}, {}
    if user_ids:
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

    return templates.TemplateResponse(
        "admin/users/list.html",
        {
            "request": request,
            "admin": admin,
            "users": users,
            "page": page,
            "total_pages": total_pages,
            "total": total,
            "search": search,
            "follower_counts": follower_counts,
            "following_counts": following_counts,
            "msg": request.query_params.get("msg"),
        }
    )


@router.get("/users/new", response_class=HTMLResponse)
async def admin_user_new(
    request: Request,
    admin: User = Depends(get_admin_user)
):
    """Render the create-user form."""
    return templates.TemplateResponse(
        "admin/users/new.html",
        {"request": request, "admin": admin, "error": request.query_params.get("error")}
    )


@router.post("/users/create")
async def admin_user_create(
    nickname: str = Form(None),
    email: str = Form(None),
    first_name: str = Form(None),
    last_name: str = Form(None),
    phone: str = Form(None),
    instagram_handle: str = Form(None),
    linkedin_handle: str = Form(None),
    employer: str = Form(None),
    bio: str = Form(None),
    is_active: bool = Form(True),
    is_admin: bool = Form(False),
    can_post: bool = Form(False),
    is_private: bool = Form(False),
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Create a new user from the admin panel.

    Admin-created users get a synthetic apple_user_id; if the person later
    signs in with Apple they'll get a separate account unless merged manually.
    """
    user = User(
        apple_user_id=f"admin-{uuid.uuid4().hex}",
        nickname=_clean(nickname),
        email=_clean(email),
        first_name=_clean(first_name),
        last_name=_clean(last_name),
        phone=_clean(phone),
        instagram_handle=_clean(instagram_handle),
        linkedin_handle=_clean(linkedin_handle),
        employer=_clean(employer),
        bio=_clean(bio),
        is_active=is_active,
        is_admin=is_admin,
        can_post=can_post,
        is_private=is_private,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    return RedirectResponse(url=f"/admin/users/{user.id}?msg={quote_plus('User created')}", status_code=303)


@router.get("/api/users/search")
async def admin_users_search(
    q: str = "",
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """JSON autocomplete: search users by id, nickname, email, or name."""
    q = q.strip()
    if not q:
        return []

    search_filter = (
        User.nickname.ilike(f"%{q}%") |
        User.email.ilike(f"%{q}%") |
        User.first_name.ilike(f"%{q}%") |
        User.last_name.ilike(f"%{q}%")
    )
    if q.isdigit():
        search_filter = search_filter | (User.id == int(q))

    result = await db.execute(select(User).where(search_filter).order_by(User.nickname).limit(10))
    return [
        {
            "id": u.id,
            "nickname": u.nickname,
            "email": u.email,
            "name": " ".join(filter(None, [u.first_name, u.last_name])) or None,
        }
        for u in result.scalars().all()
    ]


@router.get("/api/users/locations")
async def admin_users_locations(
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """JSON endpoint: every user we can place on the map.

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
    fallback = {}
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
        select(CheckIn).where(CheckIn.is_active == True)
    )
    active_checkins = {ci.user_id: ci for ci in active_checkins_result.scalars().all()}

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
    out = []
    for u in located:
        ci = active_checkins.get(u.id)
        last_seen = _as_utc(u.last_location_update)
        out.append({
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
        })
    for uid, hist in fallback.items():
        u = users_by_id[uid]
        ci = active_checkins.get(uid)
        last_seen = _as_utc(hist.checked_in_at)
        out.append({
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
        })

    return out


@router.get("/users/map", response_class=HTMLResponse)
async def admin_users_map(
    request: Request,
    admin: User = Depends(get_admin_user)
):
    """Render the live users map page."""
    return templates.TemplateResponse(
        "admin/users/map.html",
        {
            "request": request,
            "admin": admin,
            "google_maps_api_key": settings.GOOGLE_MAPS_API_KEY,
            "focus_user_id": request.query_params.get("focus"),
        }
    )


@router.get("/users/{user_id}", response_class=HTMLResponse)
async def admin_user_detail(
    request: Request,
    user_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """View user details."""
    result = await db.execute(
        select(User)
        .options(selectinload(User.check_ins))
        .options(selectinload(User.bounces_created))
        .where(User.id == user_id)
    )
    user = result.scalar_one_or_none()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Followers / following with the linked user loaded, for management UI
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

    return templates.TemplateResponse(
        "admin/users/detail.html",
        {
            "request": request,
            "admin": admin,
            "user": user,
            "followers": followers,
            "following": following,
            "follower_count": len(followers),
            "following_count": len(following),
            "msg": request.query_params.get("msg"),
            "error": request.query_params.get("error"),
        }
    )


@router.post("/users/{user_id}")
async def admin_user_update(
    request: Request,
    user_id: int,
    nickname: str = Form(None),
    email: str = Form(None),
    first_name: str = Form(None),
    last_name: str = Form(None),
    phone: str = Form(None),
    instagram_handle: str = Form(None),
    linkedin_handle: str = Form(None),
    employer: str = Form(None),
    bio: str = Form(None),
    is_active: bool = Form(False),
    is_admin: bool = Form(False),
    can_post: bool = Form(False),
    is_private: bool = Form(False),
    instagram_verified: bool = Form(False),
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Update user details."""
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    user.nickname = _clean(nickname)
    user.email = _clean(email)
    user.first_name = _clean(first_name)
    user.last_name = _clean(last_name)
    user.phone = _clean(phone)
    user.instagram_handle = _clean(instagram_handle)
    user.linkedin_handle = _clean(linkedin_handle)
    user.employer = _clean(employer)
    user.bio = _clean(bio)
    user.is_active = is_active
    user.is_admin = is_admin
    user.can_post = can_post
    user.is_private = is_private
    user.instagram_verified = instagram_verified

    await db.commit()

    return RedirectResponse(url=f"/admin/users/{user_id}?msg={quote_plus('Changes saved')}", status_code=303)


@router.post("/users/{user_id}/delete")
async def admin_user_delete(
    user_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Delete a user."""
    # Prevent self-deletion
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot delete yourself")

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    await db.delete(user)
    await db.commit()

    return RedirectResponse(url=f"/admin/users?msg={quote_plus('User deleted')}", status_code=303)


@router.post("/users/{user_id}/follows/add")
async def admin_user_follow_add(
    user_id: int,
    other: str = Form(...),
    direction: str = Form(...),  # 'following': user follows other; 'follower': other follows user
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Create a follow edge between this user and another (by id or nickname)."""
    base = f"/admin/users/{user_id}"

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    other = other.strip()
    target = None
    if other.isdigit():
        result = await db.execute(select(User).where(User.id == int(other)))
        target = result.scalar_one_or_none()
    if target is None and other:
        result = await db.execute(
            select(User).where(func.lower(User.nickname) == other.lower())
        )
        target = result.scalars().first()

    if target is None:
        return RedirectResponse(url=f"{base}?error={quote_plus(f'User {other!r} not found')}", status_code=303)
    if target.id == user_id:
        return RedirectResponse(url=f"{base}?error={quote_plus('A user cannot follow themselves')}", status_code=303)

    if direction == "follower":
        follower_id, following_id = target.id, user_id
    else:
        follower_id, following_id = user_id, target.id

    existing = await db.execute(
        select(Follow).where(
            Follow.follower_id == follower_id,
            Follow.following_id == following_id
        )
    )
    if existing.scalars().first():
        return RedirectResponse(url=f"{base}?error={quote_plus('That follow already exists')}", status_code=303)

    db.add(Follow(follower_id=follower_id, following_id=following_id))
    await db.commit()

    label = target.nickname or f"user {target.id}"
    if direction == "follower":
        msg = f"{label} now follows this user"
    else:
        msg = f"This user now follows {label}"
    return RedirectResponse(url=f"{base}?msg={quote_plus(msg)}", status_code=303)


# ============================================================================
# CHECK-INS
# ============================================================================

@router.get("/checkins", response_class=HTMLResponse)
async def admin_checkins_list(
    request: Request,
    page: int = 1,
    active_only: bool = False,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """List all check-ins with pagination."""
    per_page = 20
    offset = (page - 1) * per_page

    # Build query
    query = select(CheckIn).options(selectinload(CheckIn.user), selectinload(CheckIn.place))
    count_query = select(func.count(CheckIn.id))

    if active_only:
        query = query.where(CheckIn.is_active == True)
        count_query = count_query.where(CheckIn.is_active == True)

    # Get total count
    total = await db.scalar(count_query) or 0
    total_pages = (total + per_page - 1) // per_page

    # Get check-ins
    query = query.order_by(CheckIn.created_at.desc()).offset(offset).limit(per_page)
    result = await db.execute(query)
    checkins = result.scalars().all()

    return templates.TemplateResponse(
        "admin/checkins/list.html",
        {
            "request": request,
            "admin": admin,
            "checkins": checkins,
            "page": page,
            "total_pages": total_pages,
            "total": total,
            "active_only": active_only
        }
    )


@router.post("/checkins/{checkin_id}/delete")
async def admin_checkin_delete(
    checkin_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Delete a check-in."""
    result = await db.execute(select(CheckIn).where(CheckIn.id == checkin_id))
    checkin = result.scalar_one_or_none()

    if not checkin:
        raise HTTPException(status_code=404, detail="Check-in not found")

    await db.delete(checkin)
    await db.commit()

    return RedirectResponse(url="/admin/checkins", status_code=302)


# ============================================================================
# BOUNCES
# ============================================================================

@router.get("/bounces", response_class=HTMLResponse)
async def admin_bounces_list(
    request: Request,
    page: int = 1,
    status_filter: str = "",
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """List all bounces with pagination."""
    per_page = 20
    offset = (page - 1) * per_page

    # Build query
    query = select(Bounce).options(selectinload(Bounce.creator), selectinload(Bounce.invites))
    count_query = select(func.count(Bounce.id))

    if status_filter:
        query = query.where(Bounce.status == status_filter)
        count_query = count_query.where(Bounce.status == status_filter)

    # Get total count
    total = await db.scalar(count_query) or 0
    total_pages = (total + per_page - 1) // per_page

    # Get bounces
    query = query.order_by(Bounce.created_at.desc()).offset(offset).limit(per_page)
    result = await db.execute(query)
    bounces = result.scalars().all()

    return templates.TemplateResponse(
        "admin/bounces/list.html",
        {
            "request": request,
            "admin": admin,
            "bounces": bounces,
            "page": page,
            "total_pages": total_pages,
            "total": total,
            "status_filter": status_filter
        }
    )


@router.get("/bounces/{bounce_id}", response_class=HTMLResponse)
async def admin_bounce_detail(
    request: Request,
    bounce_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """View bounce details."""
    result = await db.execute(
        select(Bounce)
        .options(selectinload(Bounce.creator))
        .options(selectinload(Bounce.invites).selectinload(BounceInvite.user))
        .options(selectinload(Bounce.attendees).selectinload(BounceAttendee.user))
        .where(Bounce.id == bounce_id)
    )
    bounce = result.scalar_one_or_none()

    if not bounce:
        raise HTTPException(status_code=404, detail="Bounce not found")

    return templates.TemplateResponse(
        "admin/bounces/detail.html",
        {"request": request, "admin": admin, "bounce": bounce}
    )


@router.post("/bounces/{bounce_id}")
async def admin_bounce_update(
    request: Request,
    bounce_id: int,
    venue_name: str = Form(...),
    status: str = Form(...),
    is_public: bool = Form(False),
    is_now: bool = Form(False),
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Update bounce details."""
    result = await db.execute(select(Bounce).where(Bounce.id == bounce_id))
    bounce = result.scalar_one_or_none()

    if not bounce:
        raise HTTPException(status_code=404, detail="Bounce not found")

    bounce.venue_name = venue_name
    bounce.status = status
    bounce.is_public = is_public
    bounce.is_now = is_now

    await db.commit()

    return RedirectResponse(url=f"/admin/bounces/{bounce_id}", status_code=302)


@router.post("/bounces/{bounce_id}/delete")
async def admin_bounce_delete(
    bounce_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Delete a bounce."""
    result = await db.execute(select(Bounce).where(Bounce.id == bounce_id))
    bounce = result.scalar_one_or_none()

    if not bounce:
        raise HTTPException(status_code=404, detail="Bounce not found")

    await db.delete(bounce)
    await db.commit()

    return RedirectResponse(url="/admin/bounces", status_code=302)


# ============================================================================
# PLACES
# ============================================================================

@router.get("/places", response_class=HTMLResponse)
async def admin_places_list(
    request: Request,
    page: int = 1,
    search: str = "",
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """List all places with pagination."""
    per_page = 20
    offset = (page - 1) * per_page

    # Build query
    query = select(Place)
    count_query = select(func.count(Place.id))

    if search:
        search_filter = Place.name.ilike(f"%{search}%") | Place.address.ilike(f"%{search}%")
        query = query.where(search_filter)
        count_query = count_query.where(search_filter)

    # Get total count
    total = await db.scalar(count_query) or 0
    total_pages = (total + per_page - 1) // per_page

    # Get places
    query = query.order_by(Place.bounce_count.desc(), Place.created_at.desc()).offset(offset).limit(per_page)
    result = await db.execute(query)
    places = result.scalars().all()

    return templates.TemplateResponse(
        "admin/places/list.html",
        {
            "request": request,
            "admin": admin,
            "places": places,
            "page": page,
            "total_pages": total_pages,
            "total": total,
            "search": search
        }
    )


# ============================================================================
# FOLLOWS
# ============================================================================

@router.get("/follows", response_class=HTMLResponse)
async def admin_follows_list(
    request: Request,
    page: int = 1,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """List all follow relationships with pagination."""
    per_page = 20
    offset = (page - 1) * per_page

    # Get total count
    total = await db.scalar(select(func.count(Follow.id))) or 0
    total_pages = (total + per_page - 1) // per_page

    # Get follows with user relationships
    query = (
        select(Follow)
        .options(selectinload(Follow.follower))
        .options(selectinload(Follow.following))
        .order_by(Follow.created_at.desc())
        .offset(offset)
        .limit(per_page)
    )
    result = await db.execute(query)
    follows = result.scalars().all()

    return templates.TemplateResponse(
        "admin/follows/list.html",
        {
            "request": request,
            "admin": admin,
            "follows": follows,
            "page": page,
            "total_pages": total_pages,
            "total": total
        }
    )


@router.post("/follows/{follow_id}/delete")
async def admin_follow_delete(
    follow_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Delete a follow relationship."""
    result = await db.execute(select(Follow).where(Follow.id == follow_id))
    follow = result.scalar_one_or_none()

    if not follow:
        raise HTTPException(status_code=404, detail="Follow not found")

    await db.delete(follow)
    await db.commit()

    return RedirectResponse(url="/admin/follows", status_code=302)


# ============================================================================
# USERS MAP (live location)
# ============================================================================

@router.get("/api/users/locations")
async def admin_users_locations(
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """JSON endpoint: all users with a known location, online status, and venue if checked in."""
    from sqlalchemy.orm import aliased

    # Users that have reported a location at least once
    result = await db.execute(
        select(User).where(User.last_location_lat.isnot(None))
    )
    users = result.scalars().all()

    if not users:
        return []

    # Bulk-fetch active check-ins with venue info
    active_checkins_result = await db.execute(
        select(CheckIn).where(CheckIn.is_active == True)
    )
    active_checkins = {ci.user_id: ci for ci in active_checkins_result.scalars().all()}

    # Bulk-check Redis online flags
    r = await get_redis()
    user_ids = [u.id for u in users]
    keys = [f"user:alive:{uid}" for uid in user_ids]
    alive_values = await r.mget(keys)
    alive_set = {uid for uid, val in zip(user_ids, alive_values) if val}

    out = []
    for u in users:
        ci = active_checkins.get(u.id)
        out.append({
            "id": u.id,
            "nickname": u.nickname,
            "profile_pic": u.profile_picture or u.instagram_profile_pic,
            "latitude": u.last_location_lat,
            "longitude": u.last_location_lon,
            "is_online": u.id in alive_set,
            "last_seen": u.last_location_update.isoformat() if u.last_location_update else None,
            "venue_name": ci.location_name if ci else None,
            "place_id": ci.place_id if ci else None,
        })

    return out


@router.get("/users/map", response_class=HTMLResponse)
async def admin_users_map(
    request: Request,
    admin: User = Depends(get_admin_user)
):
    """Render the live users map page."""
    return templates.TemplateResponse(
        "admin/users/map.html",
        {
            "request": request,
            "admin": admin,
            "google_maps_api_key": settings.GOOGLE_MAPS_API_KEY,
        }
    )


# ============================================================================
# FEATURED PLACES (hand-picked launch venues with spinning map pins)
# ============================================================================

async def _google_text_search(query: str) -> list:
    """Search Google Places by free text so venues can be featured before any
    user has ever bounced/checked in there."""
    import ssl
    import aiohttp
    import certifi

    if not settings.GOOGLE_MAPS_API_KEY or not query:
        return []

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": settings.GOOGLE_MAPS_API_KEY,
        "X-Goog-FieldMask": (
            "places.id,places.displayName,places.formattedAddress,places.location"
        ),
    }
    body = {"textQuery": query, "maxResultCount": 10}

    try:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers=headers, json=body, ssl=ssl_ctx
            ) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json()
    except Exception:
        return []

    results = []
    for place in data.get("places", []):
        location = place.get("location", {})
        lat, lng = location.get("latitude"), location.get("longitude")
        if not place.get("id") or lat is None or lng is None:
            continue
        results.append({
            "place_id": place["id"],
            "name": place.get("displayName", {}).get("text", ""),
            "address": place.get("formattedAddress", ""),
            "latitude": lat,
            "longitude": lng,
        })
    return results


@router.get("/featured", response_class=HTMLResponse)
async def admin_featured_list(
    request: Request,
    q: str = "",
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Manage featured places: current list + Google search to add new ones."""
    from db.models import FeaturedPlace

    result = await db.execute(
        select(FeaturedPlace, Place)
        .join(Place, FeaturedPlace.place_fk_id == Place.id)
        .order_by(FeaturedPlace.city, FeaturedPlace.rank, FeaturedPlace.id)
    )
    featured = result.all()

    search_results = await _google_text_search(q) if q else []
    already_featured_ids = {place.place_id for _, place in featured}

    return templates.TemplateResponse(
        "admin/featured/list.html",
        {
            "request": request,
            "admin": admin,
            "featured": featured,
            "q": q,
            "search_results": search_results,
            "already_featured_ids": already_featured_ids,
        }
    )


@router.post("/featured/add")
async def admin_featured_add(
    place_id: str = Form(...),
    name: str = Form(...),
    address: str = Form(""),
    latitude: float = Form(...),
    longitude: float = Form(...),
    city: str = Form(...),
    rank: int = Form(0),
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    """Feature a place — creates the Place record (with photos) if it's new."""
    from db.models import FeaturedPlace
    from services.places import get_place_with_photos

    place = await get_place_with_photos(
        db, place_id, name, address or None, latitude, longitude, source="checkin"
    )
    if not place:
        return RedirectResponse(url="/admin/featured", status_code=303)

    existing = await db.execute(
        select(FeaturedPlace).where(FeaturedPlace.place_fk_id == place.id)
    )
    if not existing.scalar_one_or_none():
        db.add(FeaturedPlace(
            place_fk_id=place.id,
            city=city.strip().lower(),
            rank=rank,
            is_active=True,
        ))
    await db.commit()

    return RedirectResponse(url="/admin/featured", status_code=303)


@router.post("/featured/{featured_id}/toggle")
async def admin_featured_toggle(
    featured_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    from db.models import FeaturedPlace

    result = await db.execute(select(FeaturedPlace).where(FeaturedPlace.id == featured_id))
    fp = result.scalar_one_or_none()
    if fp:
        fp.is_active = not fp.is_active
        await db.commit()
    return RedirectResponse(url="/admin/featured", status_code=303)


@router.post("/featured/{featured_id}/delete")
async def admin_featured_delete(
    featured_id: int,
    db: AsyncSession = Depends(get_async_session),
    admin: User = Depends(get_admin_user)
):
    from db.models import FeaturedPlace

    result = await db.execute(select(FeaturedPlace).where(FeaturedPlace.id == featured_id))
    fp = result.scalar_one_or_none()
    if fp:
        await db.delete(fp)
        await db.commit()
    return RedirectResponse(url="/admin/featured", status_code=303)
