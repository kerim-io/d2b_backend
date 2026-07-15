from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete, or_, func
from pydantic import BaseModel
from typing import Optional, List, Literal
import aiofiles
from pathlib import Path
import uuid
import os
import hashlib
import logging
import base64
from datetime import datetime, timezone
from math import radians, cos, sin, asin, sqrt

from db.database import get_async_session
from db.models import User, Follow, FollowRequest, RefreshToken, DeviceToken, NotificationPreference, CheckIn
from api.dependencies import get_current_user, limiter
from core.config import settings
from api.routes.websocket import manager as ws_manager, publish_admin_event
from services.geofence import haversine_distance
from services.cache import cache_get, cache_set, cache_delete
from services.redis import get_redis
from services.tasks import enqueue_notification, payload_to_dict
from api.routes.checkins import auto_checkout_if_needed
from services.instagram import fetch_instagram_profile
import re

router = APIRouter(prefix="/users", tags=["users"])
logger = logging.getLogger(__name__)


def sanitize_nickname(nickname: str) -> str:
    """
    Sanitize nickname to only allow letters, numbers, and underscores.
    Spaces become underscores, other characters are removed.
    """
    # Replace spaces with underscores
    nickname = nickname.replace(" ", "_")
    # Remove any character that isn't alphanumeric or underscore
    nickname = re.sub(r'[^a-zA-Z0-9_]', '', nickname)
    # Remove consecutive underscores
    nickname = re.sub(r'_+', '_', nickname)
    # Strip leading/trailing underscores
    nickname = nickname.strip('_')
    return nickname.lower()


class ProfileUpdate(BaseModel):
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    nickname: Optional[str] = None
    employer: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    profile_picture_url: Optional[str] = None
    # Privacy settings for Art Basel Miami access control
    phone_visible: Optional[bool] = None
    email_visible: Optional[bool] = None


class UserUpdate(BaseModel):
    username: Optional[str] = None
    bio: Optional[str] = None
    profile_picture: Optional[str] = None


class ProfileResponse(BaseModel):
    """Unified profile response for both own profile and viewing others"""
    id: int
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    nickname: Optional[str] = None
    employer: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    profile_picture: Optional[str] = None  # Legacy field
    profile_picture_1: Optional[str] = None  # Base64 encoded image
    profile_picture_2: Optional[str] = None  # Base64 encoded image
    profile_picture_3: Optional[str] = None  # Base64 encoded image
    has_profile: bool = False
    # Privacy flags (only returned for own profile)
    phone_visible: Optional[bool] = None
    email_visible: Optional[bool] = None
    # Social handles
    instagram_handle: Optional[str] = None
    instagram_profile_pic: Optional[str] = None
    instagram_verified: Optional[bool] = None
    linkedin_handle: Optional[str] = None
    # Stats
    followers_count: int = 0
    following_count: int = 0
    # Relationship state (only returned when viewing others)
    is_followed_by_current_user: Optional[bool] = None
    is_close_friend: Optional[bool] = None
    is_mutual: Optional[bool] = None
    # Privacy
    is_private: bool = False
    follow_request_pending: Optional[bool] = None  # Current user has a pending request to this profile

    class Config:
        from_attributes = True


class UserResponse(BaseModel):
    id: int
    username: Optional[str]
    bio: Optional[str]
    profile_picture: Optional[str]
    email: Optional[str]

    class Config:
        from_attributes = True


class SimpleUserResponse(BaseModel):
    """Simple user info for follow lists"""
    id: int
    nickname: Optional[str]
    first_name: Optional[str]
    last_name: Optional[str]
    profile_picture: Optional[str]  # Legacy field
    profile_picture_1: Optional[str] = None
    profile_picture_2: Optional[str] = None
    profile_picture_3: Optional[str] = None
    employer: Optional[str]
    instagram_handle: Optional[str] = None
    is_close_friend: bool = False
    is_mutual: bool = False

    class Config:
        from_attributes = True


class LocationUpdate(BaseModel):
    """Update user location for Art Basel Miami geofence check"""
    latitude: float
    longitude: float


class LocationResponse(BaseModel):
    """Response after location update"""
    can_post: bool
    message: str
    distance_km: Optional[float] = None


class DeleteAccountResponse(BaseModel):
    """Response after account deletion"""
    success: bool
    message: str
    deleted_data: dict


class QRTokenResponse(BaseModel):
    """Response containing user's QR code deep link URL"""
    qr_token: str
    qr_url: str  # Full deep link URL for QR code generation


class QRConnectRequest(BaseModel):
    """Request to connect via QR code"""
    qr_token: str


class QRConnectResponse(BaseModel):
    """Response after QR code connection"""
    success: bool
    message: str
    connected_user: SimpleUserResponse


class UserSearchResult(BaseModel):
    """Individual user result for search autocomplete"""
    id: int
    nickname: Optional[str]
    first_name: Optional[str]
    last_name: Optional[str]
    profile_picture: Optional[str]
    instagram_handle: Optional[str]
    match_type: str  # 'nickname' or 'instagram'

    class Config:
        from_attributes = True


class UserSearchResponse(BaseModel):
    """Response for user search autocomplete"""
    query: str
    results: List[UserSearchResult]
    total_count: int


@router.get("/me", response_model=UserResponse)
async def get_current_user_profile(current_user: User = Depends(get_current_user)):
    """Get current user profile"""
    return current_user


@router.get("/me/profile", response_model=ProfileResponse)
async def get_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Get current user full profile with stats"""
    from sqlalchemy import func

    cache_key = f"user_stats:{current_user.id}"
    cached_stats = await cache_get(cache_key)

    if cached_stats:
        followers_count = cached_stats["followers"]
        following_count = cached_stats["following"]
    else:
        # Get followers count (users following this user)
        followers_result = await db.execute(
            select(func.count(Follow.id)).where(Follow.following_id == current_user.id)
        )
        followers_count = followers_result.scalar() or 0

        # Get following count (users this user follows)
        following_result = await db.execute(
            select(func.count(Follow.id)).where(Follow.follower_id == current_user.id)
        )
        following_count = following_result.scalar() or 0

        # Cache stats for 5 minutes
        await cache_set(cache_key, {
            "followers": followers_count,
            "following": following_count
        }, ttl=300)

    return ProfileResponse(
        id=current_user.id,
        first_name=current_user.first_name,
        last_name=current_user.last_name,
        nickname=current_user.nickname,
        employer=current_user.employer,
        phone=current_user.phone,
        email=current_user.email,
        profile_picture=current_user.profile_picture,
        has_profile=current_user.has_profile,
        instagram_handle=current_user.instagram_handle,
        instagram_profile_pic=current_user.instagram_profile_pic,
        instagram_verified=current_user.instagram_verified,
        linkedin_handle=current_user.linkedin_handle,
        followers_count=followers_count,
        following_count=following_count,
        is_private=current_user.is_private
    )


@router.put("/me/profile", response_model=ProfileResponse)
async def update_profile_full(
    profile_data: ProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Update current user profile with privacy settings for Art Basel Miami"""
    if profile_data.first_name is not None:
        current_user.first_name = profile_data.first_name
    if profile_data.last_name is not None:
        current_user.last_name = profile_data.last_name
    if profile_data.nickname is not None:
        sanitized = sanitize_nickname(profile_data.nickname)
        if not sanitized:
            raise HTTPException(status_code=400, detail="Nickname must contain at least one letter or number")
        current_user.nickname = sanitized
    if profile_data.employer is not None:
        current_user.employer = profile_data.employer
    if profile_data.phone is not None:
        current_user.phone = profile_data.phone
    if profile_data.email is not None:
        current_user.email = profile_data.email
    if profile_data.profile_picture_url is not None:
        current_user.profile_picture = profile_data.profile_picture_url
    # instagram_handle is intentionally not settable here — handles are only
    # written by the verification flow (services/instagram_2fa)

    # Privacy settings
    if profile_data.phone_visible is not None:
        current_user.phone_visible = profile_data.phone_visible
    if profile_data.email_visible is not None:
        current_user.email_visible = profile_data.email_visible

    await db.commit()
    await db.refresh(current_user)

    return ProfileResponse(
        id=current_user.id,
        first_name=current_user.first_name,
        last_name=current_user.last_name,
        nickname=current_user.nickname,
        employer=current_user.employer,
        phone=current_user.phone,
        email=current_user.email,
        profile_picture=current_user.profile_picture,
        has_profile=current_user.has_profile,
        phone_visible=current_user.phone_visible,
        email_visible=current_user.email_visible,
        instagram_handle=current_user.instagram_handle,
        instagram_profile_pic=current_user.instagram_profile_pic,
        instagram_verified=current_user.instagram_verified,
        linkedin_handle=current_user.linkedin_handle
    )


class InstagramHandleUpdate(BaseModel):
    instagram_handle: Optional[str] = None


@router.put("/me/instagram")
async def update_instagram_handle(
    data: InstagramHandleUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Clear the current user's Instagram handle.

    Setting a handle through this endpoint is no longer allowed — handles are
    only written by the ownership verification flow (POST /instagram/verify/*).
    """
    handle = (data.instagram_handle or "").lstrip("@").strip()

    if handle:
        raise HTTPException(
            status_code=403,
            detail="Instagram handles must be verified. Use the in-app verification flow."
        )

    current_user.instagram_handle = None
    current_user.instagram_profile_pic = None
    current_user.instagram_verified = False
    await db.commit()

    # Drop any in-flight verification so it can't resurrect the handle
    try:
        from services.instagram_2fa import cancel_verification
        await cancel_verification(current_user.id)
    except Exception as e:
        logger.warning(f"Could not cancel pending IG verification for user {current_user.id}: {e}")

    return {
        "success": True,
        "instagram_handle": None,
        "instagram_profile_pic": None
    }


class InstagramLookupRequest(BaseModel):
    handle: str


class LinkedInHandleUpdate(BaseModel):
    linkedin_handle: Optional[str] = None


@router.put("/me/linkedin")
async def update_linkedin_handle(
    data: LinkedInHandleUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Update current user's LinkedIn handle (username from profile URL)"""
    handle = data.linkedin_handle

    # Clean handle - extract username if full URL provided
    if handle:
        handle = handle.strip()
        # Handle full URLs like linkedin.com/in/username
        if "linkedin.com/in/" in handle:
            handle = handle.split("linkedin.com/in/")[-1].strip("/").split("?")[0]
        if len(handle) > 100:
            raise HTTPException(status_code=400, detail="LinkedIn handle too long")

    current_user.linkedin_handle = handle if handle else None
    await db.commit()

    return {"success": True, "linkedin_handle": current_user.linkedin_handle}


class LinkedInLookupRequest(BaseModel):
    handle: str


@router.post("/linkedin/lookup")
async def lookup_linkedin_profile(
    request: LinkedInLookupRequest,
    current_user: User = Depends(get_current_user)
):
    """
    Fetch LinkedIn profile pic URL for a given handle.

    Note: LinkedIn is very restrictive about scraping. This may not always work.
    """
    import httpx

    handle = request.handle.strip()
    if not handle:
        raise HTTPException(status_code=400, detail="Handle required")

    # Clean handle - extract username if full URL provided
    if "linkedin.com/in/" in handle:
        handle = handle.split("linkedin.com/in/")[-1].strip("/").split("?")[0]

    profile_pic_url = None
    full_name = None

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"https://www.linkedin.com/in/{handle}/",
                headers=headers,
                follow_redirects=True,
                timeout=10.0
            )

            if response.status_code == 200:
                html = response.text
                import re

                # Try to find profile image in various formats
                # LinkedIn often uses data-delayed-url or img tags with specific classes
                patterns = [
                    r'"profilePicture"[^}]*"displayImageUrl":"([^"]+)"',
                    r'data-delayed-url="(https://media\.licdn\.com/[^"]+)"',
                    r'<img[^>]*class="[^"]*profile-photo[^"]*"[^>]*src="([^"]+)"',
                    r'<img[^>]*src="(https://media\.licdn\.com/dms/image/[^"]+)"',
                    r'"picture":"(https://media\.licdn\.com/[^"]+)"',
                ]

                for pattern in patterns:
                    match = re.search(pattern, html)
                    if match:
                        profile_pic_url = match.group(1).replace("\\u002F", "/").replace("\\/", "/")
                        break

                # Try to get full name
                name_patterns = [
                    r'<title>([^|<]+?)(?:\s*[-|]|\s*\|)',
                    r'"firstName":"([^"]+)"[^}]*"lastName":"([^"]+)"',
                    r'<h1[^>]*>([^<]+)</h1>',
                ]

                for pattern in name_patterns:
                    match = re.search(pattern, html)
                    if match:
                        if match.lastindex == 2:
                            full_name = f"{match.group(1)} {match.group(2)}"
                        else:
                            full_name = match.group(1).strip()
                        break

    except Exception as e:
        logger.warning(f"LinkedIn lookup error for {handle}: {e}")

    return {
        "handle": handle,
        "profile_url": f"https://www.linkedin.com/in/{handle}/",
        "profile_pic_url": profile_pic_url,
        "full_name": full_name,
        "success": profile_pic_url is not None
    }


@router.post("/instagram/lookup")
async def lookup_instagram_profile(
    request: InstagramLookupRequest,
    current_user: User = Depends(get_current_user)
):
    """
    Fetch Instagram profile pic URL for a given handle.

    Tries multiple methods:
    1. Instagram's web API endpoint
    2. Scraping the profile page HTML
    """
    handle = request.handle.lstrip("@").strip()
    if not handle:
        raise HTTPException(status_code=400, detail="Handle required")

    profile = await fetch_instagram_profile(handle)

    return {
        "handle": profile.handle,
        "profile_pic_url": profile.profile_pic_url,
        "full_name": profile.full_name,
        "success": profile.success
    }


@router.post("/me/profile-picture")
@limiter.limit("5/minute")
async def upload_profile_picture(
    request: Request,
    file: UploadFile = File(...),
    slot: Literal[1, 2, 3] = Query(1, description="Profile picture slot (1, 2, or 3)"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Upload profile picture to a specific slot (1, 2, or 3). Stored as base64 in database."""
    # Validate file type
    allowed_types = ["image/jpeg", "image/jpg", "image/png", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail="Invalid file type. Only JPEG, PNG, WEBP allowed")

    # Read and validate file size
    content = await file.read()
    if len(content) > settings.MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"File size exceeds maximum allowed size of {settings.MAX_FILE_SIZE} bytes"
        )

    # Encode to base64 with data URI prefix
    content_type = file.content_type or "image/jpeg"
    base64_data = base64.b64encode(content).decode('utf-8')
    data_uri = f"data:{content_type};base64,{base64_data}"

    # Store in the appropriate slot
    if slot == 1:
        current_user.profile_picture_1 = data_uri
    elif slot == 2:
        current_user.profile_picture_2 = data_uri
    else:
        current_user.profile_picture_3 = data_uri

    await db.commit()

    return {
        "success": True,
        "slot": slot,
        "message": f"Profile picture uploaded to slot {slot}"
    }


@router.delete("/me/profile-picture/{slot}")
async def delete_profile_picture(
    slot: Literal[1, 2, 3],
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Delete a profile picture from a specific slot (1, 2, or 3)."""
    if slot == 1:
        current_user.profile_picture_1 = None
    elif slot == 2:
        current_user.profile_picture_2 = None
    else:
        current_user.profile_picture_3 = None

    await db.commit()

    return {
        "success": True,
        "slot": slot,
        "message": f"Profile picture removed from slot {slot}"
    }


@router.put("/me", response_model=UserResponse)
async def update_profile(
    update_data: UserUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Update current user profile (legacy)"""
    if update_data.username:
        current_user.username = update_data.username
    if update_data.bio:
        current_user.bio = update_data.bio
    if update_data.profile_picture:
        current_user.profile_picture = update_data.profile_picture

    await db.commit()
    await db.refresh(current_user)
    return current_user


@router.post("/follow/{user_id}")
async def follow_user(
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Follow a user. Private profiles get a follow request instead of an instant follow."""
    if user_id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot follow yourself")

    target_result = await db.execute(select(User).where(User.id == user_id))
    target = target_result.scalar_one_or_none()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")

    # Check if already following
    result = await db.execute(
        select(Follow).where(
            Follow.follower_id == current_user.id,
            Follow.following_id == user_id
        )
    )
    existing = result.scalar_one_or_none()

    if existing:
        raise HTTPException(status_code=400, detail="Already following")

    # Private profile: create a follow request instead
    if target.is_private:
        request_result = await db.execute(
            select(FollowRequest).where(
                FollowRequest.requester_id == current_user.id,
                FollowRequest.target_id == user_id
            )
        )
        if not request_result.scalar_one_or_none():
            db.add(FollowRequest(requester_id=current_user.id, target_id=user_id))
            await db.commit()

            from services.apns_service import NotificationPayload, NotificationType
            from services.tasks import send_websocket_notification

            actor_name = current_user.nickname or current_user.first_name or "Someone"
            payload = NotificationPayload(
                notification_type=NotificationType.FOLLOW_REQUEST,
                title=actor_name,
                body="requested to follow you",
                actor_id=current_user.id,
                actor_nickname=actor_name,
                actor_profile_picture=current_user.profile_picture or current_user.instagram_profile_pic
            )
            payload_dict = payload_to_dict(payload)
            await send_websocket_notification(user_id, payload_dict)
            enqueue_notification(user_id, payload_dict)

        return {"status": "requested", "is_mutual": False}

    # Check if this is a follow-back (target user already follows current user)
    reverse_follow_result = await db.execute(
        select(Follow).where(
            Follow.follower_id == user_id,
            Follow.following_id == current_user.id
        )
    )
    is_follow_back = reverse_follow_result.scalar_one_or_none() is not None

    follow = Follow(follower_id=current_user.id, following_id=user_id)
    db.add(follow)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "follow",
        "op": "create",
        "id": follow.id,
        "user_ids": [current_user.id, user_id],
    })

    # Invalidate cache for both users' stats
    await cache_delete(f"user_stats:{user_id}")
    await cache_delete(f"user_stats:{current_user.id}")

    # Send notification
    from services.apns_service import NotificationPayload, NotificationType
    from services.tasks import send_websocket_notification

    actor_name = current_user.nickname or current_user.first_name or "Someone"
    actor_pic = current_user.profile_picture or current_user.instagram_profile_pic

    if is_follow_back:
        payload = NotificationPayload(
            notification_type=NotificationType.FOLLOW_BACK,
            title=actor_name,
            body="followed you back",
            actor_id=current_user.id,
            actor_nickname=actor_name,
            actor_profile_picture=actor_pic
        )
    else:
        payload = NotificationPayload(
            notification_type=NotificationType.NEW_FOLLOWER,
            title=actor_name,
            body="started following you",
            actor_id=current_user.id,
            actor_nickname=actor_name,
            actor_profile_picture=actor_pic
        )

    payload_dict = payload_to_dict(payload)

    # Send WebSocket notification for in-app display (immediate)
    await send_websocket_notification(user_id, payload_dict)

    # Queue push notification (background)
    enqueue_notification(user_id, payload_dict)
    logger.info(f"Sent notifications for user {user_id}")

    return {"status": "success", "is_mutual": is_follow_back}


@router.delete("/follow/{user_id}")
async def unfollow_user(
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Unfollow a user (also cancels a pending follow request to a private profile)"""
    result = await db.execute(
        select(Follow).where(
            Follow.follower_id == current_user.id,
            Follow.following_id == user_id
        )
    )
    follow = result.scalar_one_or_none()

    if not follow:
        # No follow — maybe a pending request to cancel
        request_result = await db.execute(
            select(FollowRequest).where(
                FollowRequest.requester_id == current_user.id,
                FollowRequest.target_id == user_id
            )
        )
        pending = request_result.scalar_one_or_none()
        if pending:
            await db.delete(pending)
            await db.commit()
            return {"status": "request_cancelled"}
        raise HTTPException(status_code=404, detail="Not following this user")

    follow_id = follow.id
    await db.delete(follow)
    await db.commit()

    publish_admin_event("entity", {
        "entity": "follow",
        "op": "delete",
        "id": follow_id,
        "user_ids": [current_user.id, user_id],
    })

    # Invalidate cache for both users' stats
    await cache_delete(f"user_stats:{user_id}")
    await cache_delete(f"user_stats:{current_user.id}")

    return {"status": "success"}


class PrivacyUpdate(BaseModel):
    is_private: bool


@router.put("/me/privacy")
async def update_privacy(
    privacy: PrivacyUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Toggle profile privacy. Going public auto-accepts all pending follow
    requests (they were only pending because the profile was private).
    """
    current_user.is_private = privacy.is_private

    accepted_ids = []
    if not privacy.is_private:
        pending_result = await db.execute(
            select(FollowRequest).where(FollowRequest.target_id == current_user.id)
        )
        for req in pending_result.scalars().all():
            db.add(Follow(follower_id=req.requester_id, following_id=current_user.id))
            accepted_ids.append(req.requester_id)
            await db.delete(req)

    await db.commit()

    if accepted_ids:
        await cache_delete(f"user_stats:{current_user.id}")
        for requester_id in accepted_ids:
            await cache_delete(f"user_stats:{requester_id}")

    return {"status": "success", "is_private": privacy.is_private, "auto_accepted": len(accepted_ids)}


@router.get("/me/follow-requests")
async def get_follow_requests(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Pending follow requests to the current user (private profiles)"""
    result = await db.execute(
        select(FollowRequest, User)
        .join(User, FollowRequest.requester_id == User.id)
        .where(FollowRequest.target_id == current_user.id)
        .order_by(FollowRequest.created_at.desc())
    )
    rows = result.all()

    requests = [
        {
            "user_id": user.id,
            "nickname": user.nickname,
            "first_name": user.first_name,
            "last_name": user.last_name,
            "profile_picture": user.profile_picture or user.instagram_profile_pic,
            "requested_at": req.created_at.isoformat() if req.created_at else None,
        }
        for req, user in rows
    ]
    return {"requests": requests, "count": len(requests)}


@router.post("/follow-requests/{requester_id}/accept")
async def accept_follow_request(
    requester_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Accept a follow request: creates the follow and notifies the requester"""
    result = await db.execute(
        select(FollowRequest).where(
            FollowRequest.requester_id == requester_id,
            FollowRequest.target_id == current_user.id
        )
    )
    request = result.scalar_one_or_none()
    if not request:
        raise HTTPException(status_code=404, detail="No pending request from this user")

    existing = await db.execute(
        select(Follow).where(
            Follow.follower_id == requester_id,
            Follow.following_id == current_user.id
        )
    )
    new_follow = None
    if not existing.scalar_one_or_none():
        new_follow = Follow(follower_id=requester_id, following_id=current_user.id)
        db.add(new_follow)
    await db.delete(request)
    await db.commit()

    if new_follow is not None:
        publish_admin_event("entity", {
            "entity": "follow",
            "op": "create",
            "id": new_follow.id,
            "user_ids": [requester_id, current_user.id],
        })

    await cache_delete(f"user_stats:{current_user.id}")
    await cache_delete(f"user_stats:{requester_id}")

    from services.apns_service import NotificationPayload, NotificationType
    from services.tasks import send_websocket_notification

    actor_name = current_user.nickname or current_user.first_name or "Someone"
    payload = NotificationPayload(
        notification_type=NotificationType.FOLLOW_REQUEST_ACCEPTED,
        title=actor_name,
        body="accepted your follow request",
        actor_id=current_user.id,
        actor_nickname=actor_name,
        actor_profile_picture=current_user.profile_picture or current_user.instagram_profile_pic
    )
    payload_dict = payload_to_dict(payload)
    await send_websocket_notification(requester_id, payload_dict)
    enqueue_notification(requester_id, payload_dict)

    return {"status": "success"}


@router.post("/follow-requests/{requester_id}/decline")
async def decline_follow_request(
    requester_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Decline a follow request (silent — the requester isn't notified)"""
    result = await db.execute(
        select(FollowRequest).where(
            FollowRequest.requester_id == requester_id,
            FollowRequest.target_id == current_user.id
        )
    )
    request = result.scalar_one_or_none()
    if not request:
        raise HTTPException(status_code=404, detail="No pending request from this user")

    await db.delete(request)
    await db.commit()

    return {"status": "success"}


@router.get("/me/following", response_model=List[SimpleUserResponse])
async def get_following(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Get list of users current user is following"""
    result = await db.execute(
        select(User).join(
            Follow, Follow.following_id == User.id
        ).where(Follow.follower_id == current_user.id)
    )
    users = result.scalars().all()
    return [
        SimpleUserResponse(
            id=u.id,
            nickname=u.nickname,
            first_name=u.first_name,
            last_name=u.last_name,
            profile_picture=u.profile_picture or u.instagram_profile_pic,
            employer=u.employer,
            instagram_handle=u.instagram_handle
        )
        for u in users
    ]


@router.get("/me/followers", response_model=List[SimpleUserResponse])
async def get_followers(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Get list of users following current user"""
    result = await db.execute(
        select(User).join(
            Follow, Follow.follower_id == User.id
        ).where(Follow.following_id == current_user.id)
    )
    users = result.scalars().all()
    return [
        SimpleUserResponse(
            id=u.id,
            nickname=u.nickname,
            first_name=u.first_name,
            last_name=u.last_name,
            profile_picture=u.profile_picture or u.instagram_profile_pic,
            employer=u.employer,
            instagram_handle=u.instagram_handle
        )
        for u in users
    ]


@router.get("/{user_id}/following", response_model=List[SimpleUserResponse])
async def get_user_following(
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Get list of users that a specific user is following"""
    # Verify user exists
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Private profiles hide their network from non-followers
    if user.is_private and user_id != current_user.id:
        viewer_follows = await db.execute(
            select(Follow).where(
                Follow.follower_id == current_user.id,
                Follow.following_id == user_id
            )
        )
        if not viewer_follows.scalar_one_or_none():
            return []

    result = await db.execute(
        select(User).join(
            Follow, Follow.following_id == User.id
        ).where(Follow.follower_id == user_id)
    )
    users = result.scalars().all()
    return [
        SimpleUserResponse(
            id=u.id,
            nickname=u.nickname,
            first_name=u.first_name,
            last_name=u.last_name,
            profile_picture=u.profile_picture or u.instagram_profile_pic,
            employer=u.employer
        )
        for u in users
    ]


@router.get("/{user_id}/followers", response_model=List[SimpleUserResponse])
async def get_user_followers(
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """Get list of users following a specific user"""
    # Verify user exists
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Private profiles hide their network from non-followers
    if user.is_private and user_id != current_user.id:
        viewer_follows = await db.execute(
            select(Follow).where(
                Follow.follower_id == current_user.id,
                Follow.following_id == user_id
            )
        )
        if not viewer_follows.scalar_one_or_none():
            return []

    result = await db.execute(
        select(User).join(
            Follow, Follow.follower_id == User.id
        ).where(Follow.following_id == user_id)
    )
    users = result.scalars().all()
    return [
        SimpleUserResponse(
            id=u.id,
            nickname=u.nickname,
            first_name=u.first_name,
            last_name=u.last_name,
            profile_picture=u.profile_picture or u.instagram_profile_pic,
            employer=u.employer
        )
        for u in users
    ]


@router.get("/{user_id}/profile", response_model=ProfileResponse)
async def get_user_profile(
    user_id: int,
    db: AsyncSession = Depends(get_async_session),
    current_user: User = Depends(get_current_user)
):
    """
    Get another user's profile with privacy controls and stats.

    Phone/email only visible if:
    - User has made them visible (phone_visible/email_visible = True) AND
    - Requesting user is geolocated at Art Basel Miami (can_post = True)

    Returns posts count, followers count, following count, and follow state.
    """
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()

    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Try to get cached stats
    cache_key = f"user_stats:{user_id}"
    cached_stats = await cache_get(cache_key)

    if cached_stats:
        followers_count = cached_stats["followers"]
        following_count = cached_stats["following"]
    else:
        # Get followers count (users following this user)
        followers_result = await db.execute(
            select(func.count(Follow.id)).where(Follow.following_id == user_id)
        )
        followers_count = followers_result.scalar() or 0

        # Get following count (users this user follows)
        following_result = await db.execute(
            select(func.count(Follow.id)).where(Follow.follower_id == user_id)
        )
        following_count = following_result.scalar() or 0

        # Cache stats for 5 minutes
        await cache_set(cache_key, {
            "followers": followers_count,
            "following": following_count
        }, ttl=300)

    # Check if current user follows this user (and get close friend status)
    follow_check = await db.execute(
        select(Follow).where(
            Follow.follower_id == current_user.id,
            Follow.following_id == user_id
        )
    )
    follow_record = follow_check.scalar_one_or_none()
    is_followed = follow_record is not None
    is_close_friend = follow_record.is_close_friend if follow_record else False

    # Check if this user follows current user (mutual check)
    reverse_follow_check = await db.execute(
        select(Follow).where(
            Follow.follower_id == user_id,
            Follow.following_id == current_user.id
        )
    )
    is_mutual = is_followed and reverse_follow_check.scalar_one_or_none() is not None

    # Conditional privacy: only show phone/email to geolocated users
    can_see_private = current_user.can_post  # Geolocated at Art Basel Miami

    # Private profile locked for non-followers: expose only identity basics
    # (name, avatar, counts) so the lock screen can render
    profile_locked = user.is_private and not is_followed

    follow_request_pending = False
    if profile_locked:
        pending_result = await db.execute(
            select(FollowRequest).where(
                FollowRequest.requester_id == current_user.id,
                FollowRequest.target_id == user_id
            )
        )
        follow_request_pending = pending_result.scalar_one_or_none() is not None

    return ProfileResponse(
        id=user.id,
        first_name=user.first_name,
        last_name=user.last_name,
        nickname=user.nickname,
        employer=None if profile_locked else user.employer,
        phone=user.phone if (user.phone_visible and can_see_private and not profile_locked) else None,
        email=user.email if (user.email_visible and can_see_private and not profile_locked) else None,
        profile_picture=user.profile_picture or user.instagram_profile_pic,
        instagram_handle=None if profile_locked else user.instagram_handle,
        instagram_profile_pic=user.instagram_profile_pic,
        has_profile=user.has_profile,
        followers_count=followers_count,
        following_count=following_count,
        is_followed_by_current_user=is_followed,
        is_close_friend=is_close_friend,
        is_mutual=is_mutual,
        is_private=user.is_private,
        follow_request_pending=follow_request_pending
    )


# Removed duplicate haversine_distance function - now imported from services.geofence


@router.post("/me/location", response_model=LocationResponse)
async def update_location(
    location: LocationUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Update user location and check if they're inside any launch-city geofence
    (LAUNCH_CITIES config + legacy BASEL_* center). Users within a geofence can
    post and like. Returns can_post based on distance to the nearest city.
    """
    from services.geofence import nearest_launch_city

    city, distance_km = nearest_launch_city(location.latitude, location.longitude)

    # Update user location
    current_user.last_location_lat = location.latitude
    current_user.last_location_lon = location.longitude
    current_user.last_location_update = datetime.now(timezone.utc)

    # Check if within the nearest city's geofence
    can_post = distance_km <= city["radius_km"]
    current_user.can_post = can_post

    await db.commit()

    publish_admin_event("location", {
        "user_id": current_user.id,
        "latitude": location.latitude,
        "longitude": location.longitude,
        "status": "live",
        "last_seen": current_user.last_location_update.isoformat(),
    })

    # Auto-checkout from venue if user has moved far enough away
    await auto_checkout_if_needed(db, current_user.id, location.latitude, location.longitude)

    from services.venue_forecast import scan_geofence_arrivals
    scan_geofence_arrivals(current_user.id, location.latitude, location.longitude)

    city_label = city["name"].title()
    if can_post:
        return LocationResponse(
            can_post=True,
            message=f"Welcome to {city_label}! You can now post and like.",
            distance_km=round(distance_km, 2)
        )
    else:
        return LocationResponse(
            can_post=False,
            message=f"You're {round(distance_km, 2)} km from {city_label}. Get closer to post and like!",
            distance_km=round(distance_km, 2)
        )


class HeartbeatRequest(BaseModel):
    latitude: float
    longitude: float


@router.post("/me/heartbeat", status_code=204)
async def heartbeat(
    data: HeartbeatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Location heartbeat — called every ~30s by the iOS app.
    Updates the user's last known position and sets a Redis online flag with 90s TTL.
    """
    current_user.last_location_lat = data.latitude
    current_user.last_location_lon = data.longitude
    current_user.last_location_update = datetime.now(timezone.utc)
    await db.commit()

    publish_admin_event("location", {
        "user_id": current_user.id,
        "latitude": data.latitude,
        "longitude": data.longitude,
        "status": "live",
        "last_seen": current_user.last_location_update.isoformat(),
    })

    from services.venue_forecast import scan_geofence_arrivals
    scan_geofence_arrivals(current_user.id, data.latitude, data.longitude)

    r = await get_redis()
    await r.set(f"user:alive:{current_user.id}", "1", ex=90)


@router.delete("/me", response_model=DeleteAccountResponse)
async def delete_account(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Permanently delete user account and all associated data.

    This endpoint:
    1. Deletes all follows (as follower and following)
    2. Deletes all refresh tokens
    3. Deletes all device tokens (push notifications)
    4. Deletes notification preferences
    5. Broadcasts checkout notification if user was checked in (so other users' maps update)
    6. Deletes profile picture file from disk
    7. Deletes user account (check-in deleted by CASCADE)

    All operations are performed in a transaction with rollback on failure.
    """
    # Capture user_id for error logging before any operations
    user_id = current_user.id

    try:
        deleted_counts = {
            "follows": 0,
            "refresh_tokens": 0,
            "files": 0
        }

        # 1. Delete follows (as follower)
        result = await db.execute(
            delete(Follow).where(Follow.follower_id == current_user.id)
        )
        follow_count = result.rowcount

        # Delete follows (as following)
        result = await db.execute(
            delete(Follow).where(Follow.following_id == current_user.id)
        )
        follow_count += result.rowcount
        deleted_counts["follows"] = follow_count

        # 2. Delete refresh tokens
        result = await db.execute(
            delete(RefreshToken).where(RefreshToken.user_id == current_user.id)
        )
        deleted_counts["refresh_tokens"] = result.rowcount

        # 3. Delete device tokens (push notification tokens)
        result = await db.execute(
            delete(DeviceToken).where(DeviceToken.user_id == current_user.id)
        )
        deleted_counts["device_tokens"] = result.rowcount

        # 4. Delete notification preferences
        await db.execute(
            delete(NotificationPreference).where(NotificationPreference.user_id == current_user.id)
        )

        # 5. Check for active check-in and broadcast checkout notification
        checkin_result = await db.execute(
            select(CheckIn).where(CheckIn.user_id == current_user.id)
        )
        active_checkin = checkin_result.scalar_one_or_none()
        if active_checkin:
            # Broadcast checkout to all connected clients before deleting
            await ws_manager.broadcast({
                "type": "venue_checkout",
                "place_id": active_checkin.place_id,
                "venue_name": active_checkin.venue_name,
                "user_id": current_user.id,
                "nickname": current_user.nickname,
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
            logger.info(
                "Broadcast checkout for deleted user",
                extra={"user_id": user_id, "place_id": active_checkin.place_id}
            )

        # 6. Delete profile picture file
        if current_user.profile_picture:
            profile_pic_path = Path(settings.UPLOAD_DIR) / current_user.profile_picture.lstrip("/files/")
            if profile_pic_path.exists():
                try:
                    os.remove(profile_pic_path)
                    deleted_counts["files"] += 1
                except Exception as e:
                    logger.warning("Failed to delete profile picture", extra={"profile_pic_path": str(profile_pic_path), "error": str(e)})

        # 7. Delete user account
        await db.delete(current_user)

        # Commit all changes
        await db.commit()

        logger.info(
            "Account deleted successfully",
            extra={"user_id": user_id, "deleted_counts": deleted_counts}
        )

        return DeleteAccountResponse(
            success=True,
            message="Account and all associated data permanently deleted",
            deleted_data=deleted_counts
        )

    except Exception as e:
        # Rollback on any error
        await db.rollback()
        logger.error("Error deleting account", exc_info=True, extra={"user_id": user_id, "error": str(e)})
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete account: {str(e)}"
        )


def generate_qr_token(user_id: int) -> str:
    """Generate a unique QR token for a user using SHA-256 hash"""
    data = f"{user_id}{settings.QR_SECRET_SALT}"
    return hashlib.sha256(data.encode()).hexdigest()


@router.get("/me/qr-token", response_model=QRTokenResponse)
async def get_qr_token(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Get or generate QR token for current user.

    The QR token is a static hash that never expires and can be shared
    via QR code for mutual connections.
    """
    # Generate token if doesn't exist
    if not current_user.qr_token:
        current_user.qr_token = generate_qr_token(current_user.id)
        await db.commit()
        await db.refresh(current_user)

    # Build full deep link URL for QR code
    qr_url = f"{settings.QR_DEEP_LINK_SCHEME}{current_user.qr_token}"

    return QRTokenResponse(qr_token=current_user.qr_token, qr_url=qr_url)


@router.get("/{user_id}/qr-token", response_model=QRTokenResponse)
async def get_user_qr_token(
    user_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Get another user's QR code deep link URL.
    """
    # Look up the user
    result = await db.execute(select(User).where(User.id == user_id))
    target_user = result.scalar_one_or_none()

    if not target_user:
        raise HTTPException(status_code=404, detail="User not found")

    # Generate token if doesn't exist
    if not target_user.qr_token:
        target_user.qr_token = generate_qr_token(target_user.id)
        await db.commit()
        await db.refresh(target_user)

    # Build full deep link URL for QR code
    qr_url = f"{settings.QR_DEEP_LINK_SCHEME}{target_user.qr_token}"

    return QRTokenResponse(qr_token=target_user.qr_token, qr_url=qr_url)


@router.post("/qr-connect", response_model=QRConnectResponse)
async def qr_connect(
    request: QRConnectRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Connect with another user via scanned QR code.

    Creates mutual follow relationship - both users follow each other.
    """
    # Look up user by QR token
    result = await db.execute(
        select(User).where(User.qr_token == request.qr_token)
    )
    target_user = result.scalar_one_or_none()

    if not target_user:
        raise HTTPException(status_code=404, detail="Invalid QR code")

    # Can't connect to yourself
    if target_user.id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot connect to yourself")

    # Check if already following
    result = await db.execute(
        select(Follow).where(
            Follow.follower_id == current_user.id,
            Follow.following_id == target_user.id
        )
    )
    existing_follow = result.scalar_one_or_none()

    if existing_follow:
        raise HTTPException(status_code=400, detail="Already connected")

    # Create mutual follows
    follow1 = Follow(follower_id=current_user.id, following_id=target_user.id)
    follow2 = Follow(follower_id=target_user.id, following_id=current_user.id)

    db.add(follow1)
    db.add(follow2)
    await db.commit()

    return QRConnectResponse(
        success=True,
        message=f"Connected with @{target_user.nickname or target_user.username}",
        connected_user=SimpleUserResponse(
            id=target_user.id,
            nickname=target_user.nickname,
            first_name=target_user.first_name,
            last_name=target_user.last_name,
            profile_picture=target_user.profile_picture or target_user.instagram_profile_pic,
            employer=target_user.employer,
            instagram_handle=target_user.instagram_handle
        )
    )


@router.get("/search", response_model=UserSearchResponse)
async def search_users(
    q: str,
    limit: int = 10,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_async_session)
):
    """
    Search users by nickname or Instagram handle for autocomplete.

    Designed for debounce-style search - returns matches as user types.
    Returns profile pictures for display in autocomplete dropdown.

    Parameters:
    - q: Search query (min 1 character). Searches both nickname and Instagram handle.
    - limit: Max results to return (default 10, max 50)

    Returns:
    - List of matching users with profile info and match_type indicator
    """
    # Validate query
    query = q.strip().lstrip('@').lower()
    if len(query) < 1:
        return UserSearchResponse(query=q, results=[], total_count=0)

    # Cap limit to prevent abuse
    limit = min(limit, 50)

    # Search for users matching nickname or instagram_handle (case-insensitive prefix match)
    # Uses ILIKE for case-insensitive matching with wildcard suffix for autocomplete
    search_pattern = f"{query}%"

    result = await db.execute(
        select(User)
        .where(
            User.is_active == True,
            User.id != current_user.id,  # Exclude current user
            or_(
                func.lower(User.nickname).like(search_pattern),
                func.lower(User.instagram_handle).like(search_pattern)
            )
        )
        .order_by(
            # Prioritize exact matches, then prefix matches
            func.length(User.nickname).asc()
        )
        .limit(limit)
    )
    users = result.scalars().all()

    # Build results with match type indicator
    search_results = []
    for user in users:
        # Determine which field matched
        nickname_lower = (user.nickname or "").lower()
        instagram_lower = (user.instagram_handle or "").lower()

        if nickname_lower.startswith(query):
            match_type = "nickname"
        elif instagram_lower.startswith(query):
            match_type = "instagram"
        else:
            match_type = "nickname"  # Fallback

        search_results.append(UserSearchResult(
            id=user.id,
            nickname=user.nickname,
            first_name=user.first_name,
            last_name=user.last_name,
            profile_picture=user.profile_picture or user.instagram_profile_pic,
            instagram_handle=user.instagram_handle,
            match_type=match_type
        ))

    return UserSearchResponse(
        query=q,
        results=search_results,
        total_count=len(search_results)
    )
