"""Shared Pydantic models for the admin API.

Field names mirror the frozen TypeScript contract in
admin-ui/src/api/types.ts — change them only in lockstep.
"""

from datetime import datetime
from typing import Generic, List, Literal, Optional, TypeVar

from pydantic import BaseModel

T = TypeVar("T")

CloseFriendStatus = Literal["none", "pending", "accepted"]
PresenceStatus = Literal["live", "recent", "stale"]


class Paginated(BaseModel, Generic[T]):
    items: List[T]
    total: int
    page: int
    pages: int


class UserSummary(BaseModel):
    id: int
    nickname: Optional[str] = None
    email: Optional[str] = None
    name: Optional[str] = None
    profile_pic: Optional[str] = None

    @classmethod
    def from_user(cls, user) -> "UserSummary":
        name = " ".join(filter(None, [user.first_name, user.last_name])) or None
        return cls(
            id=user.id,
            nickname=user.nickname,
            email=user.email,
            name=name,
            profile_pic=user.profile_picture or user.instagram_profile_pic,
        )


class AdminUserListItem(UserSummary):
    is_active: bool
    is_admin: bool
    can_post: bool
    is_private: bool
    instagram_verified: bool
    instagram_handle: Optional[str] = None
    created_at: Optional[datetime] = None
    follower_count: int
    following_count: int

    @classmethod
    def from_user(
        cls, user, follower_count: int = 0, following_count: int = 0
    ) -> "AdminUserListItem":
        name = " ".join(filter(None, [user.first_name, user.last_name])) or None
        return cls(
            id=user.id,
            nickname=user.nickname,
            email=user.email,
            name=name,
            profile_pic=user.profile_picture or user.instagram_profile_pic,
            is_active=bool(user.is_active),
            is_admin=bool(user.is_admin),
            can_post=bool(user.can_post),
            is_private=bool(user.is_private),
            instagram_verified=bool(user.instagram_verified),
            instagram_handle=user.instagram_handle,
            created_at=user.created_at,
            follower_count=follower_count,
            following_count=following_count,
        )


class FollowEdge(BaseModel):
    follow_id: int
    user: UserSummary
    created_at: Optional[datetime] = None
    is_sharing_location: bool
    close_friend_status: CloseFriendStatus

    @classmethod
    def from_follow(cls, follow, other) -> "FollowEdge":
        return cls(
            follow_id=follow.id,
            user=UserSummary.from_user(other),
            created_at=follow.created_at,
            is_sharing_location=bool(follow.is_sharing_location),
            close_friend_status=follow.close_friend_status or "none",
        )


class LastLocation(BaseModel):
    latitude: float
    longitude: float
    updated_at: Optional[datetime] = None


class AdminUserDetail(AdminUserListItem):
    apple_user_id: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    phone: Optional[str] = None
    linkedin_handle: Optional[str] = None
    employer: Optional[str] = None
    bio: Optional[str] = None
    last_location: Optional[LastLocation] = None
    followers: List[FollowEdge] = []
    following: List[FollowEdge] = []

    @classmethod
    def build(cls, user, followers, following) -> "AdminUserDetail":
        """Assemble the full detail DTO.

        ``followers`` are Follow rows where this user is the followed party
        (each edge's "other" user is ``follow.follower``); ``following`` are
        rows where this user is the follower (other is ``follow.following``).
        Both must be loaded with their linked user.
        """
        last_location = None
        if user.last_location_lat is not None and user.last_location_lon is not None:
            last_location = LastLocation(
                latitude=user.last_location_lat,
                longitude=user.last_location_lon,
                updated_at=user.last_location_update,
            )
        name = " ".join(filter(None, [user.first_name, user.last_name])) or None
        return cls(
            id=user.id,
            nickname=user.nickname,
            email=user.email,
            name=name,
            profile_pic=user.profile_picture or user.instagram_profile_pic,
            is_active=bool(user.is_active),
            is_admin=bool(user.is_admin),
            can_post=bool(user.can_post),
            is_private=bool(user.is_private),
            instagram_verified=bool(user.instagram_verified),
            instagram_handle=user.instagram_handle,
            created_at=user.created_at,
            follower_count=len(followers),
            following_count=len(following),
            apple_user_id=user.apple_user_id,
            first_name=user.first_name,
            last_name=user.last_name,
            phone=user.phone,
            linkedin_handle=user.linkedin_handle,
            employer=user.employer,
            bio=user.bio,
            last_location=last_location,
            followers=[FollowEdge.from_follow(f, f.follower) for f in followers],
            following=[FollowEdge.from_follow(f, f.following) for f in following],
        )


class AdminUserCreate(BaseModel):
    nickname: Optional[str] = None
    email: Optional[str] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    phone: Optional[str] = None
    instagram_handle: Optional[str] = None
    linkedin_handle: Optional[str] = None
    employer: Optional[str] = None
    bio: Optional[str] = None
    is_active: Optional[bool] = None
    is_admin: Optional[bool] = None
    can_post: Optional[bool] = None
    is_private: Optional[bool] = None


class AdminUserUpdate(AdminUserCreate):
    instagram_verified: Optional[bool] = None


class UserLocationRow(BaseModel):
    id: int
    nickname: Optional[str] = None
    profile_pic: Optional[str] = None
    latitude: float
    longitude: float
    status: PresenceStatus
    is_online: bool
    source: Literal["location", "checkin"]
    last_seen: Optional[str] = None
    venue_name: Optional[str] = None
    place_id: Optional[str] = None


class DashboardStats(BaseModel):
    users: int
    checkins: int
    bounces: int
    places: int
    follows: int
    active_checkins: int
    active_bounces: int
    recent_users: int


class AdminMe(UserSummary):
    is_admin: bool


class AdminConfig(BaseModel):
    google_maps_api_key: str
