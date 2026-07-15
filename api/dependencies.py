from fastapi import Depends, HTTPException, status, Request, Cookie
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from slowapi import Limiter
from slowapi.util import get_remote_address
from jose import JWTError
from typing import Optional

from db.database import get_async_session
from db.models import User
from services.auth_service import decode_access_token

security = HTTPBearer()
security_optional = HTTPBearer(auto_error=False)

# Rate limiter - uses client IP address for identification
limiter = Limiter(key_func=get_remote_address)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: AsyncSession = Depends(get_async_session)
) -> User:
    """
    Get current authenticated user from JWT access token.

    Validates:
    - Token signature and expiration
    - Token type is 'access' (not refresh)
    - User exists and is active
    """
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        token = credentials.credentials
        payload = decode_access_token(token)
        user_id = int(payload.get("sub"))

        result = await db.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user or not user.is_active:
            raise credentials_exception

        return user

    except JWTError:
        raise credentials_exception
    except (ValueError, TypeError):
        raise credentials_exception


async def resolve_admin_from_token(
    token: Optional[str],
    db: AsyncSession,
) -> Optional[User]:
    """
    Resolve an ``admin_token`` cookie/string to the active User it names.

    Shared resolution logic behind ``get_admin_user`` / ``get_admin_user_api``
    and the ``/ws/admin`` handshake. Returns the User when the token is a valid
    JWT and the user exists and is active — **regardless of admin status**.
    Returns ``None`` for a missing/invalid token or an unknown/inactive user.

    Admin-ness is intentionally NOT enforced here so callers can distinguish
    "unauthenticated" (``None``) from "authenticated but not an admin"
    (a returned User with ``is_admin`` False). Never raises.
    """
    if not token:
        return None

    try:
        payload = decode_access_token(token)
        user_id = int(payload.get("sub"))
    except (JWTError, ValueError, TypeError):
        return None

    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()

    if not user or not user.is_active:
        return None

    return user


async def get_admin_user(
    request: Request,
    admin_token: Optional[str] = Cookie(default=None),
    db: AsyncSession = Depends(get_async_session)
) -> User:
    """
    Get current admin user from session cookie (server-rendered pages).

    Validates:
    - Token exists in cookie
    - Token is valid JWT
    - User exists, is active, and is_admin=True

    Redirects (302 -> /admin/login) when unauthenticated; 403 for non-admins.
    """
    redirect_exception = HTTPException(
        status_code=status.HTTP_302_FOUND,
        detail="Not authenticated",
        headers={"Location": "/admin/login"}
    )

    forbidden_exception = HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Admin access required"
    )

    user = await resolve_admin_from_token(admin_token, db)
    if user is None:
        raise redirect_exception
    if not user.is_admin:
        raise forbidden_exception

    return user


async def get_admin_user_api(
    admin_token: Optional[str] = Cookie(default=None),
    db: AsyncSession = Depends(get_async_session)
) -> User:
    """
    Get current admin user from session cookie (JSON API / SPA).

    Same cookie and validation as ``get_admin_user`` but returns JSON errors
    suitable for a fetch client: 401 for a missing/invalid token or an
    unknown/inactive user, 403 for a valid non-admin.
    """
    user = await resolve_admin_from_token(admin_token, db)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    if not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    return user
