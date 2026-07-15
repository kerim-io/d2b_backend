"""Admin entry points: server-rendered login + SPA serving.

Everything else that used to live here (Jinja CRUD pages) moved to the JSON
API in api.routes.admin_api, consumed by the admin SPA (admin-ui/, built to
static/admin-ui/). main.py includes admin_api.router BEFORE this router so
/admin/api/* never reaches the SPA catch-all below.
"""

from pathlib import Path

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.dependencies import get_admin_user
from db.database import get_async_session
from db.models import User
from services.auth_service import create_access_token

router = APIRouter(prefix="/admin", tags=["admin"])
templates = Jinja2Templates(directory="templates")

SPA_INDEX = Path("static/admin-ui/index.html")


def _safe_next(next_url: str | None) -> str:
    """Only allow same-panel redirect targets (no open redirects)."""
    if next_url and next_url.startswith("/admin") and not next_url.startswith("//"):
        return next_url
    return "/admin/"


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
    email: str = Form(...),
    password: str = Form(...),
    db: AsyncSession = Depends(get_async_session)
):
    """Process admin login."""
    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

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

    token = create_access_token(data={"sub": str(user.id)})

    response = RedirectResponse(
        url=_safe_next(request.query_params.get("next")), status_code=302
    )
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
# SPA (declared last so /login, /logout and the earlier-included /admin/api/*
# routes win; {path:path} catches every client-side route for the router)
# ============================================================================

def _spa_response() -> FileResponse | HTMLResponse:
    if not SPA_INDEX.is_file():
        return HTMLResponse(
            "<h1>Admin UI not built</h1>"
            "<p>Run <code>cd admin-ui && npm install && npm run build</code>.</p>",
            status_code=503,
        )
    # no-store: index.html references content-hashed assets; always revalidate.
    return FileResponse(SPA_INDEX, headers={"Cache-Control": "no-store"})


@router.get("", include_in_schema=False)
@router.get("/", include_in_schema=False)
async def admin_spa_root(admin: User = Depends(get_admin_user)):
    return _spa_response()


@router.get("/{path:path}", include_in_schema=False)
async def admin_spa_catchall(path: str, admin: User = Depends(get_admin_user)):
    return _spa_response()
