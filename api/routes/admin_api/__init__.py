"""Admin JSON API consumed by the admin SPA (admin-ui/).

Every route in this package requires an authenticated admin via the
router-level dependency below — individual endpoints never re-check auth.
Module ownership: users.py + stats.py (be-api-users), social.py + content.py
(be-api-content). Shared Pydantic models live in schemas.py.
"""

from fastapi import APIRouter, Depends

from api.dependencies import get_admin_user_api

from . import content, ml, social, stats, users

router = APIRouter(
    prefix="/admin/api",
    tags=["admin-api"],
    dependencies=[Depends(get_admin_user_api)],
)

router.include_router(stats.router)
router.include_router(users.router)
router.include_router(social.router)
router.include_router(content.router)
router.include_router(ml.router)
