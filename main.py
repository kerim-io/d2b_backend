import os

# Must run before anything imports numpy: the recsys/matching fits are
# thousands of tiny (32x32) BLAS solves, and multithreaded BLAS pays a
# per-call dispatch cost 100-1000x larger than the math itself. Measured
# on the EM fit loops: 62 ms/row multithreaded vs 0.085 ms single-threaded.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api.routes import instagram_verify
from services.instagram_2fa import start_ig_poller, stop_ig_poller
from api.dependencies import limiter
from api.routes import (
    admin,
    admin_api,
    auth,
    bounce_share,
    bounces,
    checkins,
    close_friends,
    featured,
    geocoding,
    images,
    matching,
    messages,
    nearby,
    notifications,
    suggestions,
    users,
    venue_feed,
    venue_forecast,
    websocket,
)
from api.routes.close_friends import start_silent_push_loop, stop_silent_push_loop
from api.routes.websocket import manager as ws_manager
from core.config import settings
from db.database import create_db_and_tables
from services.redis import close_redis

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Set specific log levels
logging.getLogger("uvicorn.access").setLevel(
    logging.WARNING
)  # Reduce noise from access logs
logging.getLogger("sqlalchemy.engine").setLevel(
    logging.WARNING
)  # Reduce SQL query logs


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio

    logger = logging.getLogger(__name__)

    # Initialize database (with timeout so slow DB doesn't block startup)
    try:
        await asyncio.wait_for(create_db_and_tables(), timeout=30)
        logger.info("Database initialized")
    except asyncio.TimeoutError:
        logger.error("Database initialization timed out after 30s — continuing anyway")
    except Exception as e:
        logger.error(f"Database initialization failed: {e} — continuing anyway")

    # Start WebSocket Redis subscriber (non-blocking)
    try:
        await asyncio.wait_for(ws_manager.start_subscriber(), timeout=10)
        logger.info("Redis subscriber started")
    except asyncio.TimeoutError:
        logger.warning("Redis subscriber timed out — will retry in background")
    except Exception as e:
        logger.warning(f"Redis subscriber failed: {e}")

    # Start silent push loop for background location sharing
    await start_silent_push_loop()
    # Instagram verification poller (no-op if IG credentials unset)
    await start_ig_poller()

    logger.info("Application startup complete")
    yield
    # Cleanup
    await stop_ig_poller()
    await stop_silent_push_loop()
    await close_redis()


app = FastAPI(
    title="Bouce API",
    description="Micro social media for Art Basel Miami",
    version="1.0.0",
    lifespan=lifespan,
)

# Rate limiting
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add CORS middleware for WebSocket and HTTP connections
# Configure based on environment (development vs production)
allowed_origins = (
    settings.ALLOWED_ORIGINS.split(",")
    if hasattr(settings, "ALLOWED_ORIGINS") and settings.ALLOWED_ORIGINS
    else ["*"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,  # Use environment-specific origins
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# Create upload directory
uploads_dir = Path(settings.UPLOAD_DIR)
uploads_dir.mkdir(exist_ok=True)
app.mount("/files", StaticFiles(directory=settings.UPLOAD_DIR), name="files")

# Static files for admin dashboard
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Admin SPA hashed assets (built by admin-ui; index.html served by admin.router).
# Mounted before routers so it wins over the /admin/{path:path} SPA catch-all.
admin_ui_assets = Path("static/admin-ui/assets")
if admin_ui_assets.is_dir():
    app.mount("/admin/assets", StaticFiles(directory=admin_ui_assets), name="admin-ui-assets")

# Include routers
app.include_router(auth.router)
app.include_router(users.router)
app.include_router(close_friends.router)
app.include_router(websocket.router)
app.include_router(geocoding.router)
app.include_router(bounces.router)
app.include_router(notifications.router)
app.include_router(checkins.router)
# admin_api must precede admin: the SPA catch-all in admin.router would
# otherwise swallow /admin/api/* paths.
app.include_router(admin_api.router)
app.include_router(admin.router)
app.include_router(bounce_share.router)
app.include_router(venue_feed.router)
app.include_router(nearby.router)
app.include_router(featured.router)
app.include_router(messages.router)
app.include_router(suggestions.router)
app.include_router(images.router)
app.include_router(matching.router)
app.include_router(instagram_verify.router)
app.include_router(venue_forecast.router)


@app.get("/")
async def root():
    return {"message": "Bounce API", "status": "running"}


@app.get("/health")
async def health():
    from services.redis import get_redis

    redis_ok = False
    try:
        redis = await get_redis()
        await redis.ping()
        redis_ok = True
    except Exception:
        pass

    return {"status": "healthy", "redis": "connected" if redis_ok else "disconnected"}
