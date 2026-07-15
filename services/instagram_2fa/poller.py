"""Background polling task for Instagram follower detection"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

from core.config import settings
from services.redis import get_redis
from .client import get_ig_client
from .service import (
    get_all_pending_handles,
    get_verification,
    update_verification_status,
)
from .models import VerificationStatus

logger = logging.getLogger(__name__)

# Module-level task reference
_poller_task: Optional[asyncio.Task] = None
_running = False


async def _poll_followers():
    """
    Single poll iteration:
    1. If any verifications are pending, fetch the FULL follower list
    2. Match pending handles against it
    3. Send DM with verification code

    Matching against the full list (not a new-follower diff) means users who
    followed before requesting verification — or whose DM failed last tick —
    still get their code on the next poll.
    """
    # Skip all Instagram traffic while nothing is pending
    pending_handles = await get_all_pending_handles()
    if not pending_handles:
        return

    # Cross-worker lock: with multiple workers/instances, only one may DM per tick
    try:
        r = await get_redis()
        acquired = await r.set(
            "locks:ig_poll_tick", "1",
            nx=True, ex=max(settings.IG_POLL_INTERVAL - 5, 10)
        )
        if not acquired:
            return
    except Exception as e:
        logger.warning(f"IG poll lock unavailable, proceeding without it: {e}")

    ig_client = await get_ig_client()
    followers = await ig_client.get_followers()
    if not followers:
        return

    for handle, user_id in pending_handles.items():
        if handle not in followers:
            continue

        verification = await get_verification(user_id)
        if not verification or verification.status != VerificationStatus.PENDING:
            continue

        pk = await ig_client.get_user_pk_by_username(handle)
        if not pk:
            logger.warning(f"Could not resolve pk for @{handle}")
            continue

        message = (
            f"Your verification code is: {verification.verification_code}\n\n"
            f"Enter this code in the app to verify your Instagram account."
        )

        success = await ig_client.send_dm(pk, message)

        if success:
            await update_verification_status(
                user_id,
                VerificationStatus.CODE_SENT,
                dm_sent_at=datetime.now(timezone.utc)
            )
            logger.info(f"Verification DM sent to @{handle} for user {user_id}")
        else:
            logger.error(f"Failed to send verification DM to @{handle}")


async def _poller_loop():
    """Main polling loop"""
    global _running

    logger.info(f"Instagram poller started (interval: {settings.IG_POLL_INTERVAL}s)")

    while _running:
        try:
            await _poll_followers()
        except Exception as e:
            logger.error(f"Poller error: {e}", exc_info=True)

        await asyncio.sleep(settings.IG_POLL_INTERVAL)

    logger.info("Instagram poller stopped")


async def start_ig_poller():
    """Start the background poller task"""
    global _poller_task, _running

    if not settings.IG_USERNAME or not settings.IG_PASSWORD:
        logger.warning("Instagram credentials not configured, poller not started")
        return

    if _running:
        logger.warning("Instagram poller already running")
        return

    _running = True
    _poller_task = asyncio.create_task(_poller_loop())
    logger.info("Instagram poller task created")


async def stop_ig_poller():
    """Stop the background poller task"""
    global _poller_task, _running

    _running = False

    if _poller_task:
        _poller_task.cancel()
        try:
            await _poller_task
        except asyncio.CancelledError:
            pass
        _poller_task = None

    logger.info("Instagram poller stopped")
