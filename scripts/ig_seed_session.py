"""
One-off: log into the app's Instagram account and seed the session into Redis.

Run this LOCALLY (residential IP) so any Instagram challenge can be resolved
interactively — the deployed server then reuses the seeded session from the
`ig_session` Redis key and never performs a fresh login from a datacenter IP.

Two login modes:
  1. Session cookie (preferred — bypasses password login, which Instagram
     often blocks for automated clients):
       IG_SESSIONID=<sessionid cookie> python scripts/ig_seed_session.py
     Get the cookie: log into instagram.com in a browser as the app account,
     then DevTools → Application → Cookies → instagram.com → `sessionid`.
  2. Password (IG_USERNAME / IG_PASSWORD from .env):
       python scripts/ig_seed_session.py

Seed Railway Redis by also setting REDIS_URL=<railway redis url>.
"""

import asyncio
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from instagrapi import Client

from core.config import settings
from services.redis import get_redis

REDIS_IG_SESSION = "ig_session"


async def main():
    sessionid = os.getenv("IG_SESSIONID", "").strip()
    client = Client()

    if sessionid:
        print("Logging in via browser session cookie ...")
        client.login_by_sessionid(sessionid)
    else:
        if not settings.IG_USERNAME or not settings.IG_PASSWORD:
            print("IG_USERNAME / IG_PASSWORD not set (or pass IG_SESSIONID)")
            sys.exit(1)
        print(f"Logging into Instagram as @{settings.IG_USERNAME} ...")
        client.login(settings.IG_USERNAME, settings.IG_PASSWORD)

    account = client.account_info()
    print(f"Login OK as @{account.username}")

    redis = await get_redis()
    await redis.set(REDIS_IG_SESSION, json.dumps(client.get_settings()))
    print(f"Session written to Redis key '{REDIS_IG_SESSION}' ({settings.REDIS_URL})")


if __name__ == "__main__":
    asyncio.run(main())
