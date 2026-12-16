"""Per-venue attendance forecasting for upcoming bounces.

Probabilistic model (closed-form Bayesian, updated live as people arrive):

1. ARRIVAL PROBABILITY — each invitee i is an independent Bernoulli arrival
   with probability p_i:
     * arrived (BounceArrival row)      -> 1.0
     * declined                         -> P_DECLINED
     * accepted / creator               -> personal follow-through posterior
     * pending / maybe                  -> posterior * PENDING_SHRINK
   Personal follow-through is a Beta(BETA_PRIOR_A, BETA_PRIOR_B) posterior
   mean over the user's history: of their past accepted/created bounces at a
   known place, the fraction where a CheckInHistory row at that place falls
   within [bounce_time - 1h, bounce_time + 3h]. Posterior mean
   (a + shown) / (a + b + committed): cold start 0.6, moved by evidence.

2. TIME DYNAMICS — before bounce_time p is unchanged; once an invitee is
   minutes_late past it without arriving, p *= exp(-minutes_late /
   LATE_DECAY_MINUTES). Arrived users stay at 1.0.

3. VENUE AGGREGATE — over the venue's bounces in [now - 3h, now + 24h]
   (or an explicit [window_start, window_end] override), users appearing in
   several bounces are deduped at their max p. Headcount is Poisson-binomial:
   expected = sum(p_i), variance = sum(p_i * (1 - p_i)), ~90% interval
   expected +/- 1.64 * sqrt(variance), floored at the number of confirmed
   arrivals. ``include_people=True`` additionally returns the per-user
   breakdown behind the aggregate (deduped arrival probability, status,
   bounce ids, follow-through posterior) for admin introspection.

4. TIMELINE — cumulative expected arrivals in 30-min buckets. Each unarrived
   invitee's mass is spread around their bounce_time with a fixed offset
   profile (ARRIVAL_PROFILE): 20% in the 30 min before, 50% in the first
   30 min after, 30% over the following hour. Arrived users are unit mass at
   their arrived_at bucket, so the timeline's final value equals expected.

The math is pure (plain dicts in/out, no DB); thin async loaders below feed
it from Postgres, and fire-and-forget hooks record arrivals from location
updates (mirroring services.recommendations.log_place_event).
"""

import asyncio
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from db.database import create_async_session
from db.models import (
    Bounce,
    BounceArrival,
    BounceAttendee,
    BounceInvite,
    CheckInHistory,
)

logger = logging.getLogger(__name__)

# --- Arrival probability ---
BETA_PRIOR_A = 3.0            # prior "shown up" pseudo-counts
BETA_PRIOR_B = 2.0            # prior "flaked" pseudo-counts (cold start = 0.6)
P_DECLINED = 0.05
PENDING_SHRINK = 0.5
LATE_DECAY_MINUTES = 45.0

# --- Follow-through history (approximated from CheckInHistory) ---
SHOWUP_BEFORE_MIN = 60        # check-in this early before bounce_time counts
SHOWUP_AFTER_MIN = 180        # ... or this late after it
HISTORY_WINDOW_DAYS = 120
MAX_HISTORY_ROWS = 20000

# --- Venue aggregation window ---
FORECAST_LOOKBACK_HOURS = 3
FORECAST_LOOKAHEAD_HOURS = 24
INTERVAL_Z = 1.64             # ~90% two-sided normal quantile

# --- Timeline ---
BUCKET_MINUTES = 30
MAX_TIMELINE_BUCKETS = 200
# Arrival-offset profile: (bucket-start offset from bounce_time in minutes,
# fraction of the invitee's mass landing in that 30-min bucket).
# 20% show up early, 50% in the first half hour, 30% trickle in the next hour.
ARRIVAL_PROFILE = ((-30, 0.20), (0, 0.50), (30, 0.15), (60, 0.15))

# --- Geofence arrival detection ---
GEOFENCE_RADIUS_M = 150.0
GEOFENCE_LOOKBACK_HOURS = 3
GEOFENCE_LOOKAHEAD_HOURS = 1  # a pass-by hours early must not count as arrival


# ---------------------------------------------------------------- pure math


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def within_geofence(lat1: float, lng1: float, lat2: float, lng2: float,
                    radius_m: float = GEOFENCE_RADIUS_M) -> bool:
    return haversine_m(lat1, lng1, lat2, lng2) <= radius_m


def follow_through_posterior(n_shown_up: int, n_committed: int) -> float:
    """Beta(BETA_PRIOR_A, BETA_PRIOR_B) posterior mean of personal follow-through."""
    shown = max(0, int(n_shown_up))
    committed = max(shown, int(n_committed))
    return (BETA_PRIOR_A + shown) / (BETA_PRIOR_A + BETA_PRIOR_B + committed)


def arrival_probability(role: str, n_shown_up: int = 0, n_committed: int = 0,
                        minutes_late: float = 0.0, arrived: bool = False) -> float:
    """P(invitee shows up) given their invite role, personal history and lateness.

    role: 'creator' | 'accepted' | 'pending' | 'maybe' | 'declined'
    minutes_late: minutes past bounce_time (<= 0 means the bounce hasn't started).
    """
    if arrived:
        return 1.0
    if role == 'declined':
        p = P_DECLINED
    else:
        p = follow_through_posterior(n_shown_up, n_committed)
        if role not in ('accepted', 'creator'):
            p *= PENDING_SHRINK
    if minutes_late > 0:
        p *= math.exp(-minutes_late / LATE_DECAY_MINUTES)
    return p


def _ensure_aware(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def _resolve_window(now: datetime, window_start: Optional[datetime] = None,
                    window_end: Optional[datetime] = None) -> tuple:
    """Forecast window bounds: explicit datetimes when given (naive -> UTC),
    otherwise the default [now - lookback, now + lookahead]."""
    start = (_ensure_aware(window_start) if window_start
             else now - timedelta(hours=FORECAST_LOOKBACK_HOURS))
    end = (_ensure_aware(window_end) if window_end
           else now + timedelta(hours=FORECAST_LOOKAHEAD_HOURS))
    return start, end


def forecast_venue(venue: dict, bounces: list, invitees: list, now: datetime,
                   include_people: bool = False) -> dict:
    """Poisson-binomial attendance forecast for one venue. Pure — no DB.

    venue:    {place_id, name, lat, lng}
    bounces:  [{bounce_id, title, bounce_time}]
    invitees: [{user_id, bounce_id, role, n_shown_up, n_committed,
                arrived_at: datetime|None}]

    ``include_people=True`` adds a "people" key: one row per deduped user
    (their max-p entry, exactly the aggregate's dedupe) with p, status,
    all bounce ids they appear in here, and their follow-through posterior.
    The default output is unchanged.
    """
    now = _ensure_aware(now)
    by_bounce = {b["bounce_id"]: b for b in bounces}

    # Per-invitee probability
    entries = []
    for inv in invitees:
        b = by_bounce.get(inv["bounce_id"])
        if b is None:
            continue
        bt = _ensure_aware(b["bounce_time"])
        arrived_at = inv.get("arrived_at")
        arrived_at = _ensure_aware(arrived_at) if arrived_at else None
        minutes_late = (now - bt).total_seconds() / 60.0
        p = arrival_probability(
            inv.get("role", "pending"),
            inv.get("n_shown_up", 0), inv.get("n_committed", 0),
            minutes_late=minutes_late, arrived=arrived_at is not None,
        )
        entries.append({
            "user_id": inv["user_id"], "bounce_id": inv["bounce_id"],
            "p": p, "bounce_time": bt, "arrived_at": arrived_at,
            "role": inv.get("role", "pending"),
            "n_shown_up": inv.get("n_shown_up", 0),
            "n_committed": inv.get("n_committed", 0),
        })

    # Per-bounce breakdown (no cross-bounce dedupe: each card is that bounce's own view)
    bounce_stats = []
    for b in bounces:
        bes = [e for e in entries if e["bounce_id"] == b["bounce_id"]]
        bounce_stats.append({
            "bounce_id": b["bounce_id"],
            "title": b.get("title"),
            "bounce_time": _ensure_aware(b["bounce_time"]).isoformat(),
            "expected": round(sum(e["p"] for e in bes), 2),
            "arrived": sum(1 for e in bes if e["arrived_at"] is not None),
            "invited": len(bes),
        })

    # Venue aggregate: dedupe users at their max p (arrived==1.0 always wins)
    best: dict = {}
    for e in entries:
        cur = best.get(e["user_id"])
        if cur is None or e["p"] > cur["p"]:
            best[e["user_id"]] = e

    expected = sum(e["p"] for e in best.values())
    variance = sum(e["p"] * (1.0 - e["p"]) for e in best.values())
    sd = math.sqrt(max(variance, 0.0))
    arrived_count = sum(1 for e in best.values() if e["arrived_at"] is not None)
    low = max(float(arrived_count), expected - INTERVAL_Z * sd)
    high = max(expected + INTERVAL_Z * sd, low)

    # Timeline: cumulative expected arrivals in 30-min buckets
    timeline = []
    if bounces:
        first_bt = min(_ensure_aware(b["bounce_time"]) for b in bounces)
        last_bt = max(_ensure_aware(b["bounce_time"]) for b in bounces)
        start = min(now, first_bt - timedelta(hours=1))
        end = last_bt + timedelta(hours=2)
        step = timedelta(minutes=BUCKET_MINUTES)
        n_buckets = int(math.ceil((end - start) / step))
        n_buckets = max(1, min(n_buckets, MAX_TIMELINE_BUCKETS))

        def bucket_of(t: datetime) -> int:
            idx = int((t - start).total_seconds() // (BUCKET_MINUTES * 60))
            return min(max(idx, 0), n_buckets - 1)  # clamp conserves mass

        mass = [0.0] * n_buckets
        for e in best.values():
            if e["arrived_at"] is not None:
                mass[bucket_of(e["arrived_at"])] += 1.0
            else:
                for off_min, frac in ARRIVAL_PROFILE:
                    t = e["bounce_time"] + timedelta(minutes=off_min)
                    mass[bucket_of(t)] += frac * e["p"]

        cum = 0.0
        for i in range(n_buckets):
            cum += mass[i]
            timeline.append({
                "t_iso": (start + i * step).isoformat(),
                "expected_cumulative": round(cum, 3),
            })

    result = {
        "place_id": venue.get("place_id"),
        "name": venue.get("name"),
        "lat": venue.get("lat"),
        "lng": venue.get("lng"),
        "expected": round(expected, 2),
        "low": round(low, 2),
        "high": round(high, 2),
        "arrived_count": arrived_count,
        "invited_count": len(best),
        "bounces": bounce_stats,
        "timeline": timeline,
    }

    if include_people:
        bounce_ids_of: dict = {}
        for e in entries:
            bounce_ids_of.setdefault(e["user_id"], set()).add(e["bounce_id"])
        people = []
        for uid, e in best.items():
            arrived = e["arrived_at"] is not None
            people.append({
                "user_id": uid,
                "p": e["p"],
                "status": "arrived" if arrived else e["role"],
                "role": e["role"],
                "arrived_at": e["arrived_at"].isoformat() if arrived else None,
                "bounce_ids": sorted(bounce_ids_of.get(uid, ())),
                "n_shown_up": e["n_shown_up"],
                "n_committed": e["n_committed"],
                "follow_through_posterior": follow_through_posterior(
                    e["n_shown_up"], e["n_committed"]),
                "minutes_late": None if arrived else round(
                    max(0.0, (now - e["bounce_time"]).total_seconds() / 60.0), 1),
            })
        people.sort(key=lambda row: (-row["p"], row["user_id"]))
        result["people"] = people

    return result


# ---------------------------------------------------------------- DB loaders


async def _load_follow_through(db: AsyncSession, user_ids: set,
                               now: datetime) -> dict:
    """(n_shown_up, n_committed) per user from past commitments x CheckInHistory."""
    if not user_ids:
        return {}
    history_cutoff = now - timedelta(days=HISTORY_WINDOW_DAYS)
    settled_cutoff = now - timedelta(minutes=SHOWUP_AFTER_MIN)  # outcome is known

    # Archived bounces were cancelled — nobody could show up to one, so they
    # are not settled commitments and must not read as no-shows.
    created = (await db.execute(
        select(Bounce.creator_id, Bounce.place_id, Bounce.bounce_time)
        .where(
            Bounce.creator_id.in_(user_ids),
            Bounce.status == 'active',
            Bounce.place_id.isnot(None),
            Bounce.bounce_time >= history_cutoff,
            Bounce.bounce_time <= settled_cutoff,
        )
    )).all()

    accepted = (await db.execute(
        select(BounceInvite.user_id, Bounce.place_id, Bounce.bounce_time)
        .join(Bounce, BounceInvite.bounce_id == Bounce.id)
        .where(
            BounceInvite.user_id.in_(user_ids),
            BounceInvite.status == 'accepted',
            Bounce.status == 'active',
            Bounce.place_id.isnot(None),
            Bounce.bounce_time >= history_cutoff,
            Bounce.bounce_time <= settled_cutoff,
        )
    )).all()

    commitments = list(created) + list(accepted)
    if not commitments:
        return {}

    checkins = (await db.execute(
        select(CheckInHistory.user_id, CheckInHistory.place_id,
               CheckInHistory.checked_in_at)
        .where(
            CheckInHistory.user_id.in_(user_ids),
            CheckInHistory.checked_in_at >= history_cutoff - timedelta(minutes=SHOWUP_BEFORE_MIN),
        )
        .order_by(CheckInHistory.checked_in_at.desc())
        .limit(MAX_HISTORY_ROWS)
    )).all()

    visits: dict = {}
    for uid, pid, ts in checkins:
        visits.setdefault((uid, pid), []).append(_ensure_aware(ts))

    counts: dict = {}
    for uid, pid, bt in commitments:
        bt = _ensure_aware(bt)
        shown, committed = counts.get(uid, (0, 0))
        lo = bt - timedelta(minutes=SHOWUP_BEFORE_MIN)
        hi = bt + timedelta(minutes=SHOWUP_AFTER_MIN)
        arrived = any(lo <= ts <= hi for ts in visits.get((uid, pid), ()))
        counts[uid] = (shown + (1 if arrived else 0), committed + 1)
    return counts


async def load_venue_forecasts(db: AsyncSession, now: Optional[datetime] = None,
                               lat: Optional[float] = None, lng: Optional[float] = None,
                               radius_m: float = 5000.0,
                               window_start: Optional[datetime] = None,
                               window_end: Optional[datetime] = None,
                               place_id: Optional[str] = None,
                               include_people: bool = False) -> list:
    """Forecast payloads for every venue with bounces in the window, expected desc.

    Aggregates over ALL active bounces at the venue regardless of bounce
    visibility — the forecast is a how-busy-will-it-be signal, not a feed.
    ``window_start``/``window_end`` override the default [now - 3h, now + 24h]
    window, ``place_id`` restricts to one venue, and ``include_people``
    forwards the per-user breakdown; defaults reproduce the public payload
    exactly."""
    now = now or datetime.now(timezone.utc)
    start, end = _resolve_window(now, window_start, window_end)

    conditions = [
        Bounce.status == 'active',
        Bounce.bounce_time >= start,
        Bounce.bounce_time <= end,
    ]
    if place_id is not None:
        conditions.append(Bounce.place_id == place_id)
    bounces = (await db.execute(select(Bounce).where(*conditions))).scalars().all()
    if not bounces:
        return []

    bounce_ids = [b.id for b in bounces]
    invites = (await db.execute(
        select(BounceInvite.bounce_id, BounceInvite.user_id, BounceInvite.status)
        .where(BounceInvite.bounce_id.in_(bounce_ids))
    )).all()
    arrivals = (await db.execute(
        select(BounceArrival.bounce_id, BounceArrival.user_id, BounceArrival.arrived_at)
        .where(BounceArrival.bounce_id.in_(bounce_ids))
    )).all()
    arrived_at_map = {(bid, uid): _ensure_aware(ts) for bid, uid, ts in arrivals}

    user_ids = ({b.creator_id for b in bounces} |
                {uid for _, uid, _ in invites} |
                {uid for _, uid in arrived_at_map})
    ft_counts = await _load_follow_through(db, user_ids, now)

    # Group bounces by venue and assemble plain-data inputs for the pure core
    venues: dict = {}
    invitees_by_key: dict = {}
    key_of: dict = {}
    for b in bounces:
        key = b.place_id or f"venue:{round(b.latitude, 5)},{round(b.longitude, 5)}"
        key_of[b.id] = key
        v = venues.setdefault(key, {
            "venue": {"place_id": b.place_id, "name": b.venue_name,
                      "lat": b.latitude, "lng": b.longitude},
            "bounces": [],
        })
        v["bounces"].append({
            "bounce_id": b.id, "title": b.message or b.venue_name,
            "bounce_time": b.bounce_time,
        })

    def add_invitee(bounce_id: int, user_id: int, role: str):
        shown, committed = ft_counts.get(user_id, (0, 0))
        invitees_by_key.setdefault(key_of[bounce_id], []).append({
            "user_id": user_id, "bounce_id": bounce_id, "role": role,
            "n_shown_up": shown, "n_committed": committed,
            "arrived_at": arrived_at_map.get((bounce_id, user_id)),
        })

    seen = set()
    for b in bounces:
        add_invitee(b.id, b.creator_id, "creator")
        seen.add((b.id, b.creator_id))
    for bid, uid, status in invites:
        if (bid, uid) not in seen:
            add_invitee(bid, uid, status or "pending")
            seen.add((bid, uid))
    for bid, uid in arrived_at_map:  # walk-ins with no invite row
        if (bid, uid) not in seen and bid in key_of:
            add_invitee(bid, uid, "accepted")
            seen.add((bid, uid))

    results = []
    for key, v in venues.items():
        venue = v["venue"]
        if lat is not None and lng is not None:
            if venue["lat"] is None or venue["lng"] is None:
                continue
            if haversine_m(lat, lng, venue["lat"], venue["lng"]) > radius_m:
                continue
        results.append(forecast_venue(venue, v["bounces"],
                                      invitees_by_key.get(key, []), now,
                                      include_people=include_people))
    results.sort(key=lambda r: r["expected"], reverse=True)
    return results


# ---------------------------------------------------------------- arrival hooks


async def _insert_arrival(session: AsyncSession, bounce_id: int, user_id: int,
                          method: str) -> bool:
    existing = (await session.execute(
        select(BounceArrival.id).where(
            BounceArrival.bounce_id == bounce_id,
            BounceArrival.user_id == user_id,
        )
    )).first()
    if existing:
        return False
    session.add(BounceArrival(bounce_id=bounce_id, user_id=user_id, method=method))
    try:
        await session.commit()
        return True
    except IntegrityError:  # lost the unique-constraint race — already arrived
        await session.rollback()
        return False


def record_arrival(user_id: int, bounce_id: int, method: str = "checkin"):
    """Fire-and-forget idempotent arrival insert (explicit check-in path)."""
    async def _rec():
        try:
            async with create_async_session() as session:
                if await _insert_arrival(session, bounce_id, user_id, method):
                    logger.info(f"Arrival: user {user_id} at bounce {bounce_id} ({method})")
        except Exception as e:
            logger.debug(f"arrival record failed: {e}")
    try:
        asyncio.create_task(_rec())
    except RuntimeError:
        pass


def scan_geofence_arrivals(user_id: int, lat: float, lng: float,
                           method: str = "geofence"):
    """Fire-and-forget: mark the user arrived at any of their upcoming/current
    bounces (creator, accepted invite, or attendee) whose venue is within
    GEOFENCE_RADIUS_M of the reported location."""
    async def _scan():
        try:
            async with create_async_session() as session:
                now = datetime.now(timezone.utc)
                rows = (await session.execute(
                    select(Bounce.id, Bounce.latitude, Bounce.longitude)
                    .where(
                        Bounce.status == 'active',
                        Bounce.bounce_time >= now - timedelta(hours=GEOFENCE_LOOKBACK_HOURS),
                        Bounce.bounce_time <= now + timedelta(hours=GEOFENCE_LOOKAHEAD_HOURS),
                        or_(
                            Bounce.creator_id == user_id,
                            Bounce.id.in_(
                                select(BounceInvite.bounce_id).where(
                                    BounceInvite.user_id == user_id,
                                    BounceInvite.status == 'accepted',
                                )
                            ),
                            Bounce.id.in_(
                                select(BounceAttendee.bounce_id).where(
                                    BounceAttendee.user_id == user_id,
                                )
                            ),
                        ),
                    )
                )).all()
                for bid, blat, blng in rows:
                    if blat is None or blng is None:
                        continue
                    if within_geofence(lat, lng, blat, blng):
                        if await _insert_arrival(session, bid, user_id, method):
                            logger.info(f"Arrival: user {user_id} at bounce {bid} ({method})")
        except Exception as e:
            logger.debug(f"geofence arrival scan failed: {e}")
    try:
        asyncio.create_task(_scan())
    except RuntimeError:
        pass
