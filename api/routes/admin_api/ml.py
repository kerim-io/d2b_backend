"""Admin JSON API: ML model introspection (matching, recsys, venue forecast).

Four admin surfaces over the real fitted models — ranked connection
probabilities per user, the full Bayesian pair story, per-venue forecasts
with the per-person breakdown, and group simulation — plus a transparency
endpoint exposing everything the models learned (or honestly did not:
unlearned components are null, never defaulted to look like data).

Auth is enforced at the package router level (see __init__.py) — endpoints
here never re-check it. Response models are declared inline per repo
convention; heavy math lives in services.ml_insights, this module only owns
parameter validation and the batched display-field queries (one user query
and at most one place query per response — never per-row).
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from db.database import get_async_session
from db.models import Bounce, Place, User
from services import ml_insights, venue_forecast
from services.matching import get_matching_model
from services.recommendations import get_model as get_recsys_model
from services.venue_forecast import _ensure_aware, _resolve_window, load_venue_forecasts

from .schemas import UserSummary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ml", tags=["admin-ml"])

MAX_CANDIDATES = 5000            # ranked-connections scoring cap
MAX_GROUP = 30                   # simulate group size cap
MAX_FORECAST_WINDOW_HOURS = 336  # 14 days


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class MatchingIntercept(BaseModel):
    default: float
    learned: Optional[float] = None
    active: Literal["learned", "default"]


class MatchingWeights(BaseModel):
    default: Dict[str, float]
    learned: Optional[Dict[str, float]] = None
    active: Literal["learned", "default"]


class EvidenceTableRow(BaseModel):
    event_type: str
    default_y: float
    default_sigma: float
    learned_y: Optional[float] = None
    learned_sigma: Optional[float] = None
    event_count: int


class MatchingStatus(BaseModel):
    built_at: str
    age_seconds: float
    ttl_seconds: int
    counts: Dict[str, int]
    prior_constants: Dict[str, float]
    intercept: MatchingIntercept
    weights: MatchingWeights
    calibration: Dict[str, bool]
    evidence_table: List[EvidenceTableRow]


class MoEInfo(BaseModel):
    experts: int
    pi: List[float]
    laplace: bool


class RankerInfo(BaseModel):
    learned: bool
    feature_names: List[str]
    weights: Dict[str, float]
    bias: float
    laplace: bool
    moe: Optional[MoEInfo] = None


class SignalWeightsInfo(BaseModel):
    learned: bool
    weights: Dict[str, float]


class MFInfo(BaseModel):
    factors: int
    user_rows: int
    venue_rows: int


class GraphInfo(BaseModel):
    dim: int
    ppr_nodes: Optional[int] = None


class RecsysStatus(BaseModel):
    built_at: str
    age_seconds: float
    ttl_seconds: int
    counts: Dict[str, int]
    mf: MFInfo
    graph: GraphInfo
    ranker: RankerInfo
    signal_weights: Optional[SignalWeightsInfo] = None
    metrics: Optional[dict] = None


class ForecastConstants(BaseModel):
    beta_prior_a: float
    beta_prior_b: float
    p_declined: float
    pending_shrink: float
    late_decay_minutes: float
    default_lookback_hours: int
    default_lookahead_hours: int


class EncounterStatusBlock(BaseModel):
    active: bool
    auc_train: Optional[float] = None
    n_pos: Optional[int] = None
    n: Optional[int] = None
    horizon_days: int
    rho: float
    rho_remote: float


class GammaPrior(BaseModel):
    alpha: float
    beta: float


class PropensityStatusBlock(BaseModel):
    active: bool
    n_pairs: Optional[int] = None
    n_venues_own_prior: Optional[int] = None
    global_prior: Optional[GammaPrior] = None
    window_weeks: Optional[int] = None


class MLStatusResponse(BaseModel):
    matching: MatchingStatus
    recsys: RecsysStatus
    forecast_constants: ForecastConstants
    encounter: EncounterStatusBlock
    propensity: PropensityStatusBlock


class ConnectionItem(BaseModel):
    user: UserSummary
    p_out: float
    p_in: float
    p_mutual: float
    p_meet: Optional[float] = None
    p_connect: Optional[float] = None
    mu_out: float
    sd_out: float
    mu_in: float
    sd_in: float
    uncertain: bool
    already_follows: bool
    follows_back: bool
    reasons: List[str]


class ConnectionsResponse(BaseModel):
    viewer: UserSummary
    items: List[ConnectionItem]
    total: int
    offset: int
    limit: int
    sort: Literal["mutual", "outgoing", "incoming", "connect"]
    sort_note: Optional[str] = None
    encounter_model_active: bool
    exclude_followed: bool
    candidates_total: int
    candidates_considered: int
    truncated: bool


class PriorComponent(BaseModel):
    name: str
    value: float
    weight: float
    contribution: float


class PairPrior(BaseModel):
    mu0: float
    var0: float
    sd0: float
    intercept_b: float
    components: List[PriorComponent]
    magnetism_variance_widening: float


class EvidenceTypeAggregate(BaseModel):
    event_type: str
    count: int
    y: float
    sigma: float
    total_decay: float
    mean_shift: float
    precision_added: float


class EvidenceEvent(BaseModel):
    event_type: str
    ts: str
    age_days: float
    decay: float
    y: float
    sigma: float


class PairEvidence(BaseModel):
    n_events: int
    prior_precision: float
    posterior_precision: float
    by_type: List[EvidenceTypeAggregate]
    events: List[EvidenceEvent]
    events_truncated: bool


class ConnectBlock(BaseModel):
    """Verbatim matching.connect_probability output — keys are the model's
    own, never renamed."""
    p_meet: float
    p_follow_given_meet: float
    p_remote: float
    p_connect_directed: float
    p_connect_mutual_lower_bound: float
    already_connected: bool


class DirectedStory(BaseModel):
    p: float
    mu: float
    sd: float
    uncertain: bool
    prior: PairPrior
    evidence: PairEvidence
    connect: Optional[ConnectBlock] = None
    idea_reason: Optional[str] = None


class PairResponse(BaseModel):
    user_a: UserSummary
    user_b: UserSummary
    p_mutual: float
    reasons: List[str]
    tau: float
    calibrated: bool
    encounter_model_active: bool
    encounter_caveat: str
    copresence_count: int
    a_follows_b: bool
    b_follows_a: bool
    a_to_b: DirectedStory
    b_to_a: DirectedStory


class MagnetismInfo(BaseModel):
    z: float
    variance: Optional[float] = None


class FollowIdea(BaseModel):
    user_id: int
    user: Optional[UserSummary] = None
    reason: str


class VenueIdea(BaseModel):
    place_id: str
    name: Optional[str] = None
    reason: str


class MatchingInsights(BaseModel):
    in_model: bool
    magnetism: Optional[MagnetismInfo] = None
    traits: Optional[dict] = None
    follow_ideas: List[FollowIdea]
    venue_ideas: List[VenueIdea]
    following_count: int
    followers_count: int
    evidence_pairs: int
    copresence_partners: int


class Centroid(BaseModel):
    lat: float
    lng: float


class LocationMode(BaseModel):
    lat: float
    lng: float
    share: float
    sigma_m: float


class Suggestion(BaseModel):
    place_id: str
    places_fk_id: int
    name: Optional[str] = None
    address: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    distance_m: Optional[int] = None
    score: float
    score_std: Optional[float] = None
    uncertain: bool
    reasons: List[str]
    friend_count: int


class RecsysInsights(BaseModel):
    in_model: bool
    centroid: Optional[Centroid] = None
    location_modes: List[LocationMode]
    venues_interacted: int
    tie_count: int
    suggestions: List[Suggestion]


class UserInsightsResponse(BaseModel):
    user: UserSummary
    matching: MatchingInsights
    recsys: RecsysInsights


class VenueSearchItem(BaseModel):
    place_id: str
    places_fk_id: int
    name: Optional[str] = None
    address: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None
    in_recsys_model: bool
    upcoming_bounce_count: int


class VenueMeta(BaseModel):
    place_id: str
    name: Optional[str] = None
    address: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None


class ForecastWindow(BaseModel):
    start: str
    end: str
    default: bool


class PersonForecast(BaseModel):
    user: UserSummary
    p: float
    status: str
    role: str
    arrived_at: Optional[str] = None
    bounce_ids: List[int]
    n_shown_up: int
    n_committed: int
    follow_through_posterior: float
    minutes_late: Optional[float] = None


class PredictedRegular(BaseModel):
    user: UserSummary
    p_visit: float
    source: Literal["visit_propensity"]


class VenueForecastResponse(BaseModel):
    venue: VenueMeta
    window: ForecastWindow
    forecast: Optional[dict] = None  # exact shape of one public /venues/forecast item
    people: List[PersonForecast]
    predicted_regulars: List[PredictedRegular]
    propensity_model_active: bool
    predicted_regulars_reason: Optional[str] = None


class SimulateRequest(BaseModel):
    user_ids: List[int] = Field(..., min_length=2)
    place_id: Optional[str] = None


class SimulateMatrix(BaseModel):
    directed_p: List[List[Optional[float]]]
    mutual_p: List[List[Optional[float]]]
    already_follows: List[List[bool]]
    uncertain: List[List[Optional[bool]]]


class SimulatePair(BaseModel):
    i: int
    j: int
    p_i_to_j: float
    p_j_to_i: float
    p_mutual: float
    mu_i_to_j: float
    sd_i_to_j: float
    mu_j_to_i: float
    sd_j_to_i: float
    already_mutual: bool
    reasons: List[str]


class VenueUserScore(BaseModel):
    user_id: int
    in_model: bool
    score: Optional[float] = None
    score_std: Optional[float] = None
    uncertain: Optional[bool] = None
    reasons: List[str] = []
    distance_from_centroid_m: Optional[int] = None


class SimulateVenue(BaseModel):
    place_id: str
    name: Optional[str] = None
    address: Optional[str] = None
    lat: Optional[float] = None
    lng: Optional[float] = None
    in_recsys_model: bool
    per_user: List[VenueUserScore]


class SimulateResponse(BaseModel):
    users: List[UserSummary]
    matrix: SimulateMatrix
    pairs: List[SimulatePair]
    expected_new_follows: float
    expected_new_mutual_matches: float
    existing_edges: int
    venue: Optional[SimulateVenue] = None


# ---------------------------------------------------------------------------
# Display batching helpers (the ONLY display queries — one per response)
# ---------------------------------------------------------------------------

async def _user_summaries(db: AsyncSession, user_ids) -> Dict[int, UserSummary]:
    """Batched UserSummary lookup: exactly one query for all rendered rows."""
    ids = sorted({int(uid) for uid in user_ids})
    if not ids:
        return {}
    rows = (await db.execute(select(User).where(User.id.in_(ids)))).scalars().all()
    return {u.id: UserSummary.from_user(u) for u in rows}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/status", response_model=MLStatusResponse)
async def ml_status(db: AsyncSession = Depends(get_async_session)):
    """Everything the fitted models know about themselves: counts, default
    vs learned parameters, calibration state, offline metrics. Nulls mean
    the component was not learned — never a placeholder."""
    m = await get_matching_model(db)
    r = await get_recsys_model(db)
    return {
        "matching": ml_insights.matching_status(m),
        "recsys": ml_insights.recsys_status(r),
        "forecast_constants": {
            "beta_prior_a": venue_forecast.BETA_PRIOR_A,
            "beta_prior_b": venue_forecast.BETA_PRIOR_B,
            "p_declined": venue_forecast.P_DECLINED,
            "pending_shrink": venue_forecast.PENDING_SHRINK,
            "late_decay_minutes": venue_forecast.LATE_DECAY_MINUTES,
            "default_lookback_hours": venue_forecast.FORECAST_LOOKBACK_HOURS,
            "default_lookahead_hours": venue_forecast.FORECAST_LOOKAHEAD_HOURS,
        },
        "encounter": ml_insights.encounter_status(m),
        "propensity": ml_insights.propensity_status(r),
    }


@router.get("/users/{user_id}/connections", response_model=ConnectionsResponse)
async def user_connections(
    user_id: int,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    sort: Literal["mutual", "outgoing", "incoming", "connect"] = "mutual",
    exclude_followed: bool = False,
    db: AsyncSession = Depends(get_async_session),
):
    """Ranked connection probabilities for one user against every other user
    in the system (already-followed included, unlike the in-app ranking).
    When the encounter model is fitted, rows also carry p_meet / p_connect
    (one shared horizon for the whole request); sort=connect ranks by
    p_connect and falls back to the mutual sort — flagged in sort_note —
    when no encounter model exists."""
    m = await get_matching_model(db)
    r = await get_recsys_model(db)
    encounter_active = getattr(m, "encounter", None) is not None

    db_ids = set((await db.execute(select(User.id))).scalars().all())
    if user_id not in db_ids:
        raise HTTPException(status_code=404, detail="User not found")
    candidates_total = len(db_ids) - 1

    truncated = False
    if candidates_total > MAX_CANDIDATES:
        # Restrict to users the models actually know something about, capped
        # by how much they know (evidence events + follow degree + membership
        # signals) — never by registration order, which would silently drop
        # the newest model-known users regardless of affinity.
        knowledge: Dict[int, int] = {}
        for follower, followed in m.following.items():
            knowledge[follower] = knowledge.get(follower, 0) + len(followed)
            for uid in followed:
                knowledge[uid] = knowledge.get(uid, 0) + 1
        for (a, b), events in m.evidence.items():
            knowledge[a] = knowledge.get(a, 0) + len(events)
            knowledge[b] = knowledge.get(b, 0) + len(events)
        for uid in (*m.traits, *m.magnetism_z, *r.user_index):
            knowledge[uid] = knowledge.get(uid, 0) + 1
        candidates = sorted(
            (uid for uid in knowledge.keys() & db_ids if uid != user_id),
            key=lambda uid: (-knowledge[uid], uid),
        )[:MAX_CANDIDATES]
        truncated = True
    else:
        candidates = sorted(uid for uid in db_ids if uid != user_id)
    candidates_considered = len(candidates)

    # Pure CPU over the cached model — off the event loop, like the fits.
    ranked = await asyncio.to_thread(
        ml_insights.ranked_connections,
        m, user_id, candidates, exclude_followed=exclude_followed, sort=sort,
        recsys=r)
    page = ranked[offset:offset + limit]

    summaries = await _user_summaries(db, [user_id] + [row["user_id"] for row in page])
    items = [{"user": summaries[row["user_id"]],
              **{k: v for k, v in row.items() if k != "user_id"}}
             for row in page]

    sort_note = None
    if sort == "connect" and not encounter_active:
        sort_note = ("encounter model not fitted (thin co-presence data); "
                     "sorted by mutual instead")

    return {
        "viewer": summaries[user_id],
        "items": items,
        "total": len(ranked),
        "offset": offset,
        "limit": limit,
        "sort": sort,
        "sort_note": sort_note,
        "encounter_model_active": encounter_active,
        "exclude_followed": exclude_followed,
        "candidates_total": candidates_total,
        "candidates_considered": candidates_considered,
        "truncated": truncated,
    }


@router.get("/pair", response_model=PairResponse)
async def pair_posterior_story(
    user_a: int = Query(..., ge=1),
    user_b: int = Query(..., ge=1),
    db: AsyncSession = Depends(get_async_session),
):
    """The full posterior story for one ordered pair, both directions:
    prior decomposition, evidence log, precisions, mutual probability, and
    (when the encounter model is fitted) the per-direction connect
    decomposition, verbatim from matching.connect_probability. Users the
    model has never seen get the honest prior-only posterior."""
    if user_a == user_b:
        raise HTTPException(status_code=400, detail="user_a and user_b must differ")

    summaries = await _user_summaries(db, [user_a, user_b])
    missing = [uid for uid in (user_a, user_b) if uid not in summaries]
    if missing:
        raise HTTPException(status_code=404, detail=f"Unknown user ids: {missing}")

    m = await get_matching_model(db)
    r = await get_recsys_model(db)
    story = ml_insights.pair_story(m, user_a, user_b, recsys=r)
    return {"user_a": summaries[user_a], "user_b": summaries[user_b], **story}


@router.get("/users/{user_id}/insights", response_model=UserInsightsResponse)
async def user_model_insights(
    user_id: int,
    suggestion_limit: int = Query(10, ge=1, le=50),
    db: AsyncSession = Depends(get_async_session),
):
    """Everything both models know about one user: magnetism posterior,
    traits, agent ideas, location modes, and their venue suggestions with
    Laplace score_std — verbatim from the fitted models."""
    m = await get_matching_model(db)
    r = await get_recsys_model(db)
    data = ml_insights.user_insights(m, r, user_id, suggestion_limit)

    idea_user_ids = [fi["user_id"] for fi in data["matching"]["follow_ideas"]]
    summaries = await _user_summaries(db, [user_id] + idea_user_ids)
    if user_id not in summaries:
        raise HTTPException(status_code=404, detail="User not found")
    for fi in data["matching"]["follow_ideas"]:
        fi["user"] = summaries.get(fi["user_id"])

    idea_pids = [vi["place_id"] for vi in data["matching"]["venue_ideas"]]
    place_names: Dict[str, Optional[str]] = {}
    if idea_pids:
        rows = (await db.execute(
            select(Place.place_id, Place.name).where(Place.place_id.in_(idea_pids))
        )).all()
        place_names = dict(rows)
    for vi in data["matching"]["venue_ideas"]:
        vi["name"] = place_names.get(vi["place_id"])

    return {"user": summaries[user_id], **data}


@router.get("/venues/search", response_model=List[VenueSearchItem])
async def venue_search(
    q: str = "",
    db: AsyncSession = Depends(get_async_session),
):
    """Venue picker: match places by name, address, or exact Google place id,
    with active-bounce counts in the default forecast window."""
    q = q.strip()
    if not q:
        return []
    r = await get_recsys_model(db)

    places = (await db.execute(
        select(Place)
        .where(Place.name.ilike(f"%{q}%")
               | Place.address.ilike(f"%{q}%")
               | (Place.place_id == q))
        .order_by(Place.name)
        .limit(15)
    )).scalars().all()

    counts: Dict[str, int] = {}
    if places:
        start, end = _resolve_window(datetime.now(timezone.utc))
        rows = (await db.execute(
            select(Bounce.place_id, func.count(Bounce.id))
            .where(
                Bounce.place_id.in_([p.place_id for p in places]),
                Bounce.status == 'active',
                Bounce.bounce_time >= start,
                Bounce.bounce_time <= end,
            )
            .group_by(Bounce.place_id)
        )).all()
        counts = dict(rows)

    return [
        {
            "place_id": p.place_id,
            "places_fk_id": p.id,
            "name": p.name,
            "address": p.address,
            "lat": p.latitude,
            "lng": p.longitude,
            "in_recsys_model": p.place_id in r.venue_index,
            "upcoming_bounce_count": counts.get(p.place_id, 0),
        }
        for p in places
    ]


@router.get("/venues/{place_id}/forecast", response_model=VenueForecastResponse)
async def venue_forecast_detail(
    place_id: str,
    window_start: Optional[datetime] = None,
    window_end: Optional[datetime] = None,
    db: AsyncSession = Depends(get_async_session),
):
    """One venue's attendance forecast plus the per-person breakdown the
    aggregate is built from: who the model expects there in the window and
    with what probability. No bounces in the window is an honest empty
    (forecast null, people empty), not an error. predicted_regulars adds the
    visit-propensity model's habitual visitors over the SAME window,
    excluding anyone already in people; when that model is unfitted the list
    is empty with a reason and propensity_model_active is False."""
    if (window_start is None) != (window_end is None):
        raise HTTPException(
            status_code=400,
            detail="window_start and window_end must be given together")
    if window_start is not None:
        ws, we = _ensure_aware(window_start), _ensure_aware(window_end)
        if we <= ws:
            raise HTTPException(
                status_code=400, detail="window_end must be after window_start")
        if we - ws > timedelta(hours=MAX_FORECAST_WINDOW_HOURS):
            raise HTTPException(
                status_code=400,
                detail=f"window span must be at most {MAX_FORECAST_WINDOW_HOURS} hours")

    place = (await db.execute(
        select(Place).where(Place.place_id == place_id)
    )).scalar_one_or_none()

    now = datetime.now(timezone.utc)
    venues = await load_venue_forecasts(
        db, now=now, window_start=window_start, window_end=window_end,
        place_id=place_id, include_people=True)
    if place is None and not venues:
        raise HTTPException(status_code=404, detail="Place not found")

    payload = venues[0] if venues else None
    people_raw = payload.pop("people", []) if payload else []
    people_ids = [row["user_id"] for row in people_raw]

    # Habitual visitors from the visit-propensity model over the SAME
    # resolved window, minus everyone the bounce forecast already lists.
    start, end = _resolve_window(now, window_start, window_end)
    r = await get_recsys_model(db)
    regulars = ml_insights.venue_predicted_regulars(
        r, place_id, start, end, exclude_user_ids=people_ids)

    summaries = await _user_summaries(
        db, people_ids + [item["user_id"] for item in regulars["items"]])
    people = []
    for row in people_raw:
        uid = row.pop("user_id")
        people.append({"user": summaries.get(uid) or UserSummary(id=uid), **row})
    predicted_regulars = [
        {"user": summaries.get(item["user_id"]) or UserSummary(id=item["user_id"]),
         "p_visit": item["p_visit"], "source": item["source"]}
        for item in regulars["items"]
    ]

    if place is not None:
        venue = {"place_id": place.place_id, "name": place.name,
                 "address": place.address, "lat": place.latitude,
                 "lng": place.longitude}
    else:
        venue = {"place_id": payload.get("place_id") or place_id,
                 "name": payload.get("name"), "address": None,
                 "lat": payload.get("lat"), "lng": payload.get("lng")}

    return {
        "venue": venue,
        "window": {"start": start.isoformat(), "end": end.isoformat(),
                   "default": window_start is None},
        "forecast": payload,
        "people": people,
        "predicted_regulars": predicted_regulars,
        "propensity_model_active": regulars["active"],
        "predicted_regulars_reason": regulars["reason"],
    }


@router.post("/simulate", response_model=SimulateResponse)
async def simulate_group(
    body: SimulateRequest,
    db: AsyncSession = Depends(get_async_session),
):
    """Pairwise follow/mutual probability matrices for a hypothetical group.
    The matrices are venue-INDEPENDENT (the matching model has no venue
    conditioning); the optional venue block only adds each user's recsys
    affinity to that venue."""
    ids = list(dict.fromkeys(body.user_ids))
    if not (2 <= len(ids) <= MAX_GROUP):
        raise HTTPException(
            status_code=400,
            detail=f"user_ids must contain between 2 and {MAX_GROUP} distinct ids")

    summaries = await _user_summaries(db, ids)
    missing = [uid for uid in ids if uid not in summaries]
    if missing:
        raise HTTPException(status_code=404, detail=f"Unknown user ids: {missing}")

    m = await get_matching_model(db)
    r = await get_recsys_model(db)

    place = None
    if body.place_id is not None:
        place = (await db.execute(
            select(Place).where(Place.place_id == body.place_id)
        )).scalar_one_or_none()
        if place is None and body.place_id not in r.venue_index:
            raise HTTPException(status_code=404, detail="Unknown place_id")

    result = ml_insights.simulate_group(m, r, ids, body.place_id)
    if result["venue"] is not None:
        result["venue"].update({
            "name": place.name if place else None,
            "address": place.address if place else None,
            "lat": place.latitude if place else None,
            "lng": place.longitude if place else None,
        })

    return {"users": [summaries[uid] for uid in ids], **result}
