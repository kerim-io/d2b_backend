"""Google Places free-text search.

Lets venues be featured before any user has ever bounced/checked in there.
"""
import ssl

import aiohttp
import certifi

from core.config import settings


async def google_text_search(query: str) -> list:
    """Search Google Places by free text so venues can be featured before any
    user has ever bounced/checked in there."""
    if not settings.GOOGLE_MAPS_API_KEY or not query:
        return []

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": settings.GOOGLE_MAPS_API_KEY,
        "X-Goog-FieldMask": (
            "places.id,places.displayName,places.formattedAddress,places.location"
        ),
    }
    body = {"textQuery": query, "maxResultCount": 10}

    try:
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        async with aiohttp.ClientSession() as session:
            async with session.post(
                "https://places.googleapis.com/v1/places:searchText",
                headers=headers, json=body, ssl=ssl_ctx
            ) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json()
    except Exception:
        return []

    results = []
    for place in data.get("places", []):
        location = place.get("location", {})
        lat, lng = location.get("latitude"), location.get("longitude")
        if not place.get("id") or lat is None or lng is None:
            continue
        results.append({
            "place_id": place["id"],
            "name": place.get("displayName", {}).get("text", ""),
            "address": place.get("formattedAddress", ""),
            "latitude": lat,
            "longitude": lng,
        })
    return results
