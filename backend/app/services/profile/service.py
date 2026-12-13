"""Context-aware farmer profile selection and summarization for the AI pipeline."""

from dataclasses import dataclass, field
import re
from typing import List, Optional, Sequence

from backend.app.services.llm.base import ChatMessage
from backend.app.services.profile.base import CropRecord, FarmerProfile, FarmRecord, ProfileStore

# Bilingual farming & farm-context trigger terms (Malayalam + English + Manglish).
_FARMING_INTENT_RE = re.compile(
    r"("
    r"കൃഷി|വിള|മണ്ണ്|മണ്ണു|വളം|വളപ്രയോഗ|കീട|രോഗ|നന|വെള്ളം|മഴ|തൈ|വിത്ത്|വിളവ|തോട്ടം|പറമ്പ്|പാടം|"
    r"നെല്ല്|നെൽ|തെങ്ങ്|തെങ്ങി|തേങ്ങ|വാഴ|കുരുമുളക്|പച്ചക്കറി|ഇഞ്ചി|മഞ്ഞൾ|ഏലം|റബ്ബർ|കമുക്|പാവൽ|വെണ്ട|പയർ|"
    r"കുമ്മായ|കൃഷിഭവ|സബ്സിഡി|ഇൻഷുറൻസ്|പുളിപ്പ്|പുള്ളി|മഞ്ഞപ്പ്|വാട്ടം|ചീയൽ|"
    r"farm|crop|soil|fertilizer|manure|compost|lime|ph\b|irrigat|water|pest|disease|spray|"
    r"harvest|plant|seed|sow|variety|yield|organic|monsoon|subsidy|scheme|krishi|bhavan|"
    r"banana|vazha|coconut|thengu|paddy|rice|pepper|kurumulaku|rubber|cardamom|ginger|turmeric|vegetable|"
    r"valam|krishi|thottam|vellam|mazha|keedam|rogam|my land|my farm|my crop"
    r")",
    re.I,
)

# Common Malayalam/English crop aliases so profile crop "Banana (Nendran)" matches "വാഴ" and vice versa.
_CROP_ALIASES = {
    "banana": {"banana", "vazha", "വാഴ", "നേന്ത്രൻ", "nendran", "palayankodan", "പാളയംകോടൻ"},
    "coconut": {"coconut", "thengu", "തെങ്ങ്", "തെങ്ങി", "തേങ്ങ", "thenga"},
    "paddy": {"paddy", "rice", "nelkrishi", "നെല്ല്", "നെൽ", "നെൽകൃഷി", "uma", "jyothi"},
    "pepper": {"pepper", "kurumulaku", "കുരുമുളക്", "കുരുമുളകി", "panniyur"},
    "rubber": {"rubber", "റബ്ബർ", "tapping", "ടാപ്പിംഗ്"},
    "cardamom": {"cardamom", "ഏലം", "ഏലക്ക", "elam"},
    "ginger": {"ginger", "ഇഞ്ചി", "inji"},
    "turmeric": {"turmeric", "മഞ്ഞൾ", "manjal"},
    "vegetables": {"vegetable", "പച്ചക്കറി", "വെണ്ട", "പാവൽ", "പയർ", "വഴുതന", "okra", "bitter gourd"},
}


@dataclass
class ProfileContextResult:
    """Relevant profile context extracted for a specific user question."""

    used: bool
    farmer_id: Optional[str] = None
    summary_label: Optional[str] = None
    context_text: str = ""
    matched_crops: List[str] = field(default_factory=list)
    missing_fields: List[str] = field(default_factory=list)
    preferred_language: Optional[str] = None


def _crop_matches_query(crop: CropRecord, combined_lower: str) -> bool:
    name_lower = crop.crop_name.lower()
    if name_lower and name_lower in combined_lower:
        return True
    if crop.crop_variety and crop.crop_variety.lower() in combined_lower:
        return True
    for aliases in _CROP_ALIASES.values():
        if any(a in name_lower for a in aliases) and any(a in combined_lower for a in aliases):
            return True
    return False


class ProfileContextService:
    """Retrieves and filters relevant farmer/farm/crop context per query."""

    def __init__(self, store: ProfileStore) -> None:
        self._store = store

    @property
    def store(self) -> ProfileStore:
        return self._store

    def get_relevant_context(
        self,
        farmer_id: Optional[str],
        query: str,
        history: Sequence[ChatMessage] = (),
    ) -> ProfileContextResult:
        if not farmer_id:
            return ProfileContextResult(used=False)

        profile = self._store.get_farmer(farmer_id)
        if not profile:
            return ProfileContextResult(used=False)

        recent_user_text = " ".join(
            msg.content for msg in list(history)[-4:] if msg.role == "user"
        )
        combined = f"{query} {recent_user_text}".strip()
        combined_lower = combined.lower()

        all_crops = [crop for farm in profile.farms for crop in farm.crops]
        matched_crops = [
            crop for crop in all_crops if _crop_matches_query(crop, combined_lower)
        ]
        mentions_location = bool(
            (profile.district and profile.district.lower() in combined_lower)
            or (profile.panchayat and profile.panchayat.lower() in combined_lower)
            or (profile.village and profile.village.lower() in combined_lower)
        )
        is_farming_query = bool(
            _FARMING_INTENT_RE.search(query)
            or matched_crops
            or mentions_location
            or (recent_user_text and _FARMING_INTENT_RE.search(recent_user_text))
        )

        # Do not force farm profile details into unrelated general questions.
        if not is_farming_query:
            return ProfileContextResult(
                used=False,
                farmer_id=profile.id,
                preferred_language=profile.preferred_language,
            )

        lines: List[str] = []
        missing: List[str] = []

        location_parts = [
            p for p in [profile.village, profile.panchayat, profile.district] if p
        ]
        location_str = ", ".join(location_parts) if location_parts else "Not provided"
        if not location_parts:
            missing.append("district/location")

        lines.append(
            f"Farmer: {profile.name} | Location: {location_str} | Preferred language: {profile.preferred_language}"
        )

        if not profile.farms:
            lines.append("Farms: None recorded yet.")
            missing.extend(["soil_type", "soil_ph", "crops"])
        else:
            # Prioritize farms containing matched crops; otherwise include all farms concisely.
            prioritized_farms: List[FarmRecord] = []
            if matched_crops:
                matched_farm_ids = {c.farm_id for c in matched_crops}
                prioritized_farms = [
                    f for f in profile.farms if f.id in matched_farm_ids
                ]
            if not prioritized_farms:
                prioritized_farms = profile.farms

            for idx, farm in enumerate(prioritized_farms, start=1):
                farm_label = farm.farm_name or f"Farm {idx}"
                area = (
                    f"{farm.total_land_area} {farm.land_area_unit}"
                    if farm.total_land_area is not None
                    else "Not provided"
                )
                soil = farm.soil_type or "Not provided"
                ph = str(farm.soil_ph) if farm.soil_ph is not None else "Not provided"
                irrig = farm.irrigation_availability or "Not provided"
                water = farm.water_source or "Not provided"
                if farm.soil_type is None:
                    missing.append("soil_type")
                if farm.soil_ph is None:
                    missing.append("soil_ph")

                lines.append(
                    f"- {farm_label}: Area={area}, Method={farm.farming_method}, "
                    f"Soil={soil}, Soil pH={ph}, Irrigation={irrig}, Water source={water}"
                )

                crops_to_show = [
                    c for c in farm.crops if (not matched_crops or c in matched_crops)
                ]
                other_crops = [c for c in farm.crops if c not in crops_to_show]

                for crop in crops_to_show:
                    lines.append(_format_crop_line(crop, prioritized=bool(matched_crops)))
                if other_crops:
                    other_names = ", ".join(c.crop_name for c in other_crops)
                    lines.append(f"  * Other crops on this farm: {other_names}")

        if missing:
            unique_missing = sorted(set(missing))
            lines.append(
                f"Missing profile fields (DO NOT assume or guess these): {', '.join(unique_missing)}"
            )

        matched_names = [c.crop_name for c in matched_crops]
        summary_parts = [profile.name]
        if profile.district:
            summary_parts.append(profile.district)
        if matched_names:
            summary_parts.append(", ".join(dict.fromkeys(matched_names)))
        elif all_crops:
            summary_parts.append(", ".join(dict.fromkeys(c.crop_name for c in all_crops[:3])))

        return ProfileContextResult(
            used=True,
            farmer_id=profile.id,
            summary_label=" • ".join(summary_parts),
            context_text="\n".join(lines),
            matched_crops=matched_names,
            missing_fields=sorted(set(missing)),
            preferred_language=profile.preferred_language,
        )


def _format_crop_line(crop: CropRecord, *, prioritized: bool) -> str:
    tag = " [PRIORITY MATCH]" if prioritized else ""
    parts = [f"Crop: {crop.crop_name}{tag}"]
    if crop.crop_variety:
        parts.append(f"Variety={crop.crop_variety}")
    if crop.cultivation_area:
        parts.append(f"Area={crop.cultivation_area}")
    if crop.planting_date:
        parts.append(f"Planted={crop.planting_date}")
    if crop.current_growth_stage:
        parts.append(f"Stage={crop.current_growth_stage}")
    if crop.expected_harvesting_period:
        parts.append(f"Harvest={crop.expected_harvesting_period}")
    if crop.notes:
        parts.append(f"Notes={crop.notes}")
    return "  * " + ", ".join(parts)
