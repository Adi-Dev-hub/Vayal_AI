"""REST API routes for Farmer, Farm, and Crop profile management."""

from typing import List, Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.app.services.profile.base import ProfileNotFoundError

router = APIRouter(tags=["profiles"])


class CropCreateRequest(BaseModel):
    crop_name: str = Field(..., min_length=1, max_length=120)
    crop_variety: Optional[str] = None
    cultivation_area: Optional[str] = None
    planting_date: Optional[str] = None
    current_growth_stage: Optional[str] = None
    expected_harvesting_period: Optional[str] = None
    notes: Optional[str] = None


class CropUpdateRequest(BaseModel):
    crop_name: Optional[str] = None
    crop_variety: Optional[str] = None
    cultivation_area: Optional[str] = None
    planting_date: Optional[str] = None
    current_growth_stage: Optional[str] = None
    expected_harvesting_period: Optional[str] = None
    notes: Optional[str] = None


class FarmCreateRequest(BaseModel):
    farm_name: Optional[str] = None
    total_land_area: Optional[float] = Field(None, ge=0)
    land_area_unit: Literal["acre", "hectare", "cent"] = "acre"
    soil_type: Optional[str] = None
    soil_ph: Optional[float] = Field(None, ge=0, le=14)
    irrigation_availability: Optional[str] = None
    water_source: Optional[str] = None
    farming_method: Literal["organic", "conventional", "mixed"] = "mixed"
    crops: List[CropCreateRequest] = Field(default_factory=list)


class FarmUpdateRequest(BaseModel):
    farm_name: Optional[str] = None
    total_land_area: Optional[float] = Field(None, ge=0)
    land_area_unit: Optional[Literal["acre", "hectare", "cent"]] = None
    soil_type: Optional[str] = None
    soil_ph: Optional[float] = Field(None, ge=0, le=14)
    irrigation_availability: Optional[str] = None
    water_source: Optional[str] = None
    farming_method: Optional[Literal["organic", "conventional", "mixed"]] = None


class FarmerCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    district: Optional[str] = None
    panchayat: Optional[str] = None
    village: Optional[str] = None
    contact_number: Optional[str] = None
    preferred_language: str = "ml"
    farms: List[FarmCreateRequest] = Field(default_factory=list)


class FarmerUpdateRequest(BaseModel):
    name: Optional[str] = None
    district: Optional[str] = None
    panchayat: Optional[str] = None
    village: Optional[str] = None
    contact_number: Optional[str] = None
    preferred_language: Optional[str] = None


def _get_store(request: Request):
    service = request.app.state.services.profile_service
    if not service or not request.app.state.services.settings.farmer_profile_enabled:
        raise HTTPException(
            status_code=503, detail="Farmer profile service is disabled."
        )
    return service.store


@router.get("/api/profiles")
async def list_profiles(request: Request):
    store = _get_store(request)
    profiles = store.list_farmers()
    return {"profiles": [p.to_dict() for p in profiles]}


@router.post("/api/profiles", status_code=201)
async def create_profile(request: Request, req: FarmerCreateRequest):
    store = _get_store(request)
    created = store.create_farmer(req.model_dump())
    return {"profile": created.to_dict()}


@router.get("/api/profiles/{farmer_id}")
async def get_profile(request: Request, farmer_id: str):
    store = _get_store(request)
    profile = store.get_farmer(farmer_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Farmer profile not found.")
    return {"profile": profile.to_dict()}


@router.put("/api/profiles/{farmer_id}")
async def update_profile(
    request: Request, farmer_id: str, req: FarmerUpdateRequest
):
    store = _get_store(request)
    try:
        updated = store.update_farmer(farmer_id, req.model_dump(exclude_unset=True))
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"profile": updated.to_dict()}


@router.delete("/api/profiles/{farmer_id}")
async def delete_profile(request: Request, farmer_id: str):
    store = _get_store(request)
    deleted = store.delete_farmer(farmer_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Farmer profile not found.")
    return {"status": "ok", "deleted": True, "farmer_id": farmer_id}


@router.post("/api/profiles/{farmer_id}/farms", status_code=201)
async def add_farm(request: Request, farmer_id: str, req: FarmCreateRequest):
    store = _get_store(request)
    try:
        farm = store.add_farm(farmer_id, req.model_dump())
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"farm": farm.to_dict()}


@router.put("/api/farms/{farm_id}")
async def update_farm(request: Request, farm_id: str, req: FarmUpdateRequest):
    store = _get_store(request)
    try:
        farm = store.update_farm(farm_id, req.model_dump(exclude_unset=True))
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"farm": farm.to_dict()}


@router.delete("/api/farms/{farm_id}")
async def delete_farm(request: Request, farm_id: str):
    store = _get_store(request)
    deleted = store.delete_farm(farm_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Farm not found.")
    return {"status": "ok", "deleted": True, "farm_id": farm_id}


@router.post("/api/farms/{farm_id}/crops", status_code=201)
async def add_crop(request: Request, farm_id: str, req: CropCreateRequest):
    store = _get_store(request)
    try:
        crop = store.add_crop(farm_id, req.model_dump())
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"crop": crop.to_dict()}


@router.put("/api/crops/{crop_id}")
async def update_crop(request: Request, crop_id: str, req: CropUpdateRequest):
    store = _get_store(request)
    try:
        crop = store.update_crop(crop_id, req.model_dump(exclude_unset=True))
    except ProfileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"crop": crop.to_dict()}


@router.delete("/api/crops/{crop_id}")
async def delete_crop(request: Request, crop_id: str):
    store = _get_store(request)
    deleted = store.delete_crop(crop_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Crop not found.")
    return {"status": "ok", "deleted": True, "crop_id": crop_id}
