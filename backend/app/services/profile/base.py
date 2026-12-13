"""Abstract base interface and data models for persistent Farmer Profiles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ProfileNotFoundError(LookupError):
    """Raised when a requested farmer, farm, or crop record does not exist."""


@dataclass
class CropRecord:
    """Cultivated crop attached to a specific farm."""

    id: str
    farm_id: str
    crop_name: str
    crop_variety: Optional[str] = None
    cultivation_area: Optional[str] = None
    planting_date: Optional[str] = None
    current_growth_stage: Optional[str] = None
    expected_harvesting_period: Optional[str] = None
    notes: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "farm_id": self.farm_id,
            "crop_name": self.crop_name,
            "crop_variety": self.crop_variety,
            "cultivation_area": self.cultivation_area,
            "planting_date": self.planting_date,
            "current_growth_stage": self.current_growth_stage,
            "expected_harvesting_period": self.expected_harvesting_period,
            "notes": self.notes,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class FarmRecord:
    """Agricultural land holding belonging to a farmer."""

    id: str
    farmer_id: str
    farm_name: Optional[str] = None
    total_land_area: Optional[float] = None
    land_area_unit: str = "acre"
    soil_type: Optional[str] = None
    soil_ph: Optional[float] = None
    irrigation_availability: Optional[str] = None
    water_source: Optional[str] = None
    farming_method: str = "mixed"
    crops: List[CropRecord] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "farmer_id": self.farmer_id,
            "farm_name": self.farm_name,
            "total_land_area": self.total_land_area,
            "land_area_unit": self.land_area_unit,
            "soil_type": self.soil_type,
            "soil_ph": self.soil_ph,
            "irrigation_availability": self.irrigation_availability,
            "water_source": self.water_source,
            "farming_method": self.farming_method,
            "crops": [c.to_dict() for c in self.crops],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class FarmerProfile:
    """Complete farmer profile including nested farms and crops."""

    id: str
    name: str
    district: Optional[str] = None
    panchayat: Optional[str] = None
    village: Optional[str] = None
    contact_number: Optional[str] = None
    preferred_language: str = "ml"
    farms: List[FarmRecord] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "district": self.district,
            "panchayat": self.panchayat,
            "village": self.village,
            "contact_number": self.contact_number,
            "preferred_language": self.preferred_language,
            "farms": [f.to_dict() for f in self.farms],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class ProfileStore(ABC):
    """Storage interface for farmer, farm, and crop persistence."""

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if the backing store is initialized and accessible."""

    @abstractmethod
    def list_farmers(self) -> List[FarmerProfile]:
        """Return all stored farmer profiles (with farms and crops)."""

    @abstractmethod
    def get_farmer(self, farmer_id: str) -> Optional[FarmerProfile]:
        """Return a single farmer profile or None if missing."""

    @abstractmethod
    def create_farmer(self, data: Dict[str, Any]) -> FarmerProfile:
        """Create a farmer profile (optionally with initial farms/crops)."""

    @abstractmethod
    def update_farmer(self, farmer_id: str, data: Dict[str, Any]) -> FarmerProfile:
        """Update farmer-level metadata."""

    @abstractmethod
    def delete_farmer(self, farmer_id: str) -> bool:
        """Delete a farmer profile and all associated farms/crops."""

    @abstractmethod
    def add_farm(self, farmer_id: str, data: Dict[str, Any]) -> FarmRecord:
        """Attach a new farm to an existing farmer."""

    @abstractmethod
    def update_farm(self, farm_id: str, data: Dict[str, Any]) -> FarmRecord:
        """Update an existing farm's metadata."""

    @abstractmethod
    def delete_farm(self, farm_id: str) -> bool:
        """Delete a farm and its crops."""

    @abstractmethod
    def add_crop(self, farm_id: str, data: Dict[str, Any]) -> CropRecord:
        """Attach a new crop to an existing farm."""

    @abstractmethod
    def update_crop(self, crop_id: str, data: Dict[str, Any]) -> CropRecord:
        """Update an existing crop record."""

    @abstractmethod
    def delete_crop(self, crop_id: str) -> bool:
        """Delete a crop record."""
