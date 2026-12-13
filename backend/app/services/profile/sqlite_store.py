"""SQLite implementation of persistent Farmer, Farm, and Crop profile storage."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional
import uuid

from backend.app.services.profile.base import (
    CropRecord,
    FarmerProfile,
    FarmRecord,
    ProfileNotFoundError,
    ProfileStore,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteProfileStore(ProfileStore):
    """Thread-safe SQLite repository for Farmer -> Farm -> Crop entities."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS farmers (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    district TEXT,
                    panchayat TEXT,
                    village TEXT,
                    contact_number TEXT,
                    preferred_language TEXT NOT NULL DEFAULT 'ml',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS farms (
                    id TEXT PRIMARY KEY,
                    farmer_id TEXT NOT NULL,
                    farm_name TEXT,
                    total_land_area REAL,
                    land_area_unit TEXT NOT NULL DEFAULT 'acre',
                    soil_type TEXT,
                    soil_ph REAL,
                    irrigation_availability TEXT,
                    water_source TEXT,
                    farming_method TEXT NOT NULL DEFAULT 'mixed',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (farmer_id) REFERENCES farmers(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS crops (
                    id TEXT PRIMARY KEY,
                    farm_id TEXT NOT NULL,
                    crop_name TEXT NOT NULL,
                    crop_variety TEXT,
                    cultivation_area TEXT,
                    planting_date TEXT,
                    current_growth_stage TEXT,
                    expected_harvesting_period TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (farm_id) REFERENCES farms(id) ON DELETE CASCADE
                );
                """
            )

    def is_configured(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1 FROM farmers LIMIT 1;")
            return True
        except Exception:
            return False

    @staticmethod
    def _row_to_crop(row: sqlite3.Row) -> CropRecord:
        return CropRecord(
            id=row["id"],
            farm_id=row["farm_id"],
            crop_name=row["crop_name"],
            crop_variety=row["crop_variety"],
            cultivation_area=row["cultivation_area"],
            planting_date=row["planting_date"],
            current_growth_stage=row["current_growth_stage"],
            expected_harvesting_period=row["expected_harvesting_period"],
            notes=row["notes"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _fetch_crops_for_farm(
        self, conn: sqlite3.Connection, farm_id: str
    ) -> List[CropRecord]:
        rows = conn.execute(
            "SELECT * FROM crops WHERE farm_id = ? ORDER BY created_at ASC",
            (farm_id,),
        ).fetchall()
        return [self._row_to_crop(r) for r in rows]

    def _row_to_farm(self, conn: sqlite3.Connection, row: sqlite3.Row) -> FarmRecord:
        return FarmRecord(
            id=row["id"],
            farmer_id=row["farmer_id"],
            farm_name=row["farm_name"],
            total_land_area=row["total_land_area"],
            land_area_unit=row["land_area_unit"],
            soil_type=row["soil_type"],
            soil_ph=row["soil_ph"],
            irrigation_availability=row["irrigation_availability"],
            water_source=row["water_source"],
            farming_method=row["farming_method"],
            crops=self._fetch_crops_for_farm(conn, row["id"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_farmer(
        self, conn: sqlite3.Connection, row: sqlite3.Row
    ) -> FarmerProfile:
        farm_rows = conn.execute(
            "SELECT * FROM farms WHERE farmer_id = ? ORDER BY created_at ASC",
            (row["id"],),
        ).fetchall()
        farms = [self._row_to_farm(conn, fr) for fr in farm_rows]
        return FarmerProfile(
            id=row["id"],
            name=row["name"],
            district=row["district"],
            panchayat=row["panchayat"],
            village=row["village"],
            contact_number=row["contact_number"],
            preferred_language=row["preferred_language"],
            farms=farms,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_farmers(self) -> List[FarmerProfile]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM farmers ORDER BY updated_at DESC"
            ).fetchall()
            return [self._row_to_farmer(conn, r) for r in rows]

    def get_farmer(self, farmer_id: str) -> Optional[FarmerProfile]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM farmers WHERE id = ?", (farmer_id,)
            ).fetchone()
            if not row:
                return None
            return self._row_to_farmer(conn, row)

    def create_farmer(self, data: Dict[str, Any]) -> FarmerProfile:
        farmer_id = data.get("id") or uuid.uuid4().hex
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO farmers (
                    id, name, district, panchayat, village,
                    contact_number, preferred_language, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    farmer_id,
                    str(data["name"]).strip(),
                    _clean_opt(data.get("district")),
                    _clean_opt(data.get("panchayat")),
                    _clean_opt(data.get("village")),
                    _clean_opt(data.get("contact_number")),
                    _clean_opt(data.get("preferred_language")) or "ml",
                    now,
                    now,
                ),
            )

            for farm_data in data.get("farms") or []:
                self._insert_farm_tx(conn, farmer_id, farm_data, now)

            row = conn.execute(
                "SELECT * FROM farmers WHERE id = ?", (farmer_id,)
            ).fetchone()
            return self._row_to_farmer(conn, row)

    def update_farmer(self, farmer_id: str, data: Dict[str, Any]) -> FarmerProfile:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM farmers WHERE id = ?", (farmer_id,)
            ).fetchone()
            if not existing:
                raise ProfileNotFoundError(f"Farmer '{farmer_id}' not found.")

            conn.execute(
                """
                UPDATE farmers SET
                    name = ?,
                    district = ?,
                    panchayat = ?,
                    village = ?,
                    contact_number = ?,
                    preferred_language = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    _clean_opt(data.get("name")) or existing["name"],
                    _pick(data, "district", existing["district"]),
                    _pick(data, "panchayat", existing["panchayat"]),
                    _pick(data, "village", existing["village"]),
                    _pick(data, "contact_number", existing["contact_number"]),
                    _clean_opt(data.get("preferred_language"))
                    or existing["preferred_language"],
                    now,
                    farmer_id,
                ),
            )
            row = conn.execute(
                "SELECT * FROM farmers WHERE id = ?", (farmer_id,)
            ).fetchone()
            return self._row_to_farmer(conn, row)

    def delete_farmer(self, farmer_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM farmers WHERE id = ?", (farmer_id,))
            return cur.rowcount > 0

    def _insert_farm_tx(
        self,
        conn: sqlite3.Connection,
        farmer_id: str,
        data: Dict[str, Any],
        now: str,
    ) -> str:
        farm_id = data.get("id") or uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO farms (
                id, farmer_id, farm_name, total_land_area, land_area_unit,
                soil_type, soil_ph, irrigation_availability, water_source,
                farming_method, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                farm_id,
                farmer_id,
                _clean_opt(data.get("farm_name")),
                data.get("total_land_area"),
                _clean_opt(data.get("land_area_unit")) or "acre",
                _clean_opt(data.get("soil_type")),
                data.get("soil_ph"),
                _clean_opt(data.get("irrigation_availability")),
                _clean_opt(data.get("water_source")),
                _clean_opt(data.get("farming_method")) or "mixed",
                now,
                now,
            ),
        )
        for crop_data in data.get("crops") or []:
            self._insert_crop_tx(conn, farm_id, crop_data, now)
        return farm_id

    def add_farm(self, farmer_id: str, data: Dict[str, Any]) -> FarmRecord:
        now = _utc_now()
        with self._connect() as conn:
            farmer_exists = conn.execute(
                "SELECT 1 FROM farmers WHERE id = ?", (farmer_id,)
            ).fetchone()
            if not farmer_exists:
                raise ProfileNotFoundError(f"Farmer '{farmer_id}' not found.")

            farm_id = self._insert_farm_tx(conn, farmer_id, data, now)
            conn.execute(
                "UPDATE farmers SET updated_at = ? WHERE id = ?", (now, farmer_id)
            )
            row = conn.execute("SELECT * FROM farms WHERE id = ?", (farm_id,)).fetchone()
            return self._row_to_farm(conn, row)

    def update_farm(self, farm_id: str, data: Dict[str, Any]) -> FarmRecord:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM farms WHERE id = ?", (farm_id,)
            ).fetchone()
            if not existing:
                raise ProfileNotFoundError(f"Farm '{farm_id}' not found.")

            conn.execute(
                """
                UPDATE farms SET
                    farm_name = ?,
                    total_land_area = ?,
                    land_area_unit = ?,
                    soil_type = ?,
                    soil_ph = ?,
                    irrigation_availability = ?,
                    water_source = ?,
                    farming_method = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    _pick(data, "farm_name", existing["farm_name"]),
                    data["total_land_area"]
                    if "total_land_area" in data
                    else existing["total_land_area"],
                    _clean_opt(data.get("land_area_unit"))
                    or existing["land_area_unit"],
                    _pick(data, "soil_type", existing["soil_type"]),
                    data["soil_ph"] if "soil_ph" in data else existing["soil_ph"],
                    _pick(
                        data,
                        "irrigation_availability",
                        existing["irrigation_availability"],
                    ),
                    _pick(data, "water_source", existing["water_source"]),
                    _clean_opt(data.get("farming_method"))
                    or existing["farming_method"],
                    now,
                    farm_id,
                ),
            )
            row = conn.execute("SELECT * FROM farms WHERE id = ?", (farm_id,)).fetchone()
            return self._row_to_farm(conn, row)

    def delete_farm(self, farm_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM farms WHERE id = ?", (farm_id,))
            return cur.rowcount > 0

    def _insert_crop_tx(
        self,
        conn: sqlite3.Connection,
        farm_id: str,
        data: Dict[str, Any],
        now: str,
    ) -> str:
        crop_id = data.get("id") or uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO crops (
                id, farm_id, crop_name, crop_variety, cultivation_area,
                planting_date, current_growth_stage, expected_harvesting_period,
                notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                crop_id,
                farm_id,
                str(data["crop_name"]).strip(),
                _clean_opt(data.get("crop_variety")),
                _clean_opt(data.get("cultivation_area")),
                _clean_opt(data.get("planting_date")),
                _clean_opt(data.get("current_growth_stage")),
                _clean_opt(data.get("expected_harvesting_period")),
                _clean_opt(data.get("notes")),
                now,
                now,
            ),
        )
        return crop_id

    def add_crop(self, farm_id: str, data: Dict[str, Any]) -> CropRecord:
        now = _utc_now()
        with self._connect() as conn:
            farm_row = conn.execute(
                "SELECT farmer_id FROM farms WHERE id = ?", (farm_id,)
            ).fetchone()
            if not farm_row:
                raise ProfileNotFoundError(f"Farm '{farm_id}' not found.")

            crop_id = self._insert_crop_tx(conn, farm_id, data, now)
            conn.execute(
                "UPDATE farms SET updated_at = ? WHERE id = ?", (now, farm_id)
            )
            conn.execute(
                "UPDATE farmers SET updated_at = ? WHERE id = ?",
                (now, farm_row["farmer_id"]),
            )
            row = conn.execute("SELECT * FROM crops WHERE id = ?", (crop_id,)).fetchone()
            return self._row_to_crop(row)

    def update_crop(self, crop_id: str, data: Dict[str, Any]) -> CropRecord:
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM crops WHERE id = ?", (crop_id,)
            ).fetchone()
            if not existing:
                raise ProfileNotFoundError(f"Crop '{crop_id}' not found.")

            conn.execute(
                """
                UPDATE crops SET
                    crop_name = ?,
                    crop_variety = ?,
                    cultivation_area = ?,
                    planting_date = ?,
                    current_growth_stage = ?,
                    expected_harvesting_period = ?,
                    notes = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    _clean_opt(data.get("crop_name")) or existing["crop_name"],
                    _pick(data, "crop_variety", existing["crop_variety"]),
                    _pick(data, "cultivation_area", existing["cultivation_area"]),
                    _pick(data, "planting_date", existing["planting_date"]),
                    _pick(
                        data, "current_growth_stage", existing["current_growth_stage"]
                    ),
                    _pick(
                        data,
                        "expected_harvesting_period",
                        existing["expected_harvesting_period"],
                    ),
                    _pick(data, "notes", existing["notes"]),
                    now,
                    crop_id,
                ),
            )
            row = conn.execute("SELECT * FROM crops WHERE id = ?", (crop_id,)).fetchone()
            return self._row_to_crop(row)

    def delete_crop(self, crop_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM crops WHERE id = ?", (crop_id,))
            return cur.rowcount > 0


def _clean_opt(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _pick(data: Dict[str, Any], key: str, fallback: Optional[str]) -> Optional[str]:
    if key not in data:
        return fallback
    return _clean_opt(data[key])
