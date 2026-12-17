"""Data loader utility for the KLEAN Chatbot restaurant dataset.

Loads and validates structured restaurant records from PostgreSQL, JSON,
or GeoJSON.
"""

from copy import deepcopy
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from dotenv import load_dotenv
import pandas as pd

logger = logging.getLogger(__name__)

# Required fields per dataset specification
REQUIRED_FIELDS: Set[str] = {
    "id",
    "name",
    "category",
    "sub_category",
    "address",
    "postal_code",
    "website",
    "phone",
    "email",
    "social_media",
    "latitude",
    "longitude",
}

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "dataset" / "restaurants.json"


def clean_category_tag(tag: str) -> str:
    """Format category strings (e.g. 'cambodian_restaurant' -> 'Cambodian Restaurant')."""
    return tag.replace("_", " ").strip().title()


class DataLoader:
    """Loads, validates, and provides structured access to restaurant records."""

    def __init__(
        self,
        file_path: Optional[Union[str, Path]] = None,
        *,
        database_url: Optional[str] = None,
        relation: str = "public.restaurants",
    ):
        self.file_path = Path(file_path) if file_path else DEFAULT_DATASET_PATH
        self.database_url = database_url
        self.relation = relation
        self._loaded = False
        self._raw_data: List[Dict[str, Any]] = []
        self._id_index: Dict[int, Dict[str, Any]] = {}

    @classmethod
    def from_environment(cls) -> "DataLoader":
        """Use the restaurant source configured for the app and index builder."""
        load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            database_url=os.getenv("DATABASE_URL"),
            relation=os.getenv("RESTAURANT_RELATION", "public.restaurants"),
        )

    @property
    def uses_postgres(self) -> bool:
        return self.database_url is not None

    def load(self) -> List[Dict[str, Any]]:
        """Load and validate restaurant records from PostgreSQL or a dataset file."""
        if self.uses_postgres:
            records = self._load_postgres()
            source = f"PostgreSQL relation {self.relation}"
        else:
            records = self._load_file()
            source = self.file_path

        self._raw_data = records
        self._id_index = {rec["id"]: rec for rec in records}
        self._loaded = True
        logger.info("Successfully loaded %d restaurant records from %s", len(records), source)
        return deepcopy(records)

    def _load_file(self) -> List[Dict[str, Any]]:
        if not self.file_path.exists():
            # If restaurants.json was requested but missing, check for geojson in dataset/
            dataset_dir = self.file_path.parent
            geojson_files = list(dataset_dir.glob("*.geojson"))
            if geojson_files:
                logger.info("Target file %s not found, loading GeoJSON from %s", self.file_path, geojson_files[0])
                self.file_path = geojson_files[0]
            else:
                raise FileNotFoundError(f"Restaurant dataset not found at: {self.file_path}")

        with open(self.file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict) and data.get("type") == "FeatureCollection":
            return self._parse_geojson(data)
        if isinstance(data, list):
            return self._parse_json_list(data)
        raise ValueError(f"Unsupported dataset format in {self.file_path}")

    def _load_postgres(self) -> List[Dict[str, Any]]:
        if not self.database_url or not self.database_url.strip():
            raise ValueError("DATABASE_URL is empty. Set a PostgreSQL URL or remove the setting.")
        relation_parts = self.relation.split(".")
        if len(relation_parts) != 2 or not all(relation_parts):
            raise ValueError("RESTAURANT_RELATION must be a qualified PostgreSQL name (schema.table or schema.view).")

        import psycopg
        from psycopg import sql
        from psycopg.rows import dict_row

        query = sql.SQL("SELECT {} FROM {} ORDER BY id").format(
            sql.SQL(", ").join(sql.Identifier(field) for field in sorted(REQUIRED_FIELDS)),
            sql.Identifier(*relation_parts),
        )
        try:
            with psycopg.connect(self.database_url, connect_timeout=5, row_factory=dict_row) as conn:
                conn.read_only = True
                conn.execute("SET LOCAL statement_timeout = '15s'")
                records = conn.execute(query).fetchall()
        except psycopg.Error as exc:
            reason = f"SQLSTATE {exc.sqlstate}" if exc.sqlstate else type(exc).__name__
            raise RuntimeError(
                f"Could not read PostgreSQL restaurant relation {self.relation} ({reason}). "
                "Check DATABASE_URL, SELECT permissions, and the required columns."
            ) from None

        seen_ids = set()
        for record in records:
            restaurant_id = record["id"]
            if (
                type(restaurant_id) is not int
                or abs(restaurant_id) > 2**53 - 1
                or restaurant_id in seen_ids
            ):
                raise ValueError("PostgreSQL restaurant IDs must be unique integers within the web client's safe range.")
            seen_ids.add(restaurant_id)
            for field in ("name", "category"):
                if not isinstance(record[field], str) or not record[field].strip():
                    raise ValueError(f"PostgreSQL restaurant {restaurant_id} needs a non-empty {field}.")
            if record["sub_category"] is None:
                record["sub_category"] = []
            if not isinstance(record["sub_category"], list) or not all(
                isinstance(category, str) for category in record["sub_category"]
            ):
                raise ValueError(f"PostgreSQL restaurant {restaurant_id} needs a list of text subcategories.")
            for field in ("address", "postal_code", "website", "phone", "email"):
                if record[field] is not None:
                    record[field] = str(record[field])
            for field, limit in (("latitude", 90), ("longitude", 180)):
                if record[field] is not None:
                    value = float(record[field])
                    if not -limit <= value <= limit:
                        raise ValueError(f"PostgreSQL restaurant {restaurant_id} has an invalid {field}.")
                    record[field] = value
            record["coordinates"] = {field: record[field] for field in ("latitude", "longitude")}
        return records

    def _parse_json_list(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate and parse a standard list of restaurant records."""
        validated_records: List[Dict[str, Any]] = []
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Record at index {idx} must be a dictionary")

            missing_keys = REQUIRED_FIELDS - set(item.keys())
            if missing_keys:
                raise ValueError(
                    f"Record at index {idx} (ID: {item.get('id', 'unknown')}) "
                    f"is missing required fields: {sorted(list(missing_keys))}"
                )
            validated_records.append(deepcopy(item))
        return validated_records

    def _parse_geojson(self, geojson_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse GeoJSON FeatureCollection into the strict project restaurant schema."""
        features = geojson_data.get("features", [])
        validated_records: List[Dict[str, Any]] = []

        for idx, feature in enumerate(features, start=1):
            props = feature.get("properties", {})
            geom = feature.get("geometry", {})
            coords = geom.get("coordinates", [None, None])

            lon = props.get("longitude") or (coords[0] if len(coords) >= 2 else None)
            lat = props.get("latitude") or (coords[1] if len(coords) >= 2 else None)

            # Subcategories parsing
            raw_sub = props.get("sub_categories") or "[]"
            sub_cats: List[str] = []
            if isinstance(raw_sub, str):
                try:
                    parsed = json.loads(raw_sub)
                    if isinstance(parsed, list):
                        sub_cats = [clean_category_tag(s) for s in parsed if s]
                except Exception:
                    sub_cats = [clean_category_tag(raw_sub)]
            elif isinstance(raw_sub, list):
                sub_cats = [clean_category_tag(s) for s in raw_sub if s]

            # Address formatting
            street = (props.get("street_address") or "").strip()
            city = (props.get("city") or "Phnom Penh").strip()
            if street:
                address = f"{street}, {city}" if city and city.lower() not in street.lower() else street
            else:
                address = f"{city}, Cambodia" if city else "Phnom Penh, Cambodia"

            social_url = (props.get("social") or "").strip()
            facebook = social_url if "facebook" in social_url.lower() else (social_url if social_url else None)

            record: Dict[str, Any] = {
                "id": idx,
                "name": (props.get("name") or f"Restaurant {idx}").strip(),
                "category": clean_category_tag(props.get("primary_category") or "Restaurant"),
                "sub_category": sub_cats,
                "address": address.strip(),
                "postal_code": str(props.get("postal_code")).strip() if str(props.get("postal_code") or "").strip() else None,
                "website": str(props.get("website")).strip() if str(props.get("website") or "").strip() else None,
                "phone": str(props.get("phone")).strip() if str(props.get("phone") or "").strip() else None,
                "email": str(props.get("email")).strip() if str(props.get("email") or "").strip() else None,
                "social_media": {
                    "facebook": facebook,
                    "instagram": None,
                    "tiktok": None,
                },
                "latitude": float(lat) if lat is not None else 11.5564,
                "longitude": float(lon) if lon is not None else 104.9282,
            }
            validated_records.append(record)

        return validated_records

    @property
    def records(self) -> List[Dict[str, Any]]:
        """Return a copy of the loaded records."""
        if not self._loaded:
            self.load()
        return deepcopy(self._raw_data)

    def get_by_id(self, restaurant_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a single restaurant record by its ID."""
        if not self._loaded:
            self.load()
        record = self._id_index.get(restaurant_id)
        return deepcopy(record) if record is not None else None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert loaded restaurant records into a Pandas DataFrame."""
        if not self._loaded:
            self.load()
        return pd.DataFrame(self._raw_data)

    def get_categories(self) -> List[str]:
        """Get unique primary categories across all restaurants."""
        if not self._loaded:
            self.load()
        cats = {rec["category"] for rec in self._raw_data if rec.get("category")}
        return sorted(list(cats))

    def get_sub_categories(self) -> List[str]:
        """Get unique subcategories across all restaurants."""
        if not self._loaded:
            self.load()
        subcats: Set[str] = set()
        for rec in self._raw_data:
            subs = rec.get("sub_category") or []
            if isinstance(subs, list):
                for s in subs:
                    if s:
                        subcats.add(s)
        return sorted(list(subcats))

    def filter_by(
        self,
        category: Optional[str] = None,
        sub_category: Optional[str] = None,
        postal_code: Optional[str] = None,
        district_keyword: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Filter records by structured attributes (metadata filtering)."""
        if not self._loaded:
            self.load()

        results: List[Dict[str, Any]] = []

        for rec in self._raw_data:
            if category and rec.get("category", "").strip().lower() != category.strip().lower():
                continue

            if sub_category:
                sub_cats = [s.strip().lower() for s in (rec.get("sub_category") or []) if s]
                if sub_category.strip().lower() not in sub_cats:
                    continue

            if postal_code and rec.get("postal_code") != postal_code:
                continue

            if district_keyword:
                address = (rec.get("address") or "").lower()
                name = (rec.get("name") or "").lower()
                target = district_keyword.strip().lower()
                if target not in address and target not in name:
                    continue

            results.append(deepcopy(rec))

        return results

    def __len__(self) -> int:
        if not self._loaded:
            self.load()
        return len(self._raw_data)
