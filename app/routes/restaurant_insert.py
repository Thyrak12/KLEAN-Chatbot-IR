"""Opt-in PostgreSQL inserts for testing restaurant synchronization."""

from hmac import compare_digest
import logging
import os
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, StringConstraints
import psycopg
from psycopg import sql

from app.services.search_service import get_search_engine

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/test", tags=["Restaurant Synchronization Test"])
test_token = HTTPBearer(auto_error=False)

RestaurantName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]
Category = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Address = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)]


class TestRestaurantInput(BaseModel):
    name: RestaurantName
    category: Category
    sub_category: list[Category] = Field(default_factory=list, max_length=12)
    address: Address | None = None


class InsertedRestaurant(BaseModel):
    id: int
    name: str


@router.post("/restaurants", response_model=InsertedRestaurant, status_code=status.HTTP_201_CREATED)
def insert_test_restaurant(
    restaurant: TestRestaurantInput,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(test_token)],
) -> InsertedRestaurant:
    """Commit a restaurant and let the regular PostgreSQL poll index it."""
    database_url = os.getenv("RESTAURANT_TEST_WRITE_DATABASE_URL")
    token = os.getenv("RESTAURANT_TEST_TOKEN")
    if not database_url or not token:
        raise HTTPException(404, detail="Test inserts are disabled. Configure the test writer URL and token.")
    if credentials is None or not compare_digest(credentials.credentials.encode(), token.encode()):
        raise HTTPException(401, detail="Enter a valid test token.", headers={"WWW-Authenticate": "Bearer"})

    loader = get_search_engine().loader
    if not loader.uses_postgres:
        raise HTTPException(409, detail="Set DATABASE_URL to the PostgreSQL test database to enable synchronization.")

    query = sql.SQL(
        "INSERT INTO {} (name, category, sub_category, address) VALUES (%s, %s, %s, %s) RETURNING id"
    ).format(sql.Identifier(*loader.relation.split(".")))
    try:
        with psycopg.connect(database_url, connect_timeout=5) as connection:
            connection.execute("SET LOCAL statement_timeout = '10s'")
            row = connection.execute(query, (
                restaurant.name, restaurant.category, restaurant.sub_category, restaurant.address or None,
            )).fetchone()
            if row is None:
                raise HTTPException(409, detail="The database did not insert the test restaurant.")
    except psycopg.Error as exc:
        logger.warning("PostgreSQL test insert failed (%s).", exc.sqlstate or type(exc).__name__)
        raise HTTPException(
            503, detail="Could not save to PostgreSQL. Check the test writer connection and permissions.",
        ) from None
    return InsertedRestaurant(id=row[0], name=restaurant.name)
