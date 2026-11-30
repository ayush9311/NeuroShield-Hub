"""
Migrate the legacy SQLite NeuroShield Hub database to MongoDB.

Usage:
  Set SQLITE_PATH, MONGODB_URI and MONGODB_DB_NAME, then run:
      python migrate_sqlite_to_mongodb.py

The main application does NOT import sqlite3. This file is only a one-time
migration utility for existing data.
"""

import os
import sqlite3
from uuid import uuid4
from pymongo import MongoClient, ASCENDING, DESCENDING

SQLITE_PATH = os.environ.get(
    "SQLITE_PATH",
    os.path.join("instance", "neuroshield.db"),
)
MONGODB_URI = os.environ.get(
    "MONGODB_URI",
    "mongodb://localhost:27017/",
)
MONGODB_DB_NAME = os.environ.get(
    "MONGODB_DB_NAME",
    "neuroshield_hub",
)


def new_id():
    return str(uuid4())


def rows(conn, table):
    cursor = conn.execute(f"SELECT * FROM {table}")
    columns = [item[0] for item in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def main():
    if not os.path.exists(SQLITE_PATH):
        raise FileNotFoundError(f"SQLite database not found: {SQLITE_PATH}")

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row

    client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    db = client[MONGODB_DB_NAME]

    # Preserve the old integer IDs by storing them as strings in MongoDB.
    user_id_map = {}

    for user in rows(conn, "users"):
        mongo_user_id = str(user["id"])
        user_id_map[user["id"]] = mongo_user_id

        db.users.update_one(
            {"email": user["email"]},
            {
                "$set": {
                    "_id": mongo_user_id,
                    "full_name": user["full_name"],
                    "email": user["email"],
                    "password_hash": user["password_hash"],
                    "institution": user["institution"],
                    "course": user["course"],
                    "created_at": user["created_at"],
                }
            },
            upsert=True,
        )

    for item in rows(conn, "mood_entries"):
        item_id = str(item["id"])
        db.mood_entries.update_one(
            {"_id": item_id},
            {
                "$set": {
                    "user_id": user_id_map.get(item["user_id"], str(item["user_id"])),
                    "mood_score": item["mood_score"],
                    "stress_score": item["stress_score"],
                    "sleep_hours": item["sleep_hours"],
                    "energy_score": item["energy_score"],
                    "social_score": item["social_score"],
                    "focus_score": item["focus_score"],
                    "journal_text": item["journal_text"],
                    "risk_label": item["risk_label"],
                    "risk_style": item["risk_style"],
                    "risk_probability": item["risk_probability"],
                    "created_at": item["created_at"],
                }
            },
            upsert=True,
        )

    for item in rows(conn, "dataset_assessments"):
        item_id = str(item["id"])
        import json
        try:
            input_data = json.loads(item["input_data"])
        except Exception:
            input_data = item["input_data"]

        db.dataset_assessments.update_one(
            {"_id": item_id},
            {
                "$set": {
                    "user_id": user_id_map.get(item["user_id"], str(item["user_id"])),
                    "input_data": input_data,
                    "predicted_label": item["predicted_label"],
                    "predicted_probability": item["predicted_probability"],
                    "created_at": item["created_at"],
                }
            },
            upsert=True,
        )

    for item in rows(conn, "emergency_contacts"):
        item_id = str(item["id"])
        db.emergency_contacts.update_one(
            {"user_id": user_id_map.get(item["user_id"], str(item["user_id"]))},
            {
                "$set": {
                    "_id": item_id,
                    "user_id": user_id_map.get(item["user_id"], str(item["user_id"])),
                    "contact_name": item["contact_name"],
                    "relation": item["relation"],
                    "contact_phone": item["contact_phone"],
                    "contact_email": item["contact_email"],
                    "created_at": item["created_at"],
                    "updated_at": item["updated_at"],
                }
            },
            upsert=True,
        )

    for item in rows(conn, "alert_history"):
        item_id = str(item["id"])
        db.alert_history.update_one(
            {"_id": item_id},
            {
                "$set": {
                    "user_id": user_id_map.get(item["user_id"], str(item["user_id"])),
                    "contact_name": item["contact_name"],
                    "contact_phone": item["contact_phone"],
                    "contact_email": item["contact_email"],
                    "alert_message": item["alert_message"],
                    "status": item["status"],
                    "created_at": item["created_at"],
                }
            },
            upsert=True,
        )

    db.users.create_index([("email", ASCENDING)], unique=True)
    db.mood_entries.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
    db.dataset_assessments.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
    db.emergency_contacts.create_index([("user_id", ASCENDING)], unique=True)
    db.alert_history.create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])

    conn.close()
    client.close()

    print("Migration completed successfully.")
    print(f"MongoDB database: {MONGODB_DB_NAME}")


if __name__ == "__main__":
    main()
