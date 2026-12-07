import sqlite3
import pandas as pd

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "loan_clean.csv"

DATABASE_PATH = ROOT / "database" / "arthmedha.db"


def create_database():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. "
            "Run python -m src.data_cleaning first."
        )

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.read_csv(DATA_PATH)

    connection = sqlite3.connect(DATABASE_PATH)

    try:

        df.to_sql(
            "loan_applications",
            connection,
            if_exists="replace",
            index=False
        )

        connection.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_application_id
            ON loan_applications(application_id)
        """)

        connection.commit()

    finally:
        connection.close()

    print("Database created successfully!")

    print("Database location:", DATABASE_PATH)

    print("Records inserted:", len(df))


if __name__ == "__main__":
    create_database()