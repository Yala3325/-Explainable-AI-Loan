
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base

# ==========================================
# DATABASE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = BASE_DIR / "loan_history.db"

DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

# ==========================================
# CREATE DATABASE ENGINE
# ==========================================

engine = create_engine(
    DATABASE_URL,
    connect_args={
        "check_same_thread": False,
        "timeout": 30
    },
    pool_pre_ping=True
)

# ==========================================
# SQLITE CONNECTION IMPROVEMENTS
# ==========================================

@event.listens_for(engine, "connect")
def configure_sqlite(dbapi_connection, connection_record):

    cursor = dbapi_connection.cursor()

    # Enable foreign key constraints
    cursor.execute("PRAGMA foreign_keys=ON")

    # Set database busy timeout
    cursor.execute("PRAGMA busy_timeout=5000")

    cursor.close()

# ==========================================
# DATABASE SESSION
# ==========================================

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    expire_on_commit=False
)

# ==========================================
# BASE MODEL
# ==========================================

Base = declarative_base()

# ==========================================
# DATABASE DEPENDENCY
# ==========================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
