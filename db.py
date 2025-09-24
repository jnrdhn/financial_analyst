from sqlalchemy import create_engine, Column, Integer, String, JSON, DateTime
from sqlalchemy.ext.declarative import declarative_base
from  sqlalchemy.orm import sessionmaker, Session
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()


DATABASE_URL = f"mysql+mysqlconnector://{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}@{os.getenv('DB_HOST')}/{os.getenv('DB_NAME')}"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Log(Base):
    __tablename__ = "logs"
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    request_task = Column(String(1024))
    response_json = Column(JSON)

Base.metadata.create_all(bind=engine) # This creates the table

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def log_request_response(db: Session, request_task: str, response_json: dict):
    db_log = Log(request_task=request_task, response_json=response_json)
    db.add(db_log)
    db.commit()
    db.refresh(db_log)
    return db_log