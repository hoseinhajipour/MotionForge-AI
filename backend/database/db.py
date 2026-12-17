from pathlib import Path
import uuid
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
from sqlalchemy import Column, DateTime, Float, Integer, String, Text, create_engine, inspect, text

from backend.core.config import DB_URL

engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class CharacterRecord(Base):
    __tablename__ = "characters"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    source_format = Column(String, nullable=False)
    manifest_json = Column(Text, nullable=False)
    file_path = Column(String, nullable=False)
    thumbnail_path = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class ProjectRecord(Base):
    __tablename__ = "projects"

    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    character_id = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class AnimationRecord(Base):
    __tablename__ = "animations"

    id = Column(String, primary_key=True)
    character_id = Column(String, nullable=False)
    project_id = Column(String, nullable=True)
    prompt = Column(Text, nullable=False)
    metadata_json = Column(Text, nullable=False)
    npz_path = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class SchemaMigration(Base):
    __tablename__ = "schema_migrations"

    id = Column(String, primary_key=True)
    applied_at = Column(DateTime, default=datetime.utcnow)


class MotionDatasetRecord(Base):
    __tablename__ = "motion_datasets"

    id = Column(String, primary_key=True)
    source_name = Column(String, nullable=False)
    label = Column(String, nullable=False)
    description = Column(Text, nullable=False, default="")
    file_path = Column(String, nullable=False)
    motion_path = Column(String, nullable=False)
    frame_count = Column(Integer, nullable=False)
    source_fps = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class MotionCaptureJobRecord(Base):
    __tablename__ = "motion_capture_jobs"

    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    label = Column(String, nullable=False)
    description = Column(Text, nullable=False, default="")
    source_fps = Column(Float, nullable=False, default=30.0)
    status = Column(String, nullable=False, default="queued")
    progress = Column(Float, nullable=False, default=0.0)
    message = Column(Text, nullable=False, default="")
    dataset_ids = Column(Text, nullable=True)
    frame_count = Column(Integer, nullable=True)
    device = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)


class TrainingStatusRecord(Base):
    __tablename__ = "local_training_status"

    id = Column(String, primary_key=True)
    status = Column(String, nullable=False, default="untrained")
    progress = Column(Float, nullable=False, default=0.0)
    message = Column(Text, nullable=False, default="")
    trained_signature = Column(String, nullable=True)
    updated_at = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(engine)

with engine.begin() as connection:
    inspector = inspect(connection)
    character_columns = {column["name"] for column in inspector.get_columns("characters")}
    if "thumbnail_path" not in character_columns:
        connection.execute(text("ALTER TABLE characters ADD COLUMN thumbnail_path VARCHAR"))
    animation_columns = {column["name"] for column in inspector.get_columns("animations")}
    if "project_id" not in animation_columns:
        connection.execute(text("ALTER TABLE animations ADD COLUMN project_id VARCHAR"))
    dataset_columns = {column["name"] for column in inspector.get_columns("motion_datasets")}
    if "description" not in dataset_columns:
        connection.execute(text("ALTER TABLE motion_datasets ADD COLUMN description TEXT NOT NULL DEFAULT ''"))

db = SessionLocal()
if not db.query(SchemaMigration).filter(SchemaMigration.id == "project-history-v1").first():
    default_projects = {}
    for character in db.query(CharacterRecord).all():
        project = db.query(ProjectRecord).filter(ProjectRecord.character_id == character.id).first()
        if not project:
            project = ProjectRecord(
                id=str(uuid.uuid4()),
                name=Path(character.name).stem or character.name,
                character_id=character.id,
            )
            db.add(project)
            db.flush()
        default_projects[character.id] = project.id
    for animation in db.query(AnimationRecord).filter(AnimationRecord.project_id.is_(None)).all():
        if animation.character_id in default_projects:
            animation.project_id = default_projects[animation.character_id]
    db.add(SchemaMigration(id="project-history-v1"))
    db.commit()
db.close()
