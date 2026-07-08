import enum
import uuid
from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import String, ForeignKey, DateTime, Boolean, Enum as SQLEnum, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship
from src.database import Base

class UserRole(str, enum.Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"

class User(Base):
    """SQLAlchemy model for Users."""
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        SQLEnum(UserRole), 
        default=UserRole.VIEWER, 
        nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        onupdate=lambda: datetime.now(timezone.utc), 
        nullable=False
    )

    # Relationships
    sessions: Mapped[List["Session"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    datasets: Mapped[List["Dataset"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    experiments: Mapped[List["Experiment"]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Session(Base):
    """SQLAlchemy model for Data Science Sessions."""
    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="running", nullable=False)  # running, completed, failed
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        onupdate=lambda: datetime.now(timezone.utc), 
        nullable=False
    )

    # Relationships
    user: Mapped["User"] = relationship(back_populates="sessions")
    datasets: Mapped[List["Dataset"]] = relationship(back_populates="session", cascade="all, delete-orphan")
    experiments: Mapped[List["Experiment"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class Dataset(Base):
    """SQLAlchemy model for Ingested Datasets."""
    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    file_name: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_size: Mapped[int] = mapped_column(nullable=False)
    schema_definition: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # Inferred types, columns, counts
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        nullable=False
    )

    # Relationships
    session: Mapped["Session"] = relationship(back_populates="datasets")
    user: Mapped["User"] = relationship(back_populates="datasets")


class Experiment(Base):
    """SQLAlchemy model for MLflow Run Experiments."""
    __tablename__ = "experiments"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    mlflow_run_id: Mapped[str] = mapped_column(String(100), unique=True, index=True, nullable=False)
    problem_type: Mapped[str] = mapped_column(String(50), nullable=False)  # classification, regression, etc.
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # F1, RMSE, R2
    parameters: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # Hyperparameters
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        nullable=False
    )

    # Relationships
    session: Mapped["Session"] = relationship(back_populates="experiments")
    user: Mapped["User"] = relationship(back_populates="experiments")


class PredictionLog(Base):
    """SQLAlchemy model for logging model serving predictions and explanations."""
    __tablename__ = "prediction_logs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)
    features_input: Mapped[dict] = mapped_column(JSON, nullable=False)
    prediction_output: Mapped[dict] = mapped_column(JSON, nullable=False)
    explanation: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    latency_ms: Mapped[float] = mapped_column(nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), 
        default=lambda: datetime.now(timezone.utc), 
        nullable=False
    )

    # Relationships
    session: Mapped["Session"] = relationship()

