import os
import uuid
import shutil
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from src.config import settings
from src.database import get_db
from src.logger import logger
from src.auth.models import User, Session, Dataset
from src.auth.security import get_current_user
from src.tasks.pipeline import process_dataset_task

router = APIRouter(prefix="/datasets", tags=["Dataset Ingestion"])

# Enforce default 100MB upload file size limit (100 * 1024 * 1024 bytes)
MAX_FILE_SIZE = 100 * 1024 * 1024
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".parquet"}

class UploadResponse(BaseModel):
    session_id: str
    dataset_id: str
    file_name: str
    file_size: int
    status: str

@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Upload a dataset (CSV, Excel, JSON, Parquet) for automated profiling."""
    # 1. Validate File extension
    file_name = file.filename
    ext = os.path.splitext(file_name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format: {ext}. Allowed: {list(ALLOWED_EXTENSIONS)}"
        )

    # Create local storage directory if missing
    upload_dir = os.path.join(os.getcwd(), "data", "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    # 2. Save file chunks while monitoring size limit
    dataset_id = uuid.uuid4()
    file_path = os.path.join(upload_dir, f"{dataset_id}{ext}")
    
    file_size = 0
    try:
        with open(file_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):  # Read in 1MB chunks
                file_size += len(chunk)
                if file_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"File exceeds maximum upload size limit of {MAX_FILE_SIZE / (1024*1024)}MB"
                    )
                buffer.write(chunk)
    except HTTPException:
        # Delete partial file if too large
        if os.path.exists(file_path):
            os.remove(file_path)
        raise
    except Exception as e:
        logger.error(f"Failed to write uploaded file to disk: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error occurred while saving file to disk"
        )

    # 3. Create Session and Dataset records in relational DB
    session = Session(user_id=current_user.id, status="processing")
    db.add(session)
    await db.flush()  # Retrieve session.id without committing yet

    dataset = Dataset(
        id=dataset_id,
        session_id=session.id,
        user_id=current_user.id,
        file_name=file_name,
        file_path=file_path,
        file_size=file_size
    )
    db.add(dataset)
    await db.commit()

    # 4. Trigger Celery Task asynchronously
    logger.info(f"Triggering schema inference task for Dataset: {dataset.id}")
    process_dataset_task.delay(
        str(dataset.id),
        str(session.id),
        file_path
    )

    return {
        "session_id": str(session.id),
        "dataset_id": str(dataset.id),
        "file_name": file_name,
        "file_size": file_size,
        "status": "processing"
    }

@router.get("/status/{session_id}", tags=["Dataset Ingestion"])
async def get_ingestion_status(
    session_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db)
):
    """Retrieve session ingestion progress and metadata schema."""
    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session UUID format"
        )

    # Fetch session and associated dataset
    from sqlalchemy.future import select
    result = await db.execute(
        select(Session)
        .where(Session.id == session_uuid)
    )
    session = result.scalars().first()

    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )

    # Ensure user has access (Admin or the owner)
    if session.user_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this session data"
        )

    # Get dataset details
    result = await db.execute(
        select(Dataset)
        .where(Dataset.session_id == session_uuid)
    )
    dataset = result.scalars().first()
    
    response_data = {
        "session_id": str(session.id),
        "status": session.status,
        "created_at": session.created_at,
        "updated_at": session.updated_at
    }

    if dataset:
        response_data.update({
            "file_name": dataset.file_name,
            "file_size": dataset.file_size,
            "schema": dataset.schema_definition
        })

    return response_data
