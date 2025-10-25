"""
Pydantic models for API request and response schemas
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class ChatRequest(BaseModel):
    """Request model for single chat query."""
    chat_id: str = Field(..., description="Unique identifier for the chat session")
    system_prompt: str = Field(..., description="System instruction for the model")
    user_prompt: str = Field(..., description="User's question or input")
    max_new_tokens: Optional[int] = Field(128, description="Maximum number of new tokens to generate")
    temperature: Optional[float] = Field(0.7, description="Sampling temperature (0.0 to 1.0)")
    do_sample: Optional[bool] = Field(True, description="Whether to use sampling")


class ChatResponse(BaseModel):
    """Response model for single chat query."""
    chat_id: str = Field(..., description="Unique identifier for the chat session")
    response: str = Field(..., description="Model's generated response")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")


class BatchRequest(BaseModel):
    """Request model for batched chat queries."""
    queries: List[ChatRequest] = Field(..., description="List of chat requests to process")


class BatchResponse(BaseModel):
    """Response model for batched chat queries."""
    responses: List[ChatResponse] = Field(..., description="List of chat responses")
    total_queries: int = Field(..., description="Total number of queries processed")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    status: str = Field(..., description="Health status")
    message: str = Field(..., description="Health check message")
    model_name: Optional[str] = Field(None, description="Name of the loaded model")
    test_response: Optional[str] = Field(None, description="Test response from model")


class ErrorResponse(BaseModel):
    """Response model for error cases."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.now, description="Error timestamp")
