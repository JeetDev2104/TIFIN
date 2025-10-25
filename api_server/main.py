"""
FastAPI application for LLM QnA API Server
Main entry point with all API endpoints
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import asyncio
import sys
import os
from typing import List

# Add the parent directory to the path to import hosting module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api_server.models import (
    ChatRequest, ChatResponse, BatchRequest, BatchResponse, 
    HealthResponse, ErrorResponse
)
from api_server.utils import (
    log_request, log_response_time, validate_chat_request, 
    format_error_response, get_system_stats, RateLimiter
)
from hosting.inference_service import model_service

# Initialize FastAPI app
app = FastAPI(
    title="LLM QnA API Server",
    description="Production-ready API server for SmolLM2-135M-Instruct model",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize rate limiter
rate_limiter = RateLimiter(max_requests=50, time_window=60)


@app.get("/", response_model=dict)
async def home():
    """Root endpoint with basic API information."""
    return {
        "message": "LLM QnA API Server running successfully 🚀",
        "version": "1.0.0",
        "model": "SmolLM2-135M-Instruct",
        "endpoints": {
            "single_chat": "/chat",
            "batch_chat": "/chat/batched",
            "health": "/health",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint to verify model status."""
    try:
        health_info = model_service.health_check()
        return HealthResponse(**health_info)
    except Exception as e:
        log_request("health_check", f"Health check failed: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.get("/stats", response_model=dict)
async def get_stats():
    """Get system statistics for monitoring."""
    try:
        stats = get_system_stats()
        return stats
    except Exception as e:
        log_request("get_stats", f"Failed to get stats: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.post("/chat", response_model=ChatResponse)
@log_response_time
async def chat(request: ChatRequest):
    """
    Single chat endpoint for processing one query at a time.
    
    Args:
        request: Chat request with system prompt, user prompt, and parameters
        
    Returns:
        Chat response with generated text
    """
    try:
        # Validate request
        validation_errors = validate_chat_request(request.dict())
        if validation_errors:
            log_request("chat", f"Validation errors: {validation_errors}", "WARNING")
            raise HTTPException(status_code=400, detail=f"Validation errors: {validation_errors}")
        
        # Log request
        log_request(
            "chat", 
            f"Processing chat_id: {request.chat_id}, prompt_length: {len(request.user_prompt)}"
        )
        
        # Generate response (async)
        response_text = await model_service.generate(
            system_prompt=request.system_prompt,
            user_prompt=request.user_prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            do_sample=request.do_sample
        )
        
        # Log successful response
        log_request(
            "chat", 
            f"Successfully processed chat_id: {request.chat_id}, response_length: {len(response_text)}"
        )
        
        return ChatResponse(
            chat_id=request.chat_id,
            response=response_text
        )
        
    except HTTPException:
        raise
    except Exception as e:
        log_request("chat", f"Unexpected error: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/chat/batched", response_model=BatchResponse)
@log_response_time
async def chat_batched(request: BatchRequest):
    """
    Batched chat endpoint for processing multiple queries concurrently.
    
    Args:
        request: Batch request containing list of chat requests
        
    Returns:
        Batch response with all generated responses
    """
    try:
        # Validate batch request
        if not request.queries:
            raise HTTPException(status_code=400, detail="No queries provided in batch request")
        
        if len(request.queries) > 10:  # Limit batch size
            raise HTTPException(status_code=400, detail="Batch size cannot exceed 10 queries")
        
        # Validate each query
        for i, query in enumerate(request.queries):
            validation_errors = validate_chat_request(query.dict())
            if validation_errors:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Validation errors in query {i}: {validation_errors}"
                )
        
        # Log batch request
        log_request(
            "chat_batched", 
            f"Processing batch with {len(request.queries)} queries"
        )
        
        # Process queries concurrently
        async def process_single_query(query: ChatRequest) -> ChatResponse:
            """Process a single query asynchronously."""
            try:
                response_text = await model_service.generate(
                    system_prompt=query.system_prompt,
                    user_prompt=query.user_prompt,
                    max_new_tokens=query.max_new_tokens,
                    temperature=query.temperature,
                    do_sample=query.do_sample
                )
                return ChatResponse(
                    chat_id=query.chat_id,
                    response=response_text
                )
            except Exception as e:
                log_request(
                    "process_single_query", 
                    f"Error processing query {query.chat_id}: {str(e)}", 
                    "ERROR"
                )
                return ChatResponse(
                    chat_id=query.chat_id,
                    response=f"Error processing query: {str(e)}"
                )
        
        # Execute all queries concurrently
        responses = await asyncio.gather(
            *[process_single_query(query) for query in request.queries],
            return_exceptions=True
        )
        
        # Handle any exceptions that occurred
        final_responses = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                final_responses.append(ChatResponse(
                    chat_id=request.queries[i].chat_id,
                    response=f"Error processing query: {str(response)}"
                ))
            else:
                final_responses.append(response)
        
        # Log successful batch processing
        log_request(
            "chat_batched", 
            f"Successfully processed batch with {len(final_responses)} responses"
        )
        
        return BatchResponse(
            responses=final_responses,
            total_queries=len(final_responses)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        log_request("chat_batched", f"Unexpected error: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Custom HTTP exception handler."""
    log_request(
        "exception_handler", 
        f"HTTP {exc.status_code}: {exc.detail}", 
        "WARNING"
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=format_error_response(exc.detail)
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """General exception handler for unexpected errors."""
    log_request(
        "exception_handler", 
        f"Unexpected error: {str(exc)}", 
        "ERROR"
    )
    return JSONResponse(
        status_code=500,
        content=format_error_response("Internal server error", str(exc))
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        log_level="info"
    )
