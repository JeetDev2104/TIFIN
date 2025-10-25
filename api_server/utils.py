"""
Utility functions for logging, concurrency, and API helpers
"""

import datetime
import logging
import asyncio
from typing import Any, Dict, List
from functools import wraps
import time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def log_request(endpoint: str, details: str, level: str = "INFO"):
    """
    Log API request details with timestamp.
    
    Args:
        endpoint: API endpoint name
        details: Request details to log
        level: Log level (INFO, WARNING, ERROR)
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_message = f"[{timestamp}] [{endpoint}] {details}"
    
    if level.upper() == "ERROR":
        logger.error(log_message)
    elif level.upper() == "WARNING":
        logger.warning(log_message)
    else:
        logger.info(log_message)


def log_response_time(func):
    """
    Decorator to log function execution time.
    
    Args:
        func: Function to decorate
        
    Returns:
        Decorated function with timing logs
    """
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = await func(*args, **kwargs)
            execution_time = time.time() - start_time
            log_request(
                func.__name__, 
                f"Execution completed in {execution_time:.3f}s"
            )
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            log_request(
                func.__name__, 
                f"Execution failed after {execution_time:.3f}s: {str(e)}", 
                "ERROR"
            )
            raise
    
    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            log_request(
                func.__name__, 
                f"Execution completed in {execution_time:.3f}s"
            )
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            log_request(
                func.__name__, 
                f"Execution failed after {execution_time:.3f}s: {str(e)}", 
                "ERROR"
            )
            raise
    
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    else:
        return sync_wrapper


def validate_chat_request(request_data: Dict[str, Any]) -> List[str]:
    """
    Validate chat request data and return list of validation errors.
    
    Args:
        request_data: Dictionary containing request data
        
    Returns:
        List of validation error messages
    """
    errors = []
    
    # Check required fields
    required_fields = ['chat_id', 'system_prompt', 'user_prompt']
    for field in required_fields:
        if field not in request_data or not request_data[field]:
            errors.append(f"Missing or empty required field: {field}")
    
    # Validate chat_id
    if 'chat_id' in request_data and not isinstance(request_data['chat_id'], str):
        errors.append("chat_id must be a string")
    
    # Validate prompts
    if 'system_prompt' in request_data and len(request_data['system_prompt']) > 1000:
        errors.append("system_prompt is too long (max 1000 characters)")
    
    if 'user_prompt' in request_data and len(request_data['user_prompt']) > 2000:
        errors.append("user_prompt is too long (max 2000 characters)")
    
    # Validate optional parameters
    if 'max_new_tokens' in request_data:
        if not isinstance(request_data['max_new_tokens'], int) or request_data['max_new_tokens'] <= 0:
            errors.append("max_new_tokens must be a positive integer")
        elif request_data['max_new_tokens'] > 512:
            errors.append("max_new_tokens cannot exceed 512")
    
    if 'temperature' in request_data:
        if not isinstance(request_data['temperature'], (int, float)) or not (0.0 <= request_data['temperature'] <= 1.0):
            errors.append("temperature must be a number between 0.0 and 1.0")
    
    return errors


def format_error_response(error_message: str, detail: str = None) -> Dict[str, Any]:
    """
    Format error response in consistent structure.
    
    Args:
        error_message: Main error message
        detail: Additional error details
        
    Returns:
        Formatted error response dictionary
    """
    return {
        "error": error_message,
        "detail": detail,
        "timestamp": datetime.datetime.now().isoformat()
    }


def get_system_stats() -> Dict[str, Any]:
    """
    Get basic system statistics for monitoring.
    
    Returns:
        Dictionary with system stats
    """
    import psutil
    import os
    
    try:
        return {
            "cpu_percent": psutil.cpu_percent(),
            "memory_percent": psutil.virtual_memory().percent,
            "disk_percent": psutil.disk_usage('/').percent,
            "process_id": os.getpid(),
            "timestamp": datetime.datetime.now().isoformat()
        }
    except ImportError:
        return {
            "message": "psutil not available for system stats",
            "process_id": os.getpid(),
            "timestamp": datetime.datetime.now().isoformat()
        }


class RateLimiter:
    """
    Simple rate limiter for API endpoints.
    """
    
    def __init__(self, max_requests: int = 100, time_window: int = 60):
        """
        Initialize rate limiter.
        
        Args:
            max_requests: Maximum requests allowed in time window
            time_window: Time window in seconds
        """
        self.max_requests = max_requests
        self.time_window = time_window
        self.requests = {}
    
    def is_allowed(self, client_id: str) -> bool:
        """
        Check if request is allowed for given client.
        
        Args:
            client_id: Unique client identifier
            
        Returns:
            True if request is allowed, False otherwise
        """
        now = time.time()
        
        # Clean old requests
        if client_id in self.requests:
            self.requests[client_id] = [
                req_time for req_time in self.requests[client_id]
                if now - req_time < self.time_window
            ]
        else:
            self.requests[client_id] = []
        
        # Check if under limit
        if len(self.requests[client_id]) < self.max_requests:
            self.requests[client_id].append(now)
            return True
        
        return False
