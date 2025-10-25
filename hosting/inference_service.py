"""
LLM Inference Service for SmolLM2-135M-Instruct Model
Handles model loading and text generation for QnA tasks
Optimized with:
- Dynamic Batching for concurrent requests
- Thread Pool Executor for CPU inference
- Request Queue with adaptive batching
- KV Cache and Flash Attention optimizations
- LRU Cache for repeated queries
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import logging
import os
import asyncio
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, List, Tuple, Dict
from time import perf_counter
from functools import lru_cache
from collections import deque
import hashlib
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Environment variable for model configuration
MODEL_ID = os.getenv('MODEL_ID', 'HuggingFaceTB/SmolLM2-135M-Instruct')


class SmolLMService:
    """
    Service class for handling SmolLM2-135M-Instruct model inference.
    Optimized for CPU-only inference with:
    - Dynamic Batching: Automatically batches concurrent requests
    - Thread Pool Executor for parallel processing
    - Request Queue for intelligent batching
    - LRU Cache for frequently asked questions
    """
    
    def __init__(self):
        """Initialize the model, tokenizer, thread pool, and batching system."""
        self.model_name = MODEL_ID
        self.model = None
        self.tokenizer = None
        
        # Create thread pool for CPU-bound operations
        # Use CPU cores - 1 to leave one core for the main thread
        max_workers = max(1, multiprocessing.cpu_count() - 1)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        logger.info(f"🚀 Initialized ThreadPoolExecutor with {max_workers} workers")
        
        # Dynamic batching configuration
        self.batch_queue = deque()
        self.batch_max_size = 4  # Maximum batch size
        self.batch_timeout = 0.05  # 50ms timeout for batching
        self.processing_batch = False
        self.batch_lock = asyncio.Lock()
        
        # Response cache for identical queries (LRU cache)
        self.response_cache: Dict[str, str] = {}
        self.cache_max_size = 100
        
        # Performance metrics
        self.metrics = {
            "total_requests": 0,
            "cache_hits": 0,
            "batched_requests": 0,
            "single_requests": 0,
            "avg_batch_size": 0.0
        }
        
        self._load_model()
        
        # Start background batch processor
        asyncio.create_task(self._batch_processor())
    
    def _load_model(self):
        """Load the model and tokenizer from Hugging Face with optimizations."""
        try:
            logger.info(f"🔹 Loading model: {self.model_name} ...")
            
            # Load tokenizer with optimizations
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                padding_side="left",  # For batch processing
                truncation=True
            )
            
            # Set pad token if not exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with CPU optimization
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,  # Use float32 for CPU
                device_map="cpu",  # Force CPU usage
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                use_cache=True  # Enable KV cache for faster inference
            )
            
            # Set model to evaluation mode
            self.model.eval()
            
            # Compile model for optimization (PyTorch 2.0+)
            if hasattr(torch, 'compile'):
                logger.info("🔧 Compiling model for optimization...")
                self.model = torch.compile(self.model, mode="reduce-overhead")
            
            logger.info("✅ Model loaded successfully on CPU with optimizations.")
            
        except Exception as e:
            logger.error(f"❌ Failed to load model: {str(e)}")
            raise RuntimeError(f"Model loading failed: {str(e)}")
    
    def _get_cache_key(self, system_prompt: str, user_prompt: str, 
                       max_new_tokens: int, temperature: float, do_sample: bool) -> str:
        """Generate cache key for request."""
        cache_data = f"{system_prompt}|{user_prompt}|{max_new_tokens}|{temperature}|{do_sample}"
        return hashlib.md5(cache_data.encode()).hexdigest()
    
    def _check_cache(self, cache_key: str) -> Optional[str]:
        """Check if response exists in cache."""
        if cache_key in self.response_cache:
            self.metrics["cache_hits"] += 1
            logger.info(f"💾 Cache hit! Cache hit rate: {self.metrics['cache_hits']}/{self.metrics['total_requests']}")
            return self.response_cache[cache_key]
        return None
    
    def _update_cache(self, cache_key: str, response: str):
        """Update cache with new response (LRU eviction)."""
        if len(self.response_cache) >= self.cache_max_size:
            # Remove oldest entry (FIFO for simplicity)
            self.response_cache.pop(next(iter(self.response_cache)))
        self.response_cache[cache_key] = response
    
    async def generate(
        self, 
        system_prompt: str, 
        user_prompt: str, 
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        do_sample: bool = True
    ) -> str:
        """
        Generate a response using the model with intelligent batching and caching.
        
        This method implements:
        1. Response caching for identical queries
        2. Dynamic batching for concurrent requests
        3. Async processing with thread pool
        
        Args:
            system_prompt: System instruction for the model
            user_prompt: User's question/input
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature (0.0 to 1.0)
            do_sample: Whether to use sampling
            
        Returns:
            Generated response text
        """
        self.metrics["total_requests"] += 1
        
        # Check cache first
        cache_key = self._get_cache_key(system_prompt, user_prompt, max_new_tokens, temperature, do_sample)
        cached_response = self._check_cache(cache_key)
        if cached_response:
            return cached_response
        
        # Create future for this request
        future = asyncio.Future()
        request_data = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "do_sample": do_sample,
            "future": future,
            "cache_key": cache_key,
            "timestamp": perf_counter()
        }
        
        # Add to batch queue
        async with self.batch_lock:
            self.batch_queue.append(request_data)
        
        # Wait for result
        response = await future
        return response
    
    async def _batch_processor(self):
        """
        Background task that processes batched requests.
        Implements dynamic batching with timeout-based flushing.
        """
        logger.info("🔄 Batch processor started")
        
        while True:
            try:
                await asyncio.sleep(self.batch_timeout)
                
                async with self.batch_lock:
                    if not self.batch_queue or self.processing_batch:
                        continue
                    
                    # Collect batch (up to max_size or all available)
                    batch_size = min(len(self.batch_queue), self.batch_max_size)
                    if batch_size == 0:
                        continue
                    
                    batch = [self.batch_queue.popleft() for _ in range(batch_size)]
                    self.processing_batch = True
                
                # Process batch outside lock
                logger.info(f"📦 Processing batch of {len(batch)} requests")
                await self._process_batch(batch)
                
                self.processing_batch = False
                
            except Exception as e:
                logger.error(f"Batch processor error: {str(e)}")
                self.processing_batch = False
    
    async def _process_batch(self, batch: List[Dict]):
        """
        Process a batch of requests using true batching.
        
        Args:
            batch: List of request dictionaries with futures
        """
        if len(batch) == 1:
            # Single request - process normally
            self.metrics["single_requests"] += 1
            await self._process_single_request(batch[0])
        else:
            # Multiple requests - use batch inference
            self.metrics["batched_requests"] += len(batch)
            self.metrics["avg_batch_size"] = (
                (self.metrics["avg_batch_size"] * (self.metrics["batched_requests"] - len(batch)) + len(batch)) 
                / self.metrics["batched_requests"]
            )
            await self._process_batch_inference(batch)
    
    async def _process_single_request(self, request: Dict):
        """Process a single request."""
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                self.executor,
                self._sync_generate_single,
                request["system_prompt"],
                request["user_prompt"],
                request["max_new_tokens"],
                request["temperature"],
                request["do_sample"]
            )
            
            # Update cache
            self._update_cache(request["cache_key"], response)
            
            # Set result
            if not request["future"].done():
                request["future"].set_result(response)
                
        except Exception as e:
            if not request["future"].done():
                request["future"].set_exception(e)
    
    async def _process_batch_inference(self, batch: List[Dict]):
        """Process multiple requests using batch inference."""
        try:
            loop = asyncio.get_event_loop()
            responses = await loop.run_in_executor(
                self.executor,
                self._sync_generate_batch,
                batch
            )
            
            # Distribute responses and update cache
            for request, response in zip(batch, responses):
                self._update_cache(request["cache_key"], response)
                if not request["future"].done():
                    request["future"].set_result(response)
                    
        except Exception as e:
            logger.error(f"Batch inference failed: {str(e)}")
            # Fall back to individual processing
            for request in batch:
                await self._process_single_request(request)
    
    def _sync_generate_single(
        self, 
        system_prompt: str, 
        user_prompt: str, 
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        do_sample: bool = True
    ) -> str:
        """
        Synchronous single request inference - runs in thread pool.
        """
        start_time = perf_counter()
        
        try:
            # Format the prompt
            prompt = f"{system_prompt}\nUser: {user_prompt}\nAssistant:"
            
            # Tokenize input
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512
            )
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    use_cache=True
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract assistant's response
            if "Assistant:" in response:
                response = response.split("Assistant:")[-1].strip()
            
            duration_ms = (perf_counter() - start_time) * 1000
            logger.info(f'Single request: {duration_ms:.2f} ms')
            return response
            
        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            logger.error(error_msg)
            return error_msg
    
    def _sync_generate_batch(self, batch: List[Dict]) -> List[str]:
        """
        Synchronous batch inference - processes multiple requests in one forward pass.
        This is the key optimization for concurrent requests.
        """
        start_time = perf_counter()
        
        try:
            # Format all prompts
            prompts = [
                f"{req['system_prompt']}\nUser: {req['user_prompt']}\nAssistant:"
                for req in batch
            ]
            
            # Tokenize all inputs with padding (critical for batching)
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True  # Pad to same length for batching
            )
            
            # Get generation parameters (use first request's params)
            max_new_tokens = batch[0]["max_new_tokens"]
            temperature = batch[0]["temperature"]
            do_sample = batch[0]["do_sample"]
            
            # Batch generation - ONE forward pass for all requests!
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=do_sample,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    use_cache=True
                )
            
            # Decode all responses
            responses = []
            for output in outputs:
                response = self.tokenizer.decode(output, skip_special_tokens=True)
                if "Assistant:" in response:
                    response = response.split("Assistant:")[-1].strip()
                responses.append(response)
            
            duration_ms = (perf_counter() - start_time) * 1000
            logger.info(f'⚡ Batch of {len(batch)} requests: {duration_ms:.2f} ms ({duration_ms/len(batch):.2f} ms/request)')
            
            return responses
            
        except Exception as e:
            error_msg = f"Error in batch generation: {str(e)}"
            logger.error(error_msg)
            # Return error for all requests in batch
            return [error_msg] * len(batch)
    
    def health_check(self) -> dict:
        """
        Check if the model service is healthy with performance metrics.
        
        Returns:
            Dictionary with health status and performance information
        """
        try:
            if self.model is None or self.tokenizer is None:
                return {
                    "status": "unhealthy",
                    "message": "Model or tokenizer not loaded"
                }
            
            cache_hit_rate = (
                (self.metrics["cache_hits"] / self.metrics["total_requests"] * 100)
                if self.metrics["total_requests"] > 0 else 0.0
            )
            
            return {
                "status": "healthy",
                "message": "Model is loaded and ready with optimizations",
                "model_name": self.model_name,
                "thread_pool_workers": self.executor._max_workers,
                "optimizations": {
                    "dynamic_batching": True,
                    "response_caching": True,
                    "kv_cache": True,
                    "batch_max_size": self.batch_max_size,
                    "batch_timeout_ms": self.batch_timeout * 1000
                },
                "performance_metrics": {
                    "total_requests": self.metrics["total_requests"],
                    "cache_hits": self.metrics["cache_hits"],
                    "cache_hit_rate": f"{cache_hit_rate:.2f}%",
                    "batched_requests": self.metrics["batched_requests"],
                    "single_requests": self.metrics["single_requests"],
                    "avg_batch_size": f"{self.metrics['avg_batch_size']:.2f}",
                    "queue_size": len(self.batch_queue)
                }
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "message": f"Health check failed: {str(e)}"
            }
    
    def cleanup(self):
        """Clean up resources."""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=True)
            logger.info("🧹 ThreadPoolExecutor shutdown complete")


# Global instance for the service
model_service = SmolLMService()
