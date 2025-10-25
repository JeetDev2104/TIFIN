"""
Async HTTP Load Tester for LLM QnA API Server
Alternative to Locust for programmatic load testing with detailed metrics
"""

import aiohttp
import asyncio
import time
import json
import uuid
import csv
import os
from statistics import mean, median, stdev
from typing import List, Dict, Any
import argparse
from datetime import datetime

class AsyncLoadTester:
    """Async load tester for the LLM QnA API."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url
        self.results: List[Dict[str, Any]] = []
        self.start_time = None
        self.end_time = None
        
        # Ensure results directory exists
        os.makedirs("load_tests", exist_ok=True)
        self.log_file = "load_tests/async_results.jsonl"
    
    def log_event(self, data: Dict[str, Any]):
        """Log event data to JSONL file."""
        with open(self.log_file, "a") as f:
            f.write(json.dumps(data) + "\n")
    
    async def single_request(self, session: aiohttp.ClientSession, worker_id: int, request_id: int) -> Dict[str, Any]:
        """Make a single API request."""
        payload = {
            "chat_id": f"async_test_{worker_id}_{request_id}",
            "system_prompt": "You are a helpful AI assistant.",
            "user_prompt": f"Test question {request_id} from worker {worker_id}",
            "max_new_tokens": 80,
            "temperature": 0.7,
            "do_sample": True
        }
        
        start_time = time.perf_counter()
        request_uuid = str(uuid.uuid4())
        
        try:
            async with session.post(f"{self.base_url}/chat", json=payload, timeout=60) as response:
                text = await response.text()
                latency_ms = (time.perf_counter() - start_time) * 1000
                
                result = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "request_id": request_uuid,
                    "worker_id": worker_id,
                    "request_number": request_id,
                    "endpoint": "/chat",
                    "status": response.status,
                    "latency_ms": int(latency_ms),
                    "response_size": len(text),
                    "error": None,
                    "model": "SmolLM2-135M-Instruct",
                    "request_type": "async_test"
                }
                
                self.log_event(result)
                return result
                
        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            result = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "request_id": request_uuid,
                "worker_id": worker_id,
                "request_number": request_id,
                "endpoint": "/chat",
                "status": 0,
                "latency_ms": int(latency_ms),
                "response_size": 0,
                "error": str(e),
                "model": "SmolLM2-135M-Instruct",
                "request_type": "async_test"
            }
            
            self.log_event(result)
            return result
    
    async def batch_request(self, session: aiohttp.ClientSession, worker_id: int, request_id: int) -> Dict[str, Any]:
        """Make a batch API request."""
        queries = [
            {
                "chat_id": f"batch_{worker_id}_{request_id}_1",
                "system_prompt": "You are a helpful assistant.",
                "user_prompt": f"Batch question 1 from worker {worker_id}",
                "max_new_tokens": 60
            },
            {
                "chat_id": f"batch_{worker_id}_{request_id}_2",
                "system_prompt": "You are a helpful assistant.",
                "user_prompt": f"Batch question 2 from worker {worker_id}",
                "max_new_tokens": 60
            }
        ]
        
        payload = {"queries": queries}
        
        start_time = time.perf_counter()
        request_uuid = str(uuid.uuid4())
        
        try:
            async with session.post(f"{self.base_url}/chat/batched", json=payload, timeout=90) as response:
                text = await response.text()
                latency_ms = (time.perf_counter() - start_time) * 1000
                
                result = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "request_id": request_uuid,
                    "worker_id": worker_id,
                    "request_number": request_id,
                    "endpoint": "/chat/batched",
                    "status": response.status,
                    "latency_ms": int(latency_ms),
                    "response_size": len(text),
                    "error": None,
                    "model": "SmolLM2-135M-Instruct",
                    "request_type": "async_batch_test",
                    "batch_size": len(queries)
                }
                
                self.log_event(result)
                return result
                
        except Exception as e:
            latency_ms = (time.perf_counter() - start_time) * 1000
            
            result = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "request_id": request_uuid,
                "worker_id": worker_id,
                "request_number": request_id,
                "endpoint": "/chat/batched",
                "status": 0,
                "latency_ms": int(latency_ms),
                "response_size": 0,
                "error": str(e),
                "model": "SmolLM2-135M-Instruct",
                "request_type": "async_batch_test",
                "batch_size": len(queries)
            }
            
            self.log_event(result)
            return result
    
    async def worker(self, session: aiohttp.ClientSession, worker_id: int, requests_per_worker: int, batch_ratio: float = 0.2):
        """Worker coroutine that makes multiple requests."""
        for i in range(requests_per_worker):
            # Mix single and batch requests
            if i % int(1 / batch_ratio) == 0:
                result = await self.batch_request(session, worker_id, i)
            else:
                result = await self.single_request(session, worker_id, i)
            
            self.results.append(result)
            
            # Small delay between requests
            await asyncio.sleep(0.1)
    
    async def run_load_test(self, concurrent_users: int = 10, requests_per_user: int = 5, batch_ratio: float = 0.2):
        """Run the load test."""
        print(f"🚀 Starting async load test...")
        print(f"   Concurrent users: {concurrent_users}")
        print(f"   Requests per user: {requests_per_user}")
        print(f"   Batch ratio: {batch_ratio:.1%}")
        print(f"   Total requests: {concurrent_users * requests_per_user}")
        print(f"   Results will be logged to: {self.log_file}")
        print()
        
        # Clear previous results
        if os.path.exists(self.log_file):
            os.remove(self.log_file)
        
        self.start_time = time.time()
        
        connector = aiohttp.TCPConnector(limit=100, limit_per_host=50)
        timeout = aiohttp.ClientTimeout(total=60)
        
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            # Create worker tasks
            tasks = [
                self.worker(session, i, requests_per_user, batch_ratio)
                for i in range(concurrent_users)
            ]
            
            # Run all workers concurrently
            await asyncio.gather(*tasks)
        
        self.end_time = time.time()
        
        # Generate summary
        self.generate_summary()
    
    def generate_summary(self):
        """Generate and save test summary."""
        if not self.results:
            print("❌ No results to summarize")
            return
        
        total_time = self.end_time - self.start_time
        total_requests = len(self.results)
        successful_requests = len([r for r in self.results if r['status'] == 200])
        failed_requests = total_requests - successful_requests
        
        # Calculate metrics
        latencies = [r['latency_ms'] for r in self.results if r['status'] == 200]
        
        if latencies:
            avg_latency = mean(latencies)
            median_latency = median(latencies)
            p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]
            p99_latency = sorted(latencies)[int(len(latencies) * 0.99)]
            std_latency = stdev(latencies) if len(latencies) > 1 else 0
        else:
            avg_latency = median_latency = p95_latency = p99_latency = std_latency = 0
        
        rps = total_requests / total_time if total_time > 0 else 0
        error_rate = (failed_requests / total_requests) * 100 if total_requests > 0 else 0
        
        # Print summary
        print("📊 Load Test Summary")
        print("=" * 50)
        print(f"Total Duration: {total_time:.2f} seconds")
        print(f"Total Requests: {total_requests}")
        print(f"Successful Requests: {successful_requests}")
        print(f"Failed Requests: {failed_requests}")
        print(f"Error Rate: {error_rate:.2f}%")
        print(f"Requests Per Second: {rps:.2f}")
        print()
        print("Latency Metrics (ms):")
        print(f"  Average: {avg_latency:.2f}")
        print(f"  Median: {median_latency:.2f}")
        print(f"  95th Percentile: {p95_latency:.2f}")
        print(f"  99th Percentile: {p99_latency:.2f}")
        print(f"  Standard Deviation: {std_latency:.2f}")
        
        # Save summary to CSV
        summary_file = "load_tests/async_summary.csv"
        with open(summary_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Metric', 'Value'])
            writer.writerow(['Total Duration (s)', f"{total_time:.2f}"])
            writer.writerow(['Total Requests', total_requests])
            writer.writerow(['Successful Requests', successful_requests])
            writer.writerow(['Failed Requests', failed_requests])
            writer.writerow(['Error Rate (%)', f"{error_rate:.2f}"])
            writer.writerow(['RPS', f"{rps:.2f}"])
            writer.writerow(['Avg Latency (ms)', f"{avg_latency:.2f}"])
            writer.writerow(['Median Latency (ms)', f"{median_latency:.2f}"])
            writer.writerow(['P95 Latency (ms)', f"{p95_latency:.2f}"])
            writer.writerow(['P99 Latency (ms)', f"{p99_latency:.2f}"])
            writer.writerow(['Std Dev Latency (ms)', f"{std_latency:.2f}"])
        
        print(f"\n📁 Summary saved to: {summary_file}")
        print(f"📁 Detailed logs saved to: {self.log_file}")


async def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Async Load Tester for LLM QnA API')
    parser.add_argument('--host', default='http://127.0.0.1:8000', help='API host URL')
    parser.add_argument('--users', type=int, default=10, help='Number of concurrent users')
    parser.add_argument('--requests', type=int, default=5, help='Requests per user')
    parser.add_argument('--batch-ratio', type=float, default=0.2, help='Ratio of batch requests (0.0-1.0)')
    
    args = parser.parse_args()
    
    tester = AsyncLoadTester(args.host)
    await tester.run_load_test(
        concurrent_users=args.users,
        requests_per_user=args.requests,
        batch_ratio=args.batch_ratio
    )


if __name__ == "__main__":
    asyncio.run(main())
