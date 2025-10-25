"""
Performance Benchmark Tool for LLM QnA API
Tests and compares optimization improvements
"""
import requests
import time
import asyncio
from datetime import datetime
from typing import List, Dict
import statistics
import json
from concurrent.futures import ThreadPoolExecutor


BASE_URL = "http://127.0.0.1:8000"


class PerformanceBenchmark:
    """Benchmark tool for testing API performance improvements."""
    
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "tests": []
        }
    
    def test_single_requests(self, num_requests: int = 5) -> Dict:
        """Test sequential single requests."""
        print(f"\n{'='*80}")
        print("TEST 1: Sequential Single Requests")
        print(f"{'='*80}")
        
        times = []
        
        for i in range(num_requests):
            payload = {
                "chat_id": f"single_{i}",
                "system_prompt": "You are a helpful assistant.",
                "user_prompt": f"Tell me a short fact about number {i}."
            }
            
            start = time.time()
            response = requests.post(f"{self.base_url}/chat", json=payload)
            duration = time.time() - start
            times.append(duration)
            
            print(f"Request {i+1}: {duration:.3f}s - Status: {response.status_code}")
        
        total_time = sum(times)
        avg_time = statistics.mean(times)
        
        result = {
            "test_name": "Sequential Single Requests",
            "num_requests": num_requests,
            "total_time": total_time,
            "avg_time": avg_time,
            "min_time": min(times),
            "max_time": max(times),
            "times": times
        }
        
        print(f"\nTotal Time: {total_time:.3f}s")
        print(f"Average Time per Request: {avg_time:.3f}s")
        
        self.results["tests"].append(result)
        return result
    
    async def test_concurrent_requests(self, num_requests: int = 5) -> Dict:
        """Test concurrent requests (no batching)."""
        print(f"\n{'='*80}")
        print("TEST 2: Concurrent Single Requests (Async)")
        print(f"{'='*80}")
        
        def make_request(i):
            payload = {
                "chat_id": f"concurrent_{i}",
                "system_prompt": "You are a helpful assistant.",
                "user_prompt": f"Tell me a short fact about number {i}."
            }
            
            start = time.time()
            response = requests.post(f"{self.base_url}/chat", json=payload)
            duration = time.time() - start
            return duration
        
        start_total = time.time()
        
        # Use ThreadPoolExecutor for concurrent requests
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor(max_workers=num_requests) as executor:
            futures = [loop.run_in_executor(executor, make_request, i) for i in range(num_requests)]
            times = await asyncio.gather(*futures)
        
        total_time = time.time() - start_total
        avg_time = statistics.mean(times)
        
        result = {
            "test_name": "Concurrent Single Requests",
            "num_requests": num_requests,
            "total_time": total_time,
            "avg_time": avg_time,
            "min_time": min(times),
            "max_time": max(times),
            "speedup_vs_sequential": None  # Will be calculated later
        }
        
        print(f"\nTotal Time (Concurrent): {total_time:.3f}s")
        print(f"Average Time per Request: {avg_time:.3f}s")
        print(f"Requests are processed with dynamic batching in background")
        
        self.results["tests"].append(result)
        return result
    
    def test_batch_endpoint(self, batch_sizes: List[int] = [2, 4, 6, 8]) -> Dict:
        """Test batch endpoint with different batch sizes."""
        print(f"\n{'='*80}")
        print("TEST 3: Batch Endpoint Performance")
        print(f"{'='*80}")
        
        batch_results = []
        
        for batch_size in batch_sizes:
            queries = [
                {
                    "chat_id": f"batch_{i}",
                    "system_prompt": "You are a helpful assistant.",
                    "user_prompt": f"Tell me a short fact about number {i}."
                }
                for i in range(batch_size)
            ]
            
            payload = {"queries": queries}
            
            start = time.time()
            response = requests.post(f"{self.base_url}/chat/batched", json=payload)
            duration = time.time() - start
            
            avg_per_query = duration / batch_size
            
            batch_results.append({
                "batch_size": batch_size,
                "total_time": duration,
                "avg_time_per_query": avg_per_query,
                "status_code": response.status_code
            })
            
            print(f"Batch Size {batch_size}: {duration:.3f}s total ({avg_per_query:.3f}s per query)")
        
        result = {
            "test_name": "Batch Endpoint",
            "batch_results": batch_results
        }
        
        self.results["tests"].append(result)
        return result
    
    def test_cache_effectiveness(self, num_repeats: int = 3) -> Dict:
        """Test cache effectiveness with repeated queries."""
        print(f"\n{'='*80}")
        print("TEST 4: Cache Effectiveness")
        print(f"{'='*80}")
        
        payload = {
            "chat_id": "cache_test",
            "system_prompt": "You are a helpful assistant.",
            "user_prompt": "What is the capital of France?"
        }
        
        times = []
        
        for i in range(num_repeats):
            start = time.time()
            response = requests.post(f"{self.base_url}/chat", json=payload)
            duration = time.time() - start
            times.append(duration)
            
            print(f"Request {i+1}: {duration:.3f}s")
        
        # Check health endpoint for cache stats
        health = requests.get(f"{self.base_url}/health").json()
        
        result = {
            "test_name": "Cache Effectiveness",
            "num_repeats": num_repeats,
            "times": times,
            "first_request": times[0],
            "subsequent_avg": statistics.mean(times[1:]) if len(times) > 1 else None,
            "cache_speedup": times[0] / statistics.mean(times[1:]) if len(times) > 1 else None,
            "health_metrics": health.get("performance_metrics", {})
        }
        
        if result["cache_speedup"]:
            print(f"\nCache Speedup: {result['cache_speedup']:.2f}x faster")
        
        self.results["tests"].append(result)
        return result
    
    def get_health_metrics(self) -> Dict:
        """Get current health and performance metrics."""
        print(f"\n{'='*80}")
        print("HEALTH & PERFORMANCE METRICS")
        print(f"{'='*80}")
        
        response = requests.get(f"{self.base_url}/health")
        health_data = response.json()
        
        print(f"\nStatus: {health_data.get('status', 'unknown')}")
        print(f"Model: {health_data.get('model_name', 'unknown')}")
        
        optimizations = health_data.get('optimizations', {})
        print(f"\nOptimizations Enabled:")
        for key, value in optimizations.items():
            print(f"  {key}: {value}")
        
        metrics = health_data.get('performance_metrics', {})
        print(f"\nPerformance Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
        
        return health_data
    
    def generate_report(self, filename: str = "performance_report.json"):
        """Generate comprehensive performance report."""
        # Calculate improvements
        if len(self.results["tests"]) >= 2:
            sequential = self.results["tests"][0]
            concurrent = self.results["tests"][1]
            
            if sequential and concurrent:
                speedup = sequential["total_time"] / concurrent["total_time"]
                concurrent["speedup_vs_sequential"] = speedup
        
        # Save to file
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\n{'='*80}")
        print("PERFORMANCE REPORT SUMMARY")
        print(f"{'='*80}")
        print(f"\nReport saved to: {filename}")
        
        # Print summary
        for test in self.results["tests"]:
            print(f"\n{test['test_name']}:")
            if "total_time" in test:
                print(f"  Total Time: {test['total_time']:.3f}s")
            if "avg_time" in test:
                print(f"  Avg Time: {test['avg_time']:.3f}s")
            if "speedup_vs_sequential" in test and test["speedup_vs_sequential"]:
                print(f"  Speedup: {test['speedup_vs_sequential']:.2f}x")


async def run_all_benchmarks():
    """Run all performance benchmarks."""
    print("\n" + "="*80)
    print("LLM QnA API - PERFORMANCE BENCHMARK SUITE")
    print("="*80)
    print(f"Testing against: {BASE_URL}")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    benchmark = PerformanceBenchmark()
    
    # Test 1: Sequential requests
    benchmark.test_single_requests(num_requests=4)
    
    # Test 2: Concurrent requests
    await benchmark.test_concurrent_requests(num_requests=4)
    
    # Test 3: Batch endpoint
    benchmark.test_batch_endpoint(batch_sizes=[2, 4])
    
    # Test 4: Cache effectiveness
    benchmark.test_cache_effectiveness(num_repeats=3)
    
    # Get health metrics
    benchmark.get_health_metrics()
    
    # Generate report
    benchmark.generate_report("performance_benchmark_report.json")
    
    print(f"\n{'='*80}")
    print("BENCHMARK COMPLETED")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    asyncio.run(run_all_benchmarks())
