#!/usr/bin/env python3
"""
Log Parser Utility for LLM QnA API Load Testing Results
Parses JSONL logs and generates summary reports
"""

import json
import csv
import argparse
import os
from datetime import datetime
from statistics import mean, median, stdev
from typing import List, Dict, Any
import pandas as pd


class LogParser:
    """Parser for load testing JSONL logs."""
    
    def __init__(self, log_file: str):
        self.log_file = log_file
        self.data: List[Dict[str, Any]] = []
        self.load_data()
    
    def load_data(self):
        """Load data from JSONL file."""
        if not os.path.exists(self.log_file):
            raise FileNotFoundError(f"Log file not found: {self.log_file}")
        
        with open(self.log_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    self.data.append(data)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")
                    continue
    
    def generate_summary(self) -> Dict[str, Any]:
        """Generate summary statistics."""
        if not self.data:
            return {"error": "No data available"}
        
        df = pd.DataFrame(self.data)
        
        # Basic metrics
        total_requests = len(df)
        successful_requests = len(df[df['status'] == 200])
        failed_requests = total_requests - successful_requests
        error_rate = (failed_requests / total_requests * 100) if total_requests > 0 else 0
        
        # Time metrics
        if 'timestamp' in df.columns:
            df['datetime'] = pd.to_datetime(df['timestamp'])
            time_range = df['datetime'].max() - df['datetime'].min()
            total_seconds = time_range.total_seconds()
            rps = total_requests / total_seconds if total_seconds > 0 else 0
        else:
            rps = 0
        
        # Latency metrics
        successful_df = df[df['status'] == 200]
        if not successful_df.empty and 'latency_ms' in successful_df.columns:
            latencies = successful_df['latency_ms'].tolist()
            avg_latency = mean(latencies)
            median_latency = median(latencies)
            p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]
            p99_latency = sorted(latencies)[int(len(latencies) * 0.99)]
            std_latency = stdev(latencies) if len(latencies) > 1 else 0
            min_latency = min(latencies)
            max_latency = max(latencies)
        else:
            avg_latency = median_latency = p95_latency = p99_latency = std_latency = min_latency = max_latency = 0
        
        # Endpoint breakdown
        endpoint_stats = {}
        if 'endpoint' in df.columns:
            for endpoint in df['endpoint'].unique():
                endpoint_df = df[df['endpoint'] == endpoint]
                endpoint_successful = len(endpoint_df[endpoint_df['status'] == 200])
                endpoint_total = len(endpoint_df)
                
                endpoint_stats[endpoint] = {
                    'total_requests': endpoint_total,
                    'successful_requests': endpoint_successful,
                    'error_rate': ((endpoint_total - endpoint_successful) / endpoint_total * 100) if endpoint_total > 0 else 0,
                    'avg_latency': endpoint_df[endpoint_df['status'] == 200]['latency_ms'].mean() if 'latency_ms' in endpoint_df.columns else 0
                }
        
        return {
            'summary': {
                'total_requests': total_requests,
                'successful_requests': successful_requests,
                'failed_requests': failed_requests,
                'error_rate': error_rate,
                'rps': rps,
                'test_duration_seconds': total_seconds if 'timestamp' in df.columns else 0
            },
            'latency': {
                'average': avg_latency,
                'median': median_latency,
                'p95': p95_latency,
                'p99': p99_latency,
                'std_dev': std_latency,
                'min': min_latency,
                'max': max_latency
            },
            'endpoints': endpoint_stats
        }
    
    def save_csv_summary(self, output_file: str):
        """Save summary to CSV file."""
        summary = self.generate_summary()
        
        with open(output_file, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            
            # Write summary section
            writer.writerow(['Metric', 'Value'])
            writer.writerow(['Total Requests', summary['summary']['total_requests']])
            writer.writerow(['Successful Requests', summary['summary']['successful_requests']])
            writer.writerow(['Failed Requests', summary['summary']['failed_requests']])
            writer.writerow(['Error Rate (%)', f"{summary['summary']['error_rate']:.2f}"])
            writer.writerow(['RPS', f"{summary['summary']['rps']:.2f}"])
            writer.writerow(['Test Duration (s)', f"{summary['summary']['test_duration_seconds']:.2f}"])
            
            writer.writerow([])  # Empty row
            
            # Write latency section
            writer.writerow(['Latency Metric', 'Value (ms)'])
            writer.writerow(['Average', f"{summary['latency']['average']:.2f}"])
            writer.writerow(['Median', f"{summary['latency']['median']:.2f}"])
            writer.writerow(['P95', f"{summary['latency']['p95']:.2f}"])
            writer.writerow(['P99', f"{summary['latency']['p99']:.2f}"])
            writer.writerow(['Std Dev', f"{summary['latency']['std_dev']:.2f}"])
            writer.writerow(['Min', f"{summary['latency']['min']:.2f}"])
            writer.writerow(['Max', f"{summary['latency']['max']:.2f}"])
            
            writer.writerow([])  # Empty row
            
            # Write endpoint section
            writer.writerow(['Endpoint', 'Total Requests', 'Successful', 'Error Rate (%)', 'Avg Latency (ms)'])
            for endpoint, stats in summary['endpoints'].items():
                writer.writerow([
                    endpoint,
                    stats['total_requests'],
                    stats['successful_requests'],
                    f"{stats['error_rate']:.2f}",
                    f"{stats['avg_latency']:.2f}"
                ])
    
    def print_summary(self):
        """Print summary to console."""
        summary = self.generate_summary()
        
        print("📊 Load Testing Summary")
        print("=" * 50)
        
        # Basic metrics
        print(f"Total Requests: {summary['summary']['total_requests']:,}")
        print(f"Successful Requests: {summary['summary']['successful_requests']:,}")
        print(f"Failed Requests: {summary['summary']['failed_requests']:,}")
        print(f"Error Rate: {summary['summary']['error_rate']:.2f}%")
        print(f"RPS: {summary['summary']['rps']:.2f}")
        print(f"Test Duration: {summary['summary']['test_duration_seconds']:.2f}s")
        print()
        
        # Latency metrics
        print("Latency Metrics (ms):")
        print(f"  Average: {summary['latency']['average']:.2f}")
        print(f"  Median: {summary['latency']['median']:.2f}")
        print(f"  95th Percentile: {summary['latency']['p95']:.2f}")
        print(f"  99th Percentile: {summary['latency']['p99']:.2f}")
        print(f"  Standard Deviation: {summary['latency']['std_dev']:.2f}")
        print(f"  Range: {summary['latency']['min']:.2f} - {summary['latency']['max']:.2f}")
        print()
        
        # Endpoint breakdown
        if summary['endpoints']:
            print("Endpoint Breakdown:")
            for endpoint, stats in summary['endpoints'].items():
                print(f"  {endpoint}:")
                print(f"    Requests: {stats['total_requests']}")
                print(f"    Success Rate: {100 - stats['error_rate']:.1f}%")
                print(f"    Avg Latency: {stats['avg_latency']:.2f}ms")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Parse LLM QnA API load testing logs')
    parser.add_argument('log_file', help='Path to JSONL log file')
    parser.add_argument('--output', '-o', help='Output CSV file path')
    parser.add_argument('--quiet', '-q', action='store_true', help='Suppress console output')
    
    args = parser.parse_args()
    
    try:
        parser = LogParser(args.log_file)
        
        if not args.quiet:
            parser.print_summary()
        
        if args.output:
            parser.save_csv_summary(args.output)
            print(f"\n📁 Summary saved to: {args.output}")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
