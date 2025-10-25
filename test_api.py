#!/usr/bin/env python3
"""
Test script for LLM QnA API Server
Run this script to test the API endpoints after starting the server
"""

import requests
import json
import time
from typing import Dict, Any


class APITester:
    """Test client for the LLM QnA API Server."""
    
    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def test_root_endpoint(self) -> bool:
        """Test the root endpoint."""
        print("🧪 Testing root endpoint...")
        try:
            response = self.session.get(f"{self.base_url}/")
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Root endpoint working: {data['message']}")
                return True
            else:
                print(f"❌ Root endpoint failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Root endpoint error: {str(e)}")
            return False
    
    def test_health_endpoint(self) -> bool:
        """Test the health check endpoint."""
        print("🧪 Testing health endpoint...")
        try:
            response = self.session.get(f"{self.base_url}/health")
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Health check passed: {data['status']}")
                print(f"   Model: {data.get('model_name', 'Unknown')}")
                return True
            else:
                print(f"❌ Health check failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Health check error: {str(e)}")
            return False
    
    def test_single_chat(self) -> bool:
        """Test single chat endpoint."""
        print("🧪 Testing single chat endpoint...")
        try:
            payload = {
                "chat_id": "test_single_1",
                "system_prompt": "You are a helpful AI assistant.",
                "user_prompt": "What is artificial intelligence?",
                "max_new_tokens": 50,
                "temperature": 0.7
            }
            
            response = self.session.post(
                f"{self.base_url}/chat",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Single chat working")
                print(f"   Chat ID: {data['chat_id']}")
                print(f"   Response: {data['response'][:100]}...")
                return True
            else:
                print(f"❌ Single chat failed: {response.status_code}")
                print(f"   Error: {response.text}")
                return False
        except Exception as e:
            print(f"❌ Single chat error: {str(e)}")
            return False
    
    def test_batch_chat(self) -> bool:
        """Test batch chat endpoint."""
        print("🧪 Testing batch chat endpoint...")
        try:
            payload = {
                "queries": [
                    {
                        "chat_id": "batch_1",
                        "system_prompt": "You are a coding assistant.",
                        "user_prompt": "Explain Python decorators briefly."
                    },
                    {
                        "chat_id": "batch_2",
                        "system_prompt": "You are a math tutor.",
                        "user_prompt": "What is the Pythagorean theorem?"
                    }
                ]
            }
            
            response = self.session.post(
                f"{self.base_url}/chat/batched",
                json=payload,
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Batch chat working")
                print(f"   Total queries: {data['total_queries']}")
                for i, resp in enumerate(data['responses']):
                    print(f"   Response {i+1} ({resp['chat_id']}): {resp['response'][:50]}...")
                return True
            else:
                print(f"❌ Batch chat failed: {response.status_code}")
                print(f"   Error: {response.text}")
                return False
        except Exception as e:
            print(f"❌ Batch chat error: {str(e)}")
            return False
    
    def test_stats_endpoint(self) -> bool:
        """Test stats endpoint."""
        print("🧪 Testing stats endpoint...")
        try:
            response = self.session.get(f"{self.base_url}/stats")
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Stats endpoint working")
                print(f"   CPU: {data.get('cpu_percent', 'N/A')}%")
                print(f"   Memory: {data.get('memory_percent', 'N/A')}%")
                return True
            else:
                print(f"❌ Stats endpoint failed: {response.status_code}")
                return False
        except Exception as e:
            print(f"❌ Stats endpoint error: {str(e)}")
            return False
    
    def run_all_tests(self) -> Dict[str, bool]:
        """Run all tests and return results."""
        print("🚀 Starting API tests...\n")
        
        results = {}
        
        # Test endpoints in order
        results['root'] = self.test_root_endpoint()
        print()
        
        results['health'] = self.test_health_endpoint()
        print()
        
        results['single_chat'] = self.test_single_chat()
        print()
        
        results['batch_chat'] = self.test_batch_chat()
        print()
        
        results['stats'] = self.test_stats_endpoint()
        print()
        
        # Summary
        passed = sum(results.values())
        total = len(results)
        
        print("📊 Test Summary:")
        print(f"   Passed: {passed}/{total}")
        print(f"   Failed: {total - passed}/{total}")
        
        if passed == total:
            print("🎉 All tests passed!")
        else:
            print("⚠️  Some tests failed. Check the server logs.")
        
        return results


def main():
    """Main function to run the tests."""
    print("🧠 LLM QnA API Server - Test Suite")
    print("=" * 50)
    
    # Check if server is running
    tester = APITester()
    
    try:
        # Quick connectivity test
        response = requests.get("http://127.0.0.1:8000/", timeout=5)
        if response.status_code != 200:
            print("❌ Server is not responding. Please start the server first:")
            print("   cd api_server && uvicorn main:app --reload")
            return
    except requests.exceptions.RequestException:
        print("❌ Cannot connect to server. Please start the server first:")
        print("   cd api_server && uvicorn main:app --reload")
        return
    
    # Run all tests
    results = tester.run_all_tests()
    
    # Exit with appropriate code
    if all(results.values()):
        exit(0)
    else:
        exit(1)


if __name__ == "__main__":
    main()
