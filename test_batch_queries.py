"""
Test script for /chat/batched endpoint with specific queries
"""
import requests
import json
import time
from datetime import datetime

# API endpoint
BASE_URL = "http://127.0.0.1:8000"
BATCH_ENDPOINT = f"{BASE_URL}/chat/batched"

# Test queries as provided
test_payload = {
    "queries": [
        {
            "chat_id": "001",
            "system_prompt": "You are a math assistant.",
            "user_prompt": "Compute the factorial of 50."
        },
        {
            "chat_id": "002",
            "system_prompt": "You are a code explainer.",
            "user_prompt": "Explain how quicksort works in detail."
        },
        {
            "chat_id": "003",
            "system_prompt": "You are a poet.",
            "user_prompt": "Write a 10-line poem about time and memory."
        },
        {
            "chat_id": "004",
            "system_prompt": "You are a slow thinker.",
            "user_prompt": "Simulate thinking for 5 seconds, then reply with 'Done'."
        }
    ]
}

def test_batch_endpoint():
    """Test the batch endpoint and display results."""
    print("=" * 80)
    print("TESTING /chat/batched ENDPOINT")
    print("=" * 80)
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nSending batch request with {len(test_payload['queries'])} queries...")
    print("-" * 80)
    
    # Display queries being sent
    print("\n📤 QUERIES BEING SENT:\n")
    for i, query in enumerate(test_payload['queries'], 1):
        print(f"Query {i} (chat_id: {query['chat_id']}):")
        print(f"  System Prompt: {query['system_prompt']}")
        print(f"  User Prompt: {query['user_prompt']}")
        print()
    
    print("-" * 80)
    
    # Measure response time
    start_time = time.time()
    
    try:
        # Send POST request
        response = requests.post(
            BATCH_ENDPOINT,
            json=test_payload,
            headers={"Content-Type": "application/json"},
            timeout=120  # 2 minute timeout for batch processing
        )
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"\n✅ Response Status Code: {response.status_code}")
        print(f"⏱️  Total Processing Time: {elapsed_time:.2f} seconds")
        print("-" * 80)
        
        if response.status_code == 200:
            result = response.json()
            
            # Display batch metadata
            print(f"\n📊 BATCH RESPONSE METADATA:")
            print(f"  Total Queries Processed: {result.get('total_queries', 'N/A')}")
            print(f"  Response Timestamp: {result.get('timestamp', 'N/A')}")
            print("-" * 80)
            
            # Display individual responses
            print(f"\n📥 INDIVIDUAL RESPONSES:\n")
            responses = result.get('responses', [])
            
            for i, response_data in enumerate(responses, 1):
                chat_id = response_data.get('chat_id', 'N/A')
                response_text = response_data.get('response', 'N/A')
                timestamp = response_data.get('timestamp', 'N/A')
                
                print(f"{'=' * 80}")
                print(f"RESPONSE {i} (chat_id: {chat_id})")
                print(f"{'=' * 80}")
                print(f"Timestamp: {timestamp}")
                print(f"\nResponse Text:")
                print(response_text)
                print()
            
            print("=" * 80)
            print("✅ BATCH TEST COMPLETED SUCCESSFULLY")
            print("=" * 80)
            
            # Save results to file
            output_file = "batch_test_results.json"
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\n💾 Full results saved to: {output_file}")
            
        else:
            print(f"\n❌ ERROR: Received status code {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ ERROR: Could not connect to the API server")
        print(f"Please ensure the server is running at {BASE_URL}")
        
    except requests.exceptions.Timeout:
        print("\n❌ ERROR: Request timed out")
        print("The batch processing took longer than expected")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")

if __name__ == "__main__":
    test_batch_endpoint()
