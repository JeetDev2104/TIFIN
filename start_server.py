#!/usr/bin/env python3
"""
Startup script for LLM QnA API Server
This script helps you start the server with proper configuration
"""

import subprocess
import sys
import os
from pathlib import Path


def check_dependencies():
    """Check if required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    try:
        import fastapi
        import uvicorn
        import transformers
        import torch
        import pydantic
        print("✅ All dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install dependencies:")
        print("   cd hosting && pip install -r requirements.txt")
        return False


def start_server():
    """Start the FastAPI server."""
    print("🚀 Starting LLM QnA API Server...")
    
    # Change to api_server directory
    api_server_dir = Path(__file__).parent / "api_server"
    os.chdir(api_server_dir)
    
    # Start uvicorn server
    try:
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "main:app", 
            "--reload", 
            "--host", "127.0.0.1", 
            "--port", "8000",
            "--log-level", "info"
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to start server: {e}")
        return False
    except KeyboardInterrupt:
        print("\n🛑 Server stopped by user")
        return True


def main():
    """Main function."""
    print("🧠 LLM QnA API Server - Startup Script")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    print("\n📋 Server Configuration:")
    print("   Host: 127.0.0.1")
    print("   Port: 8000")
    print("   Auto-reload: Enabled")
    print("   Documentation: http://127.0.0.1:8000/docs")
    print("\n⚠️  Note: First run will download the model (~500MB)")
    print("   This may take a few minutes...")
    
    input("\nPress Enter to start the server...")
    
    # Start server
    start_server()


if __name__ == "__main__":
    main()
