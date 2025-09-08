#!/usr/bin/env python3
"""
Test script to verify conversation context functionality
"""

import requests
import json
import time

def test_conversation_context():
    """Test conversation context retention"""
    base_url = "http://localhost:3001"
    session_id = "test_session_" + str(int(time.time()))
    
    print("Testing Conversation Context Functionality")
    print("=" * 50)
    
    # Test messages with context
    test_messages = [
        {
            "message": "I'm feeling really sad today",
            "expected_emotion": "sad"
        },
        {
            "message": "Actually, I just got some good news",
            "expected_emotion": "happy"
        },
        {
            "message": "But I'm still worried about the future",
            "expected_emotion": "sad"
        }
    ]
    
    for i, test_msg in enumerate(test_messages, 1):
        print(f"\n--- Message {i}: {test_msg['message']} ---")
        
        # Create a mock audio file (we'll just send a text file for testing)
        with open("test_audio.txt", "w") as f:
            f.write(test_msg["message"])
        
        # Send request to transcribe endpoint
        try:
            with open("test_audio.txt", "rb") as f:
                files = {'file': ('test.wav', f, 'audio/wav')}
                headers = {'X-Session-ID': session_id}
                
                response = requests.post(
                    f"{base_url}/transcribe",
                    files=files,
                    headers=headers
                )
                
                if response.status_code == 200:
                    data = response.json()
                    print(f"✓ Request successful")
                    print(f"  Transcript: {data.get('transcript', 'N/A')}")
                    print(f"  Detected Emotion: {data.get('emotion', 'N/A')}")
                    print(f"  LLM Response: {data.get('llama_response', {}).get('response', 'N/A')[:100]}...")
                else:
                    print(f"✗ Request failed: {response.status_code}")
                    print(f"  Response: {response.text}")
                    
        except Exception as e:
            print(f"✗ Error: {e}")
        
        time.sleep(1)  # Small delay between requests
    
    # Test context clearing
    print(f"\n--- Testing Context Clearing ---")
    try:
        response = requests.post(
            f"{base_url}/clear-context",
            headers={'X-Session-ID': session_id}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Context cleared successfully: {data.get('message', 'N/A')}")
        else:
            print(f"✗ Context clearing failed: {response.status_code}")
            
    except Exception as e:
        print(f"✗ Error clearing context: {e}")
    
    # Clean up
    try:
        import os
        os.remove("test_audio.txt")
    except:
        pass

if __name__ == "__main__":
    test_conversation_context()
