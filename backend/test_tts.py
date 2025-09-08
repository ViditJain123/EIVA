#!/usr/bin/env python3
"""
Test script to verify TTS functionality
"""

import requests
import json
import base64

def test_tts_endpoint():
    """Test the TTS endpoint"""
    base_url = "http://localhost:3001"
    
    print("Testing TTS Functionality")
    print("=" * 50)
    
    # Test TTS endpoint
    test_text = "Hello! I'm here to help you with your emotions. How are you feeling today?"
    
    try:
        response = requests.post(
            f"{base_url}/tts",
            json={
                "text": test_text,
                "emotion": "happy"
            },
            headers={'Content-Type': 'application/json'}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ TTS request successful")
            print(f"  Text: {data.get('text', 'N/A')}")
            print(f"  Emotion: {data.get('emotion', 'N/A')}")
            print(f"  Success: {data.get('success', False)}")
            
            if data.get('success') and data.get('audio_base64'):
                print(f"  Audio generated: {len(data['audio_base64'])} characters")
                
                # Save audio file for testing
                audio_data = base64.b64decode(data['audio_base64'])
                with open("test_tts_output.mp3", "wb") as f:
                    f.write(audio_data)
                print(f"  Audio saved as: test_tts_output.mp3")
            else:
                print(f"  Error: {data.get('error', 'Unknown error')}")
        else:
            print(f"✗ TTS request failed: {response.status_code}")
            print(f"  Response: {response.text}")
            
    except Exception as e:
        print(f"✗ Error: {e}")

def test_full_pipeline():
    """Test the full pipeline with TTS"""
    base_url = "http://localhost:3001"
    session_id = "test_tts_session_" + str(int(time.time()))
    
    print(f"\n--- Testing Full Pipeline with TTS ---")
    
    # Create a mock audio file
    with open("test_audio.txt", "w") as f:
        f.write("I'm feeling really happy today!")
    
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
                print(f"✓ Full pipeline successful")
                print(f"  Transcript: {data.get('transcript', 'N/A')}")
                print(f"  Emotion: {data.get('emotion', 'N/A')}")
                print(f"  LLM Response: {data.get('llama_response', {}).get('response', 'N/A')[:100]}...")
                
                # Check TTS data
                tts_data = data.get('tts_audio', {})
                if tts_data.get('success'):
                    print(f"  TTS: Audio generated successfully")
                    print(f"  TTS Audio length: {len(tts_data.get('audio_base64', ''))} characters")
                else:
                    print(f"  TTS: Failed - {tts_data.get('error', 'Unknown error')}")
            else:
                print(f"✗ Full pipeline failed: {response.status_code}")
                
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Clean up
    try:
        import os
        os.remove("test_audio.txt")
    except:
        pass

if __name__ == "__main__":
    import time
    test_tts_endpoint()
    test_full_pipeline()
