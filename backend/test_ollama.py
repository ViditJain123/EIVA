#!/usr/bin/env python3
"""
Test script to verify Ollama and Llama 3.1 integration
"""

import ollama
import json

def test_ollama_connection():
    """Test if Ollama is running and Llama 3.1 is available"""
    try:
        # Test basic connection
        print("Testing Ollama connection...")
        models = ollama.list()
        print(f"Available models: {models}")
        
        # Check if llama3.1:latest is available
        model_names = [model.get('model', '') for model in models.get('models', [])]
        print(f"Model names: {model_names}")
        
        llama_available = any('llama3.1' in name for name in model_names)
        
        if not llama_available:
            print("Warning: llama3.1:latest not found in available models")
            print("You may need to pull it using: ollama pull llama3.1:latest")
            return False
        
        print("✓ Llama 3.1 is available")
        
        # Test a simple response
        print("\nTesting Llama 3.1 response...")
        test_prompt = """
        The user is feeling happy and said: "I got a promotion today!"
        
        Please respond in the following JSON format:
        {
            "response": "your comforting response here",
            "emotion_stt": "happy"
        }
        
        Make sure your response is comforting and appropriate for someone feeling happy.
        """
        
        response = ollama.chat(
            model='llama3.1:latest',
            messages=[
                {
                    'role': 'user',
                    'content': test_prompt
                }
            ]
        )
        
        print(f"✓ Llama 3.1 response received: {response['message']['content'][:100]}...")
        
        # Try to parse the response
        try:
            content = response['message']['content']
            if '```json' in content:
                json_start = content.find('```json') + 7
                json_end = content.find('```', json_start)
                json_str = content[json_start:json_end].strip()
            else:
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                json_str = content[json_start:json_end]
            
            parsed = json.loads(json_str)
            print(f"✓ JSON parsing successful: {parsed}")
            return True
            
        except json.JSONDecodeError as e:
            print(f"⚠ JSON parsing failed: {e}")
            print(f"Raw response: {content}")
            return False
            
    except Exception as e:
        print(f"✗ Error testing Ollama: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("Testing Ollama and Llama 3.1 Integration")
    print("=" * 50)
    
    success = test_ollama_connection()
    
    if success:
        print("\n✓ All tests passed! Ollama integration is working.")
    else:
        print("\n✗ Some tests failed. Please check your Ollama installation.")
        print("\nTo install Llama 3.1, run:")
        print("ollama pull llama3.1:latest")
