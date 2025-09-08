# Llama 3.1 Integration for Emotion Detection

This document describes the Llama 3.1 integration that provides comforting responses based on detected emotions, with text-to-speech capabilities.

## Overview

The system now includes a Llama 3.1 layer that:
1. Receives the transcript and detected emotion from the audio
2. Generates a comforting response appropriate for the detected emotion
3. Converts the response to speech using Google Text-to-Speech (gTTS)
4. Returns a structured JSON response with the comforting message, emotion, and audio

## Setup

### Prerequisites
- Ollama installed and running
- Llama 3.1 model pulled
- Internet connection (for gTTS)

### Installation

1. Install the required Python dependencies:
```bash
pip install -r requirements.txt
```

2. Pull the Llama 3.1 model:
```bash
ollama pull llama3.1:latest
```

3. Test the integration:
```bash
python test_ollama.py
```

4. Test TTS functionality:
```bash
python test_tts.py
```

## API Response Format

The `/transcribe` endpoint now returns:

```json
{
    "transcript": "User's spoken text",
    "emotion": "detected_emotion",
    "llama_response": {
        "response": "Comforting response from Llama 3.1",
        "emotion_stt": "detected_emotion"
    },
    "tts_audio": {
        "success": true,
        "audio_base64": "base64_encoded_audio_data",
        "text": "Text that was converted to speech",
        "emotion": "detected_emotion"
    },
    "filename": "uploaded_file_name",
    "session_id": "session_identifier"
}
```

## New TTS Endpoint

### `/tts` (POST)
Generate speech from text with optional emotion context.

**Request:**
```json
{
    "text": "Text to convert to speech",
    "emotion": "emotion_context"
}
```

**Response:**
```json
{
    "success": true,
    "audio_base64": "base64_encoded_audio_data",
    "text": "Original text",
    "emotion": "emotion_context"
}
```

## Emotion-Specific Responses

The system provides different types of comforting responses based on the detected emotion:

- **Angry**: Calming and understanding responses that acknowledge feelings
- **Sad**: Warm, empathetic responses offering comfort and hope
- **Happy**: Enthusiastic and positive responses celebrating joy
- **Unknown**: Kind and supportive responses with a warm tone

## Text-to-Speech Features

- **Automatic Speech Generation**: Every LLM response is automatically converted to speech
- **Audio Playback**: Frontend includes play buttons for assistant messages
- **Auto-play**: Responses are automatically played when received
- **Manual Playback**: Users can replay messages by clicking the speaker icon
- **Base64 Encoding**: Audio is sent as base64 data for easy frontend integration

## Error Handling

- If Llama 3.1 is unavailable, the system provides a fallback response
- If TTS fails, the system continues without audio (text-only response)
- If JSON parsing fails, the raw response is wrapped in the expected structure
- All errors are logged for debugging

## Testing

Run the test scripts to verify the integration:

```bash
cd backend
python test_ollama.py    # Test Llama integration
python test_tts.py       # Test TTS functionality
python test_context.py   # Test conversation context
```

## Troubleshooting

### Common Issues

1. **Ollama not running**: Start Ollama with `ollama serve`
2. **Model not found**: Pull the model with `ollama pull llama3.1:latest`
3. **TTS not working**: Check internet connection (gTTS requires online access)
4. **Connection errors**: Check if Ollama is accessible at the default port

### Logs

Check the `app.log` file for detailed error messages and debugging information.
