import os
import uuid
import logging
import json
from datetime import datetime
from flask import Flask, request, jsonify, make_response
import whisper
from flask_cors import CORS, cross_origin
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
import librosa
import noisereduce as nr
import ollama
from gtts import gTTS
import io
import base64

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
# Enable CORS with specific settings for frontend at port 3000
CORS(app, resources={r"/*": {"origins": "http://localhost:3000", "methods": ["GET", "POST", "OPTIONS"], "allow_headers": "*"}})
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Log application startup
logger.info("Starting Emotion Detector backend application")
logger.info(f"Upload folder: {UPLOAD_FOLDER}")

# Load Whisper model
logger.info("Loading Whisper model...")
model = whisper.load_model("medium")  # You can use 'small', 'medium', 'large' depending on your machine
logger.info("Whisper model loaded successfully")

# Define the custom Attention layer for emotion detection
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1),
                                 initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1),
                                 initializer="zeros")
        super().build(input_shape)

    def call(self, x):
        e = tf.keras.backend.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        a = tf.keras.backend.softmax(e, axis=1)
        output = x * a
        return tf.keras.backend.sum(output, axis=1)

# Load emotion detection model
logger.info("Loading emotion detection model...")
try:
    emotion_model = load_model("emotion_classifier.keras", custom_objects={'Attention': Attention})
    logger.info("Emotion detection model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load emotion detection model: {str(e)}")
    emotion_model = None

# Global conversation context storage
conversation_contexts = {}

def get_llama_response(transcript, emotion, session_id=None):
    """Get three different response types from Llama 3.1 based on emotion and transcript with conversation context"""
    try:
        # Initialize or get conversation context for this session
        if session_id not in conversation_contexts:
            conversation_contexts[session_id] = []
        
        # Add the current user message to context
        conversation_contexts[session_id].append({
            'role': 'user',
            'content': transcript,
            'emotion': emotion
        })
        
        # Create system prompt for the conversation
        system_prompt = """You are a compassionate AI assistant that helps people with their emotions. You maintain context of the conversation and provide supportive, comforting responses based on the user's emotional state. Always respond in the specified JSON format with three different response types and the detected emotion. Make all the responses short and concise. Make sure responses are not more than one or two lines"""
        
        # Build conversation history for context
        conversation_messages = [{'role': 'system', 'content': system_prompt}]
        
        # Add conversation history (last 10 messages to avoid token limits)
        recent_messages = conversation_contexts[session_id][-10:]
        for msg in recent_messages:
            conversation_messages.append({
                'role': msg['role'],
                'content': msg['content']
            })
        
        # Create emotion-specific instructions for three response types
        emotion_instructions = {
            'angry': {
                'neutral': "The user is feeling angry. Provide a neutral, understanding response that acknowledges their feelings without taking sides. Use a calm, professional tone.",
                'distracting': "The user is feeling angry. Provide a distracting response that helps redirect their attention to something positive or engaging. Use a light, engaging tone.",
                'calming': "The user is feeling angry. Provide a calming response that helps them feel heard and supported while encouraging relaxation. Use a gentle, soothing tone."
            },
            'sad': {
                'neutral': "The user is feeling sad. Provide a neutral, empathetic response that acknowledges their feelings without being overly emotional. Use a warm, understanding tone.",
                'distracting': "The user is feeling sad. Provide a distracting response that helps lift their spirits with something light or interesting. Use a gentle, uplifting tone.",
                'encouraging': "The user is feeling sad. Provide an encouraging response that offers hope and support. Use a caring, optimistic tone."
            },
            'happy': {
                'neutral': "The user is feeling happy. Provide a neutral response that acknowledges their joy without being overly enthusiastic. Use a warm, friendly tone.",
                'celebratory': "The user is feeling happy. Provide a celebratory response that matches their enthusiasm and celebrates their joy. Use an upbeat, excited tone.",
                'motivational': "The user is feeling happy. Provide a motivational response that builds on their positive energy and encourages them to keep going. Use an inspiring, energetic tone."
            },
            'unknown': {
                'neutral': "Provide a neutral, kind response. Use a warm, friendly tone.",
                'supportive': "Provide a supportive response that shows care and understanding. Use a gentle, caring tone.",
                'engaging': "Provide an engaging response that encourages further conversation. Use a friendly, conversational tone."
            }
        }
        
        # Get instructions for the detected emotion
        emotion_inst = emotion_instructions.get(emotion, emotion_instructions['unknown'])
        
        # Generate three different responses
        responses = {}
        for response_type, instruction in emotion_inst.items():
            conversation_messages_copy = conversation_messages.copy()
            conversation_messages_copy.append({
                'role': 'user',
                'content': f"{instruction}\n\nPlease respond in the following JSON format:\n{{\n    \"response\": \"your {response_type} response here\",\n    \"emotion_stt\": \"{emotion}\",\n    \"response_type\": \"{response_type}\"\n}}\n\nMake sure your response is {response_type} and appropriate for someone feeling {emotion}."
            })
            
            try:
                response = ollama.chat(
                    model='llama3.1:latest',
                    messages=conversation_messages_copy
                )
                
                llama_response = response['message']['content']
                logger.info(f"Received {response_type} response from Llama 3.1: {llama_response}")
                
                # Try to parse JSON response
                try:
                    # Extract JSON from response if it's wrapped in markdown
                    if '```json' in llama_response:
                        json_start = llama_response.find('```json') + 7
                        json_end = llama_response.find('```', json_start)
                        json_str = llama_response[json_start:json_end].strip()
                    else:
                        # Try to find JSON in the response
                        json_start = llama_response.find('{')
                        json_end = llama_response.rfind('}') + 1
                        json_str = llama_response[json_start:json_end]
                    
                    parsed_response = json.loads(json_str)
                    responses[response_type] = parsed_response
                    
                except json.JSONDecodeError:
                    # If JSON parsing fails, create a structured response manually
                    logger.warning(f"Failed to parse JSON response for {response_type}, creating manual structure")
                    responses[response_type] = {
                        "response": llama_response.strip(),
                        "emotion_stt": emotion,
                        "response_type": response_type
                    }
                    
            except Exception as e:
                logger.error(f"Error getting {response_type} response: {str(e)}")
                # Fallback response
                responses[response_type] = {
                    "response": f"I understand you're feeling {emotion}. I'm here to listen and support you.",
                    "emotion_stt": emotion,
                    "response_type": response_type
                }
        
        # Add the first response to conversation context (for continuity)
        first_response = list(responses.values())[0]
        conversation_contexts[session_id].append({
            'role': 'assistant',
            'content': first_response['response'],
            'emotion': first_response['emotion_stt']
        })
        
        return responses
            
    except Exception as e:
        logger.error(f"Error getting Llama responses: {str(e)}")
        # Fallback responses
        fallback_responses = {
            'neutral': {
                "response": f"I understand you're feeling {emotion}. I'm here to listen and support you.",
                "emotion_stt": emotion,
                "response_type": "neutral"
            },
            'supportive': {
                "response": f"I can see you're going through a tough time with {emotion} feelings. You're not alone in this.",
                "emotion_stt": emotion,
                "response_type": "supportive"
            },
            'encouraging': {
                "response": f"Even though you're feeling {emotion}, remember that these feelings are temporary and you have the strength to get through this.",
                "emotion_stt": emotion,
                "response_type": "encouraging"
            }
        }
        
        # Add assistant response to conversation context
        if session_id in conversation_contexts:
            conversation_contexts[session_id].append({
                'role': 'assistant',
                'content': fallback_responses['neutral']['response'],
                'emotion': fallback_responses['neutral']['emotion_stt']
            })
        
        return fallback_responses

def clear_conversation_context(session_id):
    """Clear conversation context for a specific session"""
    if session_id in conversation_contexts:
        del conversation_contexts[session_id]
        logger.info(f"Cleared conversation context for session: {session_id}")
    return True

def text_to_speech(text, emotion="neutral"):
    """Convert text to speech with emotion-appropriate voice settings"""
    try:
        logger.info(f"Generating speech for text: {text[:50]}...")
        
        # Create TTS object with appropriate settings based on emotion
        tts = gTTS(text=text, lang='en', slow=False)
        
        # Generate audio in memory
        audio_buffer = io.BytesIO()
        tts.write_to_fp(audio_buffer)
        audio_buffer.seek(0)
        
        # Convert to base64 for sending to frontend
        audio_base64 = base64.b64encode(audio_buffer.read()).decode('utf-8')
        
        logger.info(f"Speech generation completed successfully")
        return {
            "success": True,
            "audio_base64": audio_base64,
            "text": text,
            "emotion": emotion
        }
        
    except Exception as e:
        logger.error(f"Error generating speech: {str(e)}")
        return {
            "success": False,
            "error": str(e),
            "text": text,
            "emotion": emotion
        }

def extract_features(file_path, max_len=174):
    """Extract audio features for emotion detection"""
    try:
        y, sr = librosa.load(file_path, sr=22050)
        y = nr.reduce_noise(y=y, sr=sr)
        
        # MFCCs
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        
        # Chroma
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        
        # Spectral Contrast
        spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

        # Pad all features to the same length
        def pad_feat(feat):
            if feat.shape[1] < max_len:
                pad_width = max_len - feat.shape[1]
                return np.pad(feat, pad_width=((0, 0), (0, pad_width)), mode='constant')
            else:
                return feat[:, :max_len]
        
        mfcc = pad_feat(mfcc)
        delta = pad_feat(delta)
        delta2 = pad_feat(delta2)
        chroma = pad_feat(chroma)
        spec_contrast = pad_feat(spec_contrast)
        
        # Stack all features vertically (feature_dim x time), then transpose
        combined = np.vstack([mfcc, delta, delta2, chroma, spec_contrast])
        return combined.T  # shape: (timesteps, features)
    except Exception as e:
        logger.error(f"Error extracting features: {str(e)}")
        return None

def predict_emotion(audio_path):
    """Predict emotion from audio file"""
    if emotion_model is None:
        return "unknown"
    
    try:
        features = extract_features(audio_path)
        if features is None:
            return "unknown"
            
        features = np.expand_dims(features, axis=0)
        prediction = emotion_model.predict(features)
        emotion_index = np.argmax(prediction)
        
        emotion_labels = ['angry', 'happy', 'sad']
        return emotion_labels[emotion_index]
    except Exception as e:
        logger.error(f"Error predicting emotion: {str(e)}")
        return "unknown"

@app.route('/transcribe', methods=['POST', 'OPTIONS'])
@cross_origin()
def transcribe():
    try:
        logger.info("Received transcribe request")
        logger.info(f"Request files: {list(request.files.keys())}")
        
        if 'file' not in request.files:
            logger.error("No file part in the request")
            return jsonify({'error': 'No file part in the request'}), 400

        file = request.files['file']
        logger.info(f"File received: {file.filename}")

        if file.filename == '':
            logger.error("No selected file")
            return jsonify({'error': 'No selected file'}), 400

        ext = os.path.splitext(file.filename)[1]
        logger.info(f"File extension: {ext}")
        
        if ext.lower() not in ['.mp4', '.mp3', '.m4a', '.wav', '.webm']:
            logger.error(f"Unsupported file type: {ext}")
            return jsonify({'error': f'Unsupported file type: {ext}'}), 400

        # Save file locally
        filename = f"{uuid.uuid4()}{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # Transcribe using Whisper
        logger.info(f"Transcribing file: {filename}...")
        result = model.transcribe(filepath)
        logger.info(f"Transcription completed for file: {filename}")

        # Predict emotion
        logger.info(f"Predicting emotion for file: {filename}...")
        emotion = predict_emotion(filepath)
        logger.info(f"Emotion prediction completed for file: {filename}, emotion: {emotion}")

        # Get session ID from request headers or generate one
        session_id = request.headers.get('X-Session-ID', 'default_session')
        
        # Get Llama responses (three different types)
        logger.info(f"Getting Llama responses for file: {filename} with session: {session_id}...")
        llama_responses = get_llama_response(result['text'], emotion, session_id)
        logger.info(f"Llama responses completed for file: {filename}")

        # Generate speech for all three LLM responses
        logger.info(f"Generating speech for all LLM responses...")
        tts_results = {}
        for response_type, response_data in llama_responses.items():
            tts_result = text_to_speech(response_data['response'], emotion)
            tts_results[response_type] = tts_result
        logger.info(f"Speech generation completed for file: {filename}")

        response = jsonify({
            'transcript': result['text'],
            'emotion': emotion,
            'llama_responses': llama_responses,
            'tts_audio': tts_results,
            'filename': filename,
            'session_id': session_id
        })
        
        return response
    
    except Exception as e:
        logger.error(f"Error processing transcription: {str(e)}")
        return jsonify({'error': f'Error processing transcription: {str(e)}'}), 500

@app.route('/clear-context', methods=['POST', 'OPTIONS'])
@cross_origin()
def clear_context():
    """Clear conversation context for a session"""
    try:
        session_id = request.headers.get('X-Session-ID', 'default_session')
        logger.info(f"Clearing context for session: {session_id}")
        
        success = clear_conversation_context(session_id)
        
        return jsonify({
            'success': success,
            'message': f'Context cleared for session: {session_id}',
            'session_id': session_id
        })
        
    except Exception as e:
        logger.error(f"Error clearing context: {str(e)}")
        return jsonify({'error': f'Error clearing context: {str(e)}'}), 500

@app.route('/tts', methods=['POST', 'OPTIONS'])
@cross_origin()
def generate_speech():
    """Generate speech from text"""
    try:
        data = request.get_json()
        text = data.get('text', '')
        emotion = data.get('emotion', 'neutral')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        logger.info(f"Generating speech for text: {text[:50]}...")
        tts_result = text_to_speech(text, emotion)
        
        return jsonify(tts_result)
        
    except Exception as e:
        logger.error(f"Error generating speech: {str(e)}")
        return jsonify({'error': f'Error generating speech: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=3001)