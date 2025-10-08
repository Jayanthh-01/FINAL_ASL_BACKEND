# web_wrapper.py - For Conda Environment
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import json
import logging
import cv2
import numpy as np
import base64
from PIL import Image
import io
import asyncio
import threading
import queue
from typing import Dict
import sys
import mediapipe as mp
from autocorrect import Speller

# Import your existing modules
try:
    from scripts.utils import load_model, save_gif
    from scripts.gloss.my_functions import *
    from scripts.gloss.landmarks_extraction import load_json_file
    from scripts.gloss.backbone import TFLiteModel, get_model
    from config.config import (
        model_letter_path, model_number_path, index_map, gloss_models_path,
        min_tracking_confidence, min_detection_confidence, MAX_HANDS, 
        YELLOW, FONT, BLACK, help_text,
    )
    print("✅ Successfully imported your modules!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("❌ Make sure you're in the right directory and conda environment is activated")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="ASL Integration Bridge - Conda", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Initialize exactly like cv2main.py
mp_holistic = mp.solutions.holistic
mp_hands = mp.solutions.hands
spell = Speller(lang="en")

# Load models (exact same as cv2main.py)
try:
    logger.info("🔄 Loading models...")
    letter_model = load_model(model_letter_path)
    number_model = load_model(model_number_path)
    
    s2p_map = {k.lower(): v for k, v in load_json_file(index_map).items()}
    p2s_map = {v: k for k, v in load_json_file(index_map).items()}
    encoder = lambda x: s2p_map.get(x.lower())
    decoder = lambda x: p2s_map.get(x)

    models = [get_model() for _ in gloss_models_path]
    for model, path in zip(models, gloss_models_path):
        model.load_weights(path)
    tflite_keras_model = TFLiteModel(islr_models=models)
    
    logger.info("✅ All models loaded successfully!")
except Exception as e:
    logger.error(f"❌ Model loading failed: {e}")
    print(f"❌ Make sure all your model files exist and conda environment is properly set up")
    sys.exit(1)

class ASLIntegrationBridge:
    def __init__(self):
        self.sessions = {}
        logger.info("✅ ASL Integration Bridge initialized")
    
    def init_session(self, session_id: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                'output': [], '_output': [[], []], 'current_hand': 0, 'res': [], 'sequence_data': [],
                'number_mode': False, 'fingerspelling_mode': True, 'draw_landmarks_flag': True,
                'TIMING': 8, 'autocorrect': False,
                'holistic': mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5),
                'hands': mp_hands.Hands(min_detection_confidence=min_detection_confidence,
                                       min_tracking_confidence=min_tracking_confidence, max_num_hands=MAX_HANDS)
            }
            logger.info(f"✅ Session {session_id} initialized")
    
    def decode_frame(self, frame_data: str):
        try:
            if "," in frame_data:
                frame_data = frame_data.split(",")[1]
            image_bytes = base64.b64decode(frame_data)
            image = Image.open(io.BytesIO(image_bytes))
            frame = np.array(image)
            if len(frame.shape) == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = cv2.flip(frame, 1)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame
        except Exception as e:
            logger.error(f"❌ Frame decode error: {e}")
            return None
    
    def process_frame_clean(self, image, session_id: str):
        try:
            session = self.sessions[session_id]
            previous_output = session['output'].copy()
            
            # Use exact cv2main.py process_frame logic
            image, session['output'], session['current_hand'] = self.process_frame_logic(
                image, session['fingerspelling_mode'], session['number_mode'], session['output'],
                session['current_hand'], session['TIMING'], session['autocorrect'],
                session['holistic'], session['hands'], session['_output'], session['res'],
                session['draw_landmarks_flag'], session['sequence_data']
            )
            
            new_predictions = []
            if len(session['output']) > len(previous_output):
                new_predictions = session['output'][len(previous_output):]
            
            return image, session['output'], new_predictions
        except Exception as e:
            logger.error(f"❌ Frame processing error: {e}")
            return image, [], []
    
    def process_frame_logic(self, image, fingerspelling_mode, number_mode, output, current_hand,
                          TIMING, autocorrect, holistic, hands, _output, res, draw_landmarks_flag, sequence_data):
        global letter_model, number_model, tflite_keras_model
        
        if fingerspelling_mode:
            try:
                from scripts.inference.fingerspellinginference import recognize_fingerspellings
                image, current_hand, output, _output = recognize_fingerspellings(
                    image, number_mode, letter_model, number_model, hands, current_hand,
                    output, _output, TIMING, autocorrect, draw_landmarks_flag
                )
            except Exception as error:
                logger.error(f"Fingerspelling error: {error}")
        else:
            try:
                from scripts.inference.glossinference import getglosses
                image, sequence_data = getglosses(output, decoder, tflite_keras_model, sequence_data,
                                                 holistic, image, res, draw_landmarks_flag)
            except Exception as error:
                logger.error(f"Gloss error: {error}")
        
        return image, output, current_hand
    
    def handle_command(self, session_id: str, command: str):
        session = self.sessions[session_id]
        if command == "toggle_fingerspelling":
            session['fingerspelling_mode'] = not session['fingerspelling_mode']
            return f"Mode: {'Fingerspelling' if session['fingerspelling_mode'] else 'Gloss'}"
        elif command == "toggle_number":
            if session['fingerspelling_mode']:
                session['number_mode'] = not session['number_mode']
                return f"Numbers: {'ON' if session['number_mode'] else 'OFF'}"
        elif command == "clear":
            session['output'].clear()
            return "Cleared"
        elif command == "delete_last":
            if session['output']:
                session['output'].pop()
                return "Deleted last word"
        return "Unknown command"
    
    def get_complete_sentence(self, session_id: str):
        session = self.sessions[session_id]
        if not session['output']:
            return ""
        sentence = ' '.join(session['output']).strip()
        if sentence:
            sentence = sentence[0].upper() + sentence[1:].lower()
            if not sentence.endswith('.'):
                sentence += '.'
        return sentence

bridge = ASLIntegrationBridge()

class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.processing_threads: Dict[str, threading.Thread] = {}
        self.frame_queues: Dict[str, queue.Queue] = {}
        self.message_queues: Dict[str, queue.Queue] = {}
    
    async def connect(self, websocket: WebSocket, session_id: str):
        await websocket.accept()
        self.active_connections[session_id] = websocket
        bridge.init_session(session_id)
        self.frame_queues[session_id] = queue.Queue(maxsize=10)
        self.message_queues[session_id] = queue.Queue(maxsize=20)
        
        thread = threading.Thread(target=self.process_session, args=(session_id,), daemon=True)
        thread.start()
        self.processing_threads[session_id] = thread
        
        logger.info(f"✅ Connected: {session_id}")
        await self.send_message(session_id, {
            "type": "connected",
            "message": "Connected to your ASL backend models (Conda environment)",
            "environment": "conda",
            "fingerspelling_mode": True, 
            "number_mode": False
        })
    
    def disconnect(self, session_id: str):
        if session_id in bridge.sessions:
            bridge.sessions[session_id]['holistic'].close()
            bridge.sessions[session_id]['hands'].close()
            del bridge.sessions[session_id]
        for collection in [self.active_connections, self.processing_threads, self.frame_queues, self.message_queues]:
            collection.pop(session_id, None)
        logger.info(f"❌ Disconnected: {session_id}")
    
    async def send_message(self, session_id: str, message: dict):
        if session_id in self.active_connections:
            try:
                await self.active_connections[session_id].send_text(json.dumps(message))
            except Exception as e:
                logger.error(f"❌ Send error: {e}")
    
    def process_session(self, session_id: str):
        logger.info(f"🎥 Started processing for {session_id}")
        while session_id in self.active_connections:
            try:
                frame_data = self.frame_queues[session_id].get(timeout=1.0)
                image = bridge.decode_frame(frame_data)
                if image is None:
                    continue
                
                processed_image, all_predictions, new_predictions = bridge.process_frame_clean(image, session_id)
                display_image = cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR)
                _, buffer = cv2.imencode('.jpg', display_image)
                image_b64 = base64.b64encode(buffer).decode('utf-8')
                complete_sentence = bridge.get_complete_sentence(session_id)
                
                message = {
                    "type": "frame_processed",
                    "clean_video": f"data:image/jpeg;base64,{image_b64}",
                    "all_predictions": all_predictions,
                    "new_predictions": new_predictions,
                    "complete_sentence": complete_sentence,
                    "word_count": len(all_predictions),
                    "mode_info": {
                        "fingerspelling_mode": bridge.sessions[session_id]['fingerspelling_mode'],
                        "number_mode": bridge.sessions[session_id]['number_mode'],
                        "draw_landmarks": bridge.sessions[session_id]['draw_landmarks_flag']
                    }
                }
                self.message_queues[session_id].put(message)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"❌ Processing error for {session_id}: {e}")
                break

manager = ConnectionManager()

async def send_messages():
    while True:
        for session_id in list(manager.message_queues.keys()):
            try:
                message = manager.message_queues[session_id].get_nowait()
                await manager.send_message(session_id, message)
            except queue.Empty:
                continue
        await asyncio.sleep(0.03)

@app.on_event("startup")
async def startup():
    asyncio.create_task(send_messages())

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await manager.connect(websocket, session_id)
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message.get("type") == "video_frame":
                try:
                    manager.frame_queues[session_id].put_nowait(message["frame_data"])
                except queue.Full:
                    pass
            elif message.get("type") == "command":
                command = message.get("command")
                result = bridge.handle_command(session_id, command)
                complete_sentence = bridge.get_complete_sentence(session_id)
                await manager.send_message(session_id, {
                    "type": "command_result", "result": result,
                    "all_predictions": bridge.sessions[session_id]['output'],
                    "complete_sentence": complete_sentence,
                    "word_count": len(bridge.sessions[session_id]['output']),
                    "mode_info": {
                        "fingerspelling_mode": bridge.sessions[session_id]['fingerspelling_mode'],
                        "number_mode": bridge.sessions[session_id]['number_mode']
                    }
                })
    except WebSocketDisconnect:
        manager.disconnect(session_id)

@app.get("/")
async def root():
    return {
        "message": "ASL Integration Bridge - Conda Environment", 
        "status": "running", 
        "models_loaded": True,
        "environment": "conda"
    }

if __name__ == "__main__":
    import uvicorn
    print("🐍 Starting ASL Integration Bridge in Conda Environment...")
    print("🎯 Make sure conda environment is activated!")
    print(f"🔧 Python path: {sys.executable}")
    print("🚀 Server starting on http://localhost:8000")
    uvicorn.run("web_wrapper:app", host="0.0.0.0", port=8000, reload=True)
