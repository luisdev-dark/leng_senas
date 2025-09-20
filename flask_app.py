from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import logging
import threading
import time

# Importar módulos de la arquitectura modular
from traductor_senas.core.hand_detector import HandDetector
from traductor_senas.core.gesture_recognizer import GestureRecognitionManager
from traductor_senas.utils.helpers import VideoUtils, LoggingUtils
from traductor_senas.config.settings import get_config

# Configurar logging
LoggingUtils.setup_logging()
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Obtener configuración
config = get_config()

# Variables globales para manejo de cámara y reconocimiento
camera = None
hand_detector = None
gesture_manager = None
current_mode = "basicos"
recognition_results = {"basicos": "", "numeros": "", "alfabeticos": ""}
is_processing = False
processing_lock = threading.Lock()

def initialize_components():
    """Inicializa los componentes necesarios para el reconocimiento"""
    global camera, hand_detector, gesture_manager
    
    try:
        # Inicializar cámara
        camera = VideoUtils.initialize_camera(
            camera_index=config['default_camera_index'],
            width=config['camera_width'],
            height=config['camera_height']
        )
        
        if camera is None:
            logger.error("No se pudo inicializar la cámara")
            return False
        
        # Inicializar detector de manos
        hand_detector = HandDetector(
            detection_confidence=config['hand_detection_confidence'],
            tracking_confidence=config['hand_tracking_confidence'],
            max_hands=config['max_hands']
        )
        
        # Inicializar gestor de reconocimiento
        gesture_manager = GestureRecognitionManager()
        
        logger.info("Componentes inicializados correctamente")
        return True
        
    except Exception as e:
        logger.error(f"Error inicializando componentes: {e}")
        return False

def release_resources():
    """Libera los recursos utilizados"""
    global camera, is_processing
    
    try:
        with processing_lock:
            is_processing = False
            
        if camera is not None:
            VideoUtils.release_camera(camera)
            camera = None
        logger.info("Recursos liberados correctamente")
    except Exception as e:
        logger.error(f"Error liberando recursos: {e}")

def process_gesture_recognition(img, hand_positions):
    """Procesa el reconocimiento de gestos según el modo actual"""
    global recognition_results
    
    if not hand_positions:
        return img
    
    try:
        if current_mode == "basicos":
            img, result = gesture_manager.recognize_gesture(img, hand_positions, "basicos")
            recognition_results["basicos"] = result
        elif current_mode == "numeros":
            img, result = gesture_manager.recognize_gesture(img, hand_positions, "numeros")
            recognition_results["numeros"] = result
        elif current_mode == "alfabeticos":
            img, result = gesture_manager.recognize_gesture(img, hand_positions, "alfabeticos")
            recognition_results["alfabeticos"] = result
        elif current_mode == "todos":
            img, results = gesture_manager.recognize_all_types(img, hand_positions)
            recognition_results.update(results)
            
    except Exception as e:
        logger.error(f"Error en reconocimiento de gestos: {e}")
    
    return img

@app.route('/')
def index():
    """Página principal que redirige a la nueva interfaz"""
    return render_template('index.html')

@app.route('/start-basicos', methods=['GET'])
def start_basicos():
    """Inicia el reconocimiento de gestos básicos"""
    global current_mode
    
    if not initialize_components():
        return jsonify({"status": "error", "message": "No se pudo inicializar la cámara"})
    
    current_mode = "basicos"
    return jsonify({"status": "success", "mode": current_mode})

@app.route('/start-numeros', methods=['GET'])
def start_numeros():
    """Inicia el reconocimiento de números"""
    global current_mode
    
    if not initialize_components():
        return jsonify({"status": "error", "message": "No se pudo inicializar la cámara"})
    
    current_mode = "numeros"
    return jsonify({"status": "success", "mode": current_mode})

@app.route('/start-alfabeticos', methods=['GET'])
def start_alfabeticos():
    """Inicia el reconocimiento de letras"""
    global current_mode
    
    if not initialize_components():
        return jsonify({"status": "error", "message": "No se pudo inicializar la cámara"})
    
    current_mode = "alfabeticos"
    return jsonify({"status": "success", "mode": current_mode})

@app.route('/stop-camera', methods=['GET'])
def stop_camera():
    """Detiene la cámara y libera recursos"""
    release_resources()
    return jsonify({"status": "success", "message": "Cámara detenida"})

@app.route('/get-dates', methods=['GET'])
def get_dates():
    """Obtiene los resultados de reconocimiento actuales (compatibilidad con versión anterior)"""
    global recognition_results
    
    # Devolver el resultado del modo actual para mantener compatibilidad
    if current_mode in recognition_results:
        return {'dates': recognition_results[current_mode]}
    else:
        return {'dates': ''}

@app.route('/get-results', methods=['GET'])
def get_results():
    """Obtiene todos los resultados de reconocimiento"""
    global recognition_results
    return jsonify(recognition_results)

@app.route('/video-feed')
def video_feed():
    """Genera el stream de video con reconocimiento de gestos"""
    if camera is None or hand_detector is None or gesture_manager is None:
        return jsonify({"status": "error", "message": "Componentes no inicializados"})
    
    def generate_frames():
        global is_processing
        
        with processing_lock:
            is_processing = True
        
        # Variables para control de rendimiento
        frame_count = 0
        last_time = time.time()
        fps = 0
        
        # Limitar el procesamiento a un FPS razonable para reducir carga de CPU
        target_fps = 15
        frame_interval = 1.0 / target_fps
        
        while is_processing:
            try:
                # Control de FPS
                current_time = time.time()
                elapsed = current_time - last_time
                
                if elapsed < frame_interval:
                    # Esperar activamente para no sobrecargar la CPU
                    time.sleep(frame_interval - elapsed)
                
                last_time = time.time()
                
                success, frame = VideoUtils.get_frame(camera)
                if not success or frame is None:
                    logger.warning("No se pudo obtener frame de la cámara")
                    break
                
                # Detectar manos
                frame, hand_positions = hand_detector.find_hands(frame, draw=True)
                
                # Procesar reconocimiento de gestos
                frame = process_gesture_recognition(frame, hand_positions)
                
                # Calcular FPS para monitoreo
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - (current_time - 30))
                    logger.debug(f"FPS actual: {fps:.2f}")
                
                # Codificar frame para streaming con calidad ajustada para reducir ancho de banda
                encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
                ret, buffer = cv2.imencode('.jpg', frame, encode_params)
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    logger.error("Error codificando frame")
                    
            except Exception as e:
                logger.error(f"Error en generación de frames: {e}")
                break
        
        is_processing = False
    
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.errorhandler(404)
def not_found(error):
    """Manejador de error 404"""
    return jsonify({"status": "error", "message": "Página no encontrada"}), 404

@app.errorhandler(500)
def internal_error(error):
    """Manejador de error 500"""
    logger.error(f"Error interno: {error}")
    return jsonify({"status": "error", "message": "Error interno del servidor"}), 500

if __name__ == '__main__':
    try:
        logger.info("Iniciando aplicación Flask mejorada")
        app.run(
            host=config['flask_host'],
            port=config['flask_port'],
            debug=config['flask_debug']
        )
    except Exception as e:
        logger.error(f"Error iniciando aplicación: {e}")
    finally:
        release_resources()

