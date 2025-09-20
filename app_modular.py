"""
Aplicación Flask mejorada que utiliza la arquitectura modular del traductor de señas
"""

import cv2
import numpy as np
import logging
import time
from flask import Flask, render_template, Response, jsonify, request
from traductor_senas.core.hand_detector import HandDetector
from traductor_senas.core.gesture_recognizer import GestureRecognitionManager
from traductor_senas.utils.helpers import VideoUtils, LoggingUtils
from traductor_senas.config.settings import get_config, ensure_directories

# Configurar logging
LoggingUtils.setup_logging()
logger = logging.getLogger(__name__)

# Inicializar configuración
config = get_config()
ensure_directories()

app = Flask(__name__)

# Variables globales para manejo de cámara y reconocimiento
camera = None
hand_detector = None
gesture_manager = None
current_mode = "basicos"
recognition_results = {"basicos": "", "numeros": "", "alfabeticos": ""}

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
    global camera
    
    try:
        if camera is not None:
            VideoUtils.release_camera(camera)
            camera = None
        logger.info("Recursos liberados correctamente")
    except Exception as e:
        logger.error(f"Error liberando recursos: {e}")

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/modo/<modo>')
def set_mode(modo):
    """Establece el modo de reconocimiento"""
    global current_mode
    
    if modo in config['gesture_types']:
        current_mode = modo
        logger.info(f"Modo cambiado a: {modo}")
        return jsonify({"status": "success", "mode": modo})
    else:
        return jsonify({"status": "error", "message": "Modo no válido"})

@app.route('/start_camera')
def start_camera():
    """Inicia la cámara y el reconocimiento"""
    if not initialize_components():
        return jsonify({"status": "error", "message": "No se pudo inicializar la cámara"})
    
    return jsonify({"status": "success", "message": "Cámara iniciada"})

@app.route('/stop_camera')
def stop_camera():
    """Detiene la cámara y libera recursos"""
    release_resources()
    return jsonify({"status": "success", "message": "Cámara detenida"})

@app.route('/video_feed')
def video_feed():
    """Genera el stream de video con reconocimiento de gestos"""
    if camera is None or hand_detector is None or gesture_manager is None:
        return jsonify({"status": "error", "message": "Componentes no inicializados"})
    
    def generate_frames():
        # Variables para control de rendimiento
        frame_count = 0
        last_time = time.time()
        fps = 0
        
        # Limitar el procesamiento a un FPS razonable para reducir carga de CPU
        target_fps = 15
        frame_interval = 1.0 / target_fps
        
        while True:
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
                
                # Añadir información de depuración detallada
                if hand_positions:
                    logger.info(f"Se detectaron {len(hand_positions)} manos")
                    for i, hand in enumerate(hand_positions):
                        logger.info(f"Mano {i}: {len(hand)} landmarks")
                        # Mostrar los primeros 5 landmarks para depuración
                        for j in range(min(5, len(hand))):
                            logger.info(f"  Landmark {j}: ID={hand[j][0]}, x={hand[j][1]}, y={hand[j][2]}")
                else:
                    logger.warning("No se detectaron manos")
                
                # Reconocer gestos según el modo actual
                if hand_positions:
                    # Usar solo la primera mano detectada para el reconocimiento
                    single_hand = hand_positions[0]  # Extraer la primera mano de la lista de manos
                    
                    if current_mode == "todos":
                        # Reconocer todos los tipos de gestos
                        frame, results = gesture_manager.recognize_all_types(frame, single_hand)
                        recognition_results.update(results)
                        logger.info(f"Resultados de reconocimiento (todos): {results}")
                    else:
                        # Reconocer solo el modo actual
                        frame, result = gesture_manager.recognize_gesture(frame, single_hand, current_mode)
                        recognition_results[current_mode] = result
                        logger.info(f"Resultado de reconocimiento ({current_mode}): {result}")
                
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
    
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_results')
def get_results():
    """Obtiene los resultados de reconocimiento actuales"""
    return jsonify(recognition_results)

@app.route('/get_available_modes')
def get_available_modes():
    """Obtiene los modos de reconocimiento disponibles"""
    return jsonify({"modes": config['gesture_types']})

@app.route('/get_status')
def get_status():
    """Obtiene el estado actual del sistema"""
    status = {
        "camera_active": camera is not None,
        "current_mode": current_mode,
        "available_modes": config['gesture_types'],
        "results": recognition_results
    }
    return jsonify(status)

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
        logger.info("Iniciando aplicación Flask modular")
        app.run(
            host=config['flask_host'],
            port=config['flask_port'],
            debug=config['flask_debug']
        )
    except Exception as e:
        logger.error(f"Error iniciando aplicación: {e}")
    finally:
        release_resources()