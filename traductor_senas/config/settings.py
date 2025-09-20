"""
Configuración centralizada para el traductor de lenguaje de señas
"""

import os
from typing import Tuple, Dict, Any

# Configuración de detección de manos
HAND_DETECTION_CONFIDENCE = 0.3
HAND_TRACKING_CONFIDENCE = 0.2
MAX_HANDS = 2

# Configuración de cámara
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
DEFAULT_CAMERA_INDEX = 0

# Umbrales para reconocimiento de gestos
DISTANCE_THRESHOLD = 50.0
ANGLE_THRESHOLD = 45.0

# Colores para visualización
COLORS = {
    'bounding_box': (0, 255, 0),      # Verde
    'landmarks': (255, 0, 255),        # Magenta
    'text': (255, 255, 255),          # Blanco
    'background': (0, 0, 0),           # Negro
    'highlight': (0, 0, 255)           # Rojo
}

# Configuración de logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = None  # Cambiar a una ruta para habilitar logging a archivo

# Configuración de la aplicación web
FLASK_HOST = '0.0.0.0'
FLASK_PORT = 5000
FLASK_DEBUG = False

# Rutas de archivos
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODELS_DIR = os.path.join(DATA_DIR, 'models')
GESTURES_DIR = os.path.join(DATA_DIR, 'gestures')

# Configuración de reconocimiento
GESTURE_TYPES = ['basicos', 'numeros', 'alfabeticos']
RECOGNITION_TIMEOUT = 2.0  # segundos

# Parámetros de rendimiento
ENABLE_PERFORMANCE_MONITORING = True
MEMORY_WARNING_THRESHOLD = 500  # MB

# Configuración de interfaz
UI_TEXT_SIZE = 2
UI_THICKNESS = 3
UI_POSITIONS = {
    'basicos': (50, 100),
    'numeros': (50, 150),
    'alfabeticos': (50, 200)
}

def get_config() -> Dict[str, Any]:
    """
    Obtiene toda la configuración como un diccionario
    
    Returns:
        Diccionario con toda la configuración
    """
    return {
        'hand_detection_confidence': HAND_DETECTION_CONFIDENCE,
        'hand_tracking_confidence': HAND_TRACKING_CONFIDENCE,
        'max_hands': MAX_HANDS,
        'camera_width': CAMERA_WIDTH,
        'camera_height': CAMERA_HEIGHT,
        'camera_fps': CAMERA_FPS,
        'default_camera_index': DEFAULT_CAMERA_INDEX,
        'distance_threshold': DISTANCE_THRESHOLD,
        'angle_threshold': ANGLE_THRESHOLD,
        'colors': COLORS,
        'log_level': LOG_LEVEL,
        'log_format': LOG_FORMAT,
        'log_file': LOG_FILE,
        'flask_host': FLASK_HOST,
        'flask_port': FLASK_PORT,
        'flask_debug': FLASK_DEBUG,
        'data_dir': DATA_DIR,
        'models_dir': MODELS_DIR,
        'gestures_dir': GESTURES_DIR,
        'gesture_types': GESTURE_TYPES,
        'recognition_timeout': RECOGNITION_TIMEOUT,
        'enable_performance_monitoring': ENABLE_PERFORMANCE_MONITORING,
        'memory_warning_threshold': MEMORY_WARNING_THRESHOLD,
        'ui_text_size': UI_TEXT_SIZE,
        'ui_thickness': UI_THICKNESS,
        'ui_positions': UI_POSITIONS
    }

def ensure_directories():
    """
    Asegura que los directorios necesarios existan
    """
    import os
    from pathlib import Path
    
    directories = [DATA_DIR, MODELS_DIR, GESTURES_DIR]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)