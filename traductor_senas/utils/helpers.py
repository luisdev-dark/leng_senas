"""
Utilidades y funciones auxiliares para el traductor de señas
"""

import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional, Union, Dict
from pathlib import Path
import json
import yaml

logger = logging.getLogger(__name__)

class VideoUtils:
    """
    Utilidades para manejo de video y cámara
    """

    @staticmethod
    def initialize_camera(camera_index: int = 0,
                         width: int = 640,
                         height: int = 480) -> Optional[cv2.VideoCapture]:
        """
        Inicializa la cámara con configuración específica

        Args:
            camera_index: Índice de la cámara
            width: Ancho de la imagen
            height: Alto de la imagen

        Returns:
            Objeto VideoCapture o None si hay error
        """
        # Validar parámetros
        if not isinstance(camera_index, int) or camera_index < 0:
            logger.error(f"Índice de cámara inválido: {camera_index}")
            return None
        
        if not isinstance(width, int) or width <= 0:
            logger.error(f"Ancho inválido: {width}")
            return None
        
        if not isinstance(height, int) or height <= 0:
            logger.error(f"Alto inválido: {height}")
            return None
        
        try:
            cap = cv2.VideoCapture(camera_index)
            
            if not cap.isOpened():
                logger.error("No se pudo abrir la cámara")
                return None
            
            # Configurar resolución
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Verificar que la configuración se aplicó correctamente
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if actual_width != width or actual_height != height:
                logger.warning(f"No se pudo establecer la resolución deseada. "
                              f"Solicitada: {width}x{height}, Actual: {actual_width}x{actual_height}")

            logger.info(f"Cámara inicializada: {actual_width}x{actual_height}")
            return cap

        except Exception as e:
            logger.error(f"Error inicializando cámara: {e}")
            return None

    @staticmethod
    def release_camera(cap: cv2.VideoCapture):
        """
        Libera los recursos de la cámara

        Args:
            cap: Objeto VideoCapture a liberar
        """
        try:
            if cap is not None and cap.isOpened():
                cap.release()
                logger.info("Cámara liberada correctamente")
            else:
                logger.warning("La cámara ya está liberada o es None")
        except Exception as e:
            logger.error(f"Error liberando cámara: {e}")

    @staticmethod
    def get_frame(cap: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Obtiene un frame de la cámara

        Args:
            cap: Objeto VideoCapture

        Returns:
            Tupla (éxito, frame)
        """
        try:
            ret, frame = cap.read()
            if not ret:
                logger.warning("No se pudo obtener frame de la cámara")
                return False, None

            return True, frame

        except Exception as e:
            logger.error(f"Error obteniendo frame: {e}")
            return False, None

class ImageUtils:
    """
    Utilidades para procesamiento de imágenes
    """

    @staticmethod
    def resize_image(img: np.ndarray, width: int, height: int) -> np.ndarray:
        """
        Redimensiona una imagen

        Args:
            img: Imagen de entrada
            width: Ancho deseado
            height: Alto deseado

        Returns:
            Imagen redimensionada
        """
        # Validar parámetros
        if img is None:
            logger.error("Imagen de entrada es None")
            return None
        
        if not isinstance(img, np.ndarray):
            logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
            return None
        
        if not isinstance(width, int) or width <= 0:
            logger.error(f"Ancho inválido: {width}")
            return img
        
        if not isinstance(height, int) or height <= 0:
            logger.error(f"Alto inválido: {height}")
            return img
        
        try:
            return cv2.resize(img, (width, height))
        except cv2.error as e:
            logger.error(f"Error de OpenCV redimensionando imagen: {e}")
            return img
        except Exception as e:
            logger.error(f"Error redimensionando imagen: {e}")
            return img

    @staticmethod
    def convert_to_grayscale(img: np.ndarray) -> np.ndarray:
        """
        Convierte una imagen a escala de grises

        Args:
            img: Imagen de entrada

        Returns:
            Imagen en escala de grises
        """
        try:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        except Exception as e:
            logger.error(f"Error convirtiendo a escala de grises: {e}")
            return img

    @staticmethod
    def apply_gaussian_blur(img: np.ndarray, kernel_size: Tuple[int, int] = (5, 5)) -> np.ndarray:
        """
        Aplica filtro gaussiano a la imagen

        Args:
            img: Imagen de entrada
            kernel_size: Tamaño del kernel

        Returns:
            Imagen con filtro gaussiano aplicado
        """
        try:
            return cv2.GaussianBlur(img, kernel_size, 0)
        except Exception as e:
            logger.error(f"Error aplicando filtro gaussiano: {e}")
            return img

    @staticmethod
    def draw_bounding_box(img: np.ndarray,
                         top_left: Tuple[int, int],
                         bottom_right: Tuple[int, int],
                         color: Tuple[int, int, int] = (0, 255, 0),
                         thickness: int = 2) -> np.ndarray:
        """
        Dibuja un bounding box en la imagen

        Args:
            img: Imagen de entrada
            top_left: Esquina superior izquierda
            bottom_right: Esquina inferior derecha
            color: Color del bounding box
            thickness: Grosor de las líneas

        Returns:
            Imagen con bounding box dibujado
        """
        try:
            return cv2.rectangle(img, top_left, bottom_right, color, thickness)
        except Exception as e:
            logger.error(f"Error dibujando bounding box: {e}")
            return img

class FileUtils:
    """
    Utilidades para manejo de archivos
    """

    @staticmethod
    def ensure_directory(path: Union[str, Path]):
        """
        Asegura que un directorio exista, creándolo si es necesario

        Args:
            path: Ruta del directorio
        """
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Directorio asegurado: {path}")
        except Exception as e:
            logger.error(f"Error creando directorio {path}: {e}")

    @staticmethod
    def save_json(data: dict, filepath: Union[str, Path]):
        """
        Guarda datos en formato JSON

        Args:
            data: Datos a guardar
            filepath: Ruta del archivo
        """
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.info(f"Datos guardados en: {filepath}")
        except Exception as e:
            logger.error(f"Error guardando JSON: {e}")

    @staticmethod
    def load_json(filepath: Union[str, Path]) -> Optional[dict]:
        """
        Carga datos desde un archivo JSON

        Args:
            filepath: Ruta del archivo

        Returns:
            Datos cargados o None si hay error
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"Datos cargados desde: {filepath}")
            return data
        except Exception as e:
            logger.error(f"Error cargando JSON: {e}")
            return None

    @staticmethod
    def save_yaml(data: dict, filepath: Union[str, Path]):
        """
        Guarda datos en formato YAML

        Args:
            data: Datos a guardar
            filepath: Ruta del archivo
        """
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
            logger.info(f"Datos guardados en: {filepath}")
        except Exception as e:
            logger.error(f"Error guardando YAML: {e}")

    @staticmethod
    def load_yaml(filepath: Union[str, Path]) -> Optional[dict]:
        """
        Carga datos desde un archivo YAML

        Args:
            filepath: Ruta del archivo

        Returns:
            Datos cargados o None si hay error
        """
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
            logger.info(f"Datos cargados desde: {filepath}")
            return data
        except Exception as e:
            logger.error(f"Error cargando YAML: {e}")
            return None

class MathUtils:
    """
    Utilidades matemáticas
    """

    @staticmethod
    def calculate_distance(point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """
        Calcula la distancia euclidiana entre dos puntos

        Args:
            point1: Primer punto (x, y)
            point2: Segundo punto (x, y)

        Returns:
            Distancia entre los puntos
        """
        return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

    @staticmethod
    def calculate_angle(point1: Tuple[float, float],
                       point2: Tuple[float, float],
                       point3: Tuple[float, float]) -> float:
        """
        Calcula el ángulo entre tres puntos

        Args:
            point1: Primer punto
            point2: Punto central
            point3: Tercer punto

        Returns:
            Ángulo en grados
        """
        import math

        vector1 = (point1[0] - point2[0], point1[1] - point2[1])
        vector2 = (point3[0] - point2[0], point3[1] - point2[1])

        dot_product = vector1[0] * vector2[0] + vector1[1] * vector2[1]
        magnitude1 = math.sqrt(vector1[0] ** 2 + vector1[1] ** 2)
        magnitude2 = math.sqrt(vector2[0] ** 2 + vector2[1] ** 2)

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = max(-1.0, min(1.0, cos_angle))

        return math.degrees(math.acos(cos_angle))

    @staticmethod
    def normalize_coordinates(coordinates: List[Tuple[float, float]],
                             width: int, height: int) -> List[Tuple[float, float]]:
        """
        Normaliza coordenadas al rango [0, 1]

        Args:
            coordinates: Lista de coordenadas (x, y)
            width: Ancho de la imagen
            height: Alto de la imagen

        Returns:
            Lista de coordenadas normalizadas
        """
        normalized = []
        for x, y in coordinates:
            normalized_x = x / width
            normalized_y = y / height
            normalized.append((normalized_x, normalized_y))

        return normalized

    @staticmethod
    def denormalize_coordinates(coordinates: List[Tuple[float, float]],
                               width: int, height: int) -> List[Tuple[int, int]]:
        """
        Desnormaliza coordenadas del rango [0, 1] a píxeles

        Args:
            coordinates: Lista de coordenadas normalizadas (x, y)
            width: Ancho de la imagen
            height: Alto de la imagen

        Returns:
            Lista de coordenadas en píxeles
        """
        denormalized = []
        for x, y in coordinates:
            pixel_x = int(x * width)
            pixel_y = int(y * height)
            denormalized.append((pixel_x, pixel_y))

        return denormalized

class LoggingUtils:
    """
    Utilidades para configuración de logging
    """

    @staticmethod
    def setup_logging(level: str = 'INFO',
                     format_string: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                     log_file: Optional[str] = None):
        """
        Configura el sistema de logging

        Args:
            level: Nivel de logging
            format_string: Formato de los mensajes de log
            log_file: Archivo de log (opcional)
        """
        try:
            logging.basicConfig(
                level=getattr(logging, level.upper()),
                format=format_string,
                handlers=[logging.StreamHandler()]
            )

            if log_file:
                file_handler = logging.FileHandler(log_file)
                file_handler.setFormatter(logging.Formatter(format_string))
                logging.getLogger().addHandler(file_handler)

            logger.info("Sistema de logging configurado correctamente")

        except Exception as e:
            print(f"Error configurando logging: {e}")

class PerformanceUtils:
    """
    Utilidades para monitoreo de rendimiento
    """

    @staticmethod
    def measure_execution_time(func):
        """
        Decorador para medir tiempo de ejecución de funciones

        Args:
            func: Función a decorar

        Returns:
            Función decorada
        """
        import time

        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()

            logger.info(f"{func.__name__} ejecutada en {end_time - start_time:.4f} segundos")
            return result

        return wrapper

    @staticmethod
    def get_memory_usage() -> float:
        """
        Obtiene el uso de memoria en MB

        Returns:
            Uso de memoria en MB
        """
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            return memory_mb
        except ImportError:
            logger.warning("psutil no disponible para monitoreo de memoria")
            return 0.0
        except Exception as e:
            logger.error(f"Error obteniendo uso de memoria: {e}")
            return 0.0

class ValidationUtils:
    """
    Utilidades para validación de datos
    """

    @staticmethod
    def validate_hand_positions(hand_positions: List[List]) -> bool:
        """
        Valida que las posiciones de la mano sean correctas

        Args:
            hand_positions: Posiciones de landmarks de la mano

        Returns:
            True si las posiciones son válidas
        """
        if not hand_positions or not isinstance(hand_positions, list):
            return False

        # Debe tener al menos 21 landmarks (modelo MediaPipe)
        if len(hand_positions) < 21:
            return False

        # Cada landmark debe tener ID, x, y
        for landmark in hand_positions:
            if not isinstance(landmark, list) or len(landmark) < 3:
                return False
            if not isinstance(landmark[0], int):  # ID
                return False

        return True

    @staticmethod
    def validate_image(img: np.ndarray) -> bool:
        """
        Valida que la imagen sea correcta

        Args:
            img: Imagen a validar

        Returns:
            True si la imagen es válida
        """
        if img is None:
            return False

        if not isinstance(img, np.ndarray):
            return False

        if len(img.shape) != 3:
            return False

        if img.shape[2] != 3:
            return False

        return True

    @staticmethod
    def validate_gesture_type(gesture_type: str, valid_types: List[str]) -> bool:
        """
        Valida que el tipo de gesto sea válido

        Args:
            gesture_type: Tipo de gesto a validar
            valid_types: Lista de tipos válidos

        Returns:
            True si el tipo es válido
        """
        return gesture_type in valid_types

class DataUtils:
    """
    Utilidades para manejo de datos
    """

    @staticmethod
    def calculate_statistics(data: List[float]) -> Dict[str, float]:
        """
        Calcula estadísticas básicas de una lista de números

        Args:
            data: Lista de números

        Returns:
            Diccionario con estadísticas
        """
        if not data:
            return {}

        import statistics

        try:
            return {
                'mean': statistics.mean(data),
                'median': statistics.median(data),
                'mode': statistics.mode(data),
                'stdev': statistics.stdev(data),
                'min': min(data),
                'max': max(data),
                'count': len(data)
            }
        except statistics.StatisticsError as e:
            logger.error(f"Error calculando estadísticas: {e}")
            return {}

    @staticmethod
    def smooth_data(data: List[float], window_size: int = 5) -> List[float]:
        """
        Suaviza datos usando promedio móvil

        Args:
            data: Lista de datos a suavizar
            window_size: Tamaño de la ventana de suavizado

        Returns:
            Lista de datos suavizados
        """
        if len(data) < window_size:
            return data

        smoothed = []
        for i in range(len(data)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(data), i + window_size // 2 + 1)
            window = data[start_idx:end_idx]
            smoothed.append(sum(window) / len(window))

        return smoothed

    @staticmethod
    def normalize_data(data: List[float], min_val: float = None, max_val: float = None) -> List[float]:
        """
        Normaliza datos al rango [0, 1]

        Args:
            data: Lista de datos a normalizar
            min_val: Valor mínimo (calculado si no se proporciona)
            max_val: Valor máximo (calculado si no se proporciona)

        Returns:
            Lista de datos normalizados
        """
        if not data:
            return data

        if min_val is None:
            min_val = min(data)
        if max_val is None:
            max_val = max(data)

        if min_val == max_val:
            return [0.5] * len(data)

        return [(x - min_val) / (max_val - min_val) for x in data]

class GestureDataCollector:
    """
    Utilidad para recolectar datos de gestos para entrenamiento
    """

    def __init__(self, save_path: str = "gesture_data"):
        """
        Inicializa el recolector de datos

        Args:
            save_path: Directorio donde guardar los datos
        """
        self.save_path = Path(save_path)
        FileUtils.ensure_directory(self.save_path)

        self.gesture_data = {}
        self.current_gesture = None
        self.recording = False

    def start_recording(self, gesture_name: str):
        """
        Inicia la grabación de un gesto

        Args:
            gesture_name: Nombre del gesto
        """
        self.current_gesture = gesture_name
        self.gesture_data[gesture_name] = []
        self.recording = True
        logger.info(f"Iniciando grabación de gesto: {gesture_name}")

    def stop_recording(self):
        """
        Detiene la grabación actual
        """
        if self.recording:
            self.recording = False
            logger.info(f"Grabación detenida. Datos recolectados: {len(self.gesture_data.get(self.current_gesture, []))}")

    def add_frame_data(self, hand_positions: List[List]):
        """
        Agrega datos de un frame a la grabación actual

        Args:
            hand_positions: Posiciones de landmarks de la mano
        """
        if self.recording and self.current_gesture:
            self.gesture_data[self.current_gesture].append({
                'timestamp': len(self.gesture_data[self.current_gesture]),
                'hand_positions': hand_positions
            })

    def save_gesture_data(self, format: str = 'json'):
        """
        Guarda los datos recolectados

        Args:
            format: Formato de archivo ('json' o 'yaml')
        """
        if not self.gesture_data:
            logger.warning("No hay datos para guardar")
            return

        timestamp = len(self.gesture_data.get(self.current_gesture, [])) if self.current_gesture else "unknown"

        if format.lower() == 'json':
            filepath = self.save_path / f"gesture_data_{timestamp}.json"
            FileUtils.save_json(self.gesture_data, filepath)
        elif format.lower() == 'yaml':
            filepath = self.save_path / f"gesture_data_{timestamp}.yaml"
            FileUtils.save_yaml(self.gesture_data, filepath)
        else:
            logger.error(f"Formato no soportado: {format}")
            return

        logger.info(f"Datos guardados en: {filepath}")

    def load_gesture_data(self, filepath: Union[str, Path]) -> bool:
        """
        Carga datos de gestos desde archivo

        Args:
            filepath: Ruta del archivo

        Returns:
            True si se cargó correctamente
        """
        path = Path(filepath)

        if path.suffix == '.json':
            data = FileUtils.load_json(path)
        elif path.suffix in ['.yaml', '.yml']:
            data = FileUtils.load_yaml(path)
        else:
            logger.error(f"Formato de archivo no soportado: {path.suffix}")
            return False

        if data:
            self.gesture_data = data
            logger.info(f"Datos cargados desde: {filepath}")
            return True

        return False

    def get_gesture_statistics(self) -> Dict[str, Dict[str, int]]:
        """
        Obtiene estadísticas de los datos recolectados

        Returns:
            Diccionario con estadísticas por gesto
        """
        stats = {}

        for gesture_name, frames in self.gesture_data.items():
            stats[gesture_name] = {
                'frame_count': len(frames),
                'average_landmarks': sum(len(frame.get('hand_positions', [])) for frame in frames) / len(frames) if frames else 0
            }

        return stats

    def clear_data(self):
        """
        Limpia todos los datos recolectados
        """
        self.gesture_data.clear()
        self.current_gesture = None
        self.recording = False
        logger.info("Datos limpiados")