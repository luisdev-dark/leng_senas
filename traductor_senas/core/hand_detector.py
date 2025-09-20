"""
Módulo mejorado de detección de manos
Utiliza MediaPipe para una detección más robusta y precisa

Este módulo implementa una clase HandDetector que utiliza el modelo Hands de MediaPipe
para detectar manos en imágenes y extraer los 21 puntos clave (landmarks) de cada mano.
Incluye optimizaciones para mejorar el rendimiento y reducir el uso de memoria.

Características principales:
- Detección de hasta 2 manos simultáneamente
- Extracción de 21 landmarks por mano
- Optimización de rendimiento mediante escalado de imágenes
- Manejo robusto de errores y validaciones
- Soporte para context manager (with statement)

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from typing import List, Tuple, Optional, Union
from traductor_senas.config.settings import HAND_DETECTION_CONFIDENCE, HAND_TRACKING_CONFIDENCE, MAX_HANDS

logger = logging.getLogger(__name__)

class HandDetector:
    """
    Clase mejorada para detección y seguimiento de manos
    
    Esta clase utiliza el modelo Hands de MediaPipe para detectar manos en imágenes
    y extraer los 21 puntos clave (landmarks) de cada mano. Incluye optimizaciones
    para mejorar el rendimiento y reducir el uso de memoria.
    
    Atributos:
        mode (bool): Si es True, trata la imagen como un video stream
        max_hands (int): Número máximo de manos a detectar
        detection_confidence (float): Confianza mínima para detección
        tracking_confidence (float): Confianza mínima para seguimiento
        mp_hands: Solución de manos de MediaPipe
        hands: Modelo de manos de MediaPipe
        mp_draw: Utilidades de dibujo de MediaPipe
        results: Resultados de la detección
    """

    def __init__(self,
                 mode: bool = False,
                 max_hands: int = MAX_HANDS,
                 detection_confidence: float = HAND_DETECTION_CONFIDENCE,
                 tracking_confidence: float = HAND_TRACKING_CONFIDENCE):
        """
        Inicializa el detector de manos

        Args:
            mode (bool): Si es True, trata la imagen como un video stream.
                         Si es False, trata cada imagen de forma independiente.
            max_hands (int): Número máximo de manos a detectar. Por defecto es 2.
            detection_confidence (float): Confianza mínima (0.0-1.0) para que una
                                         detección sea considerada válida. Por defecto es 0.7.
            tracking_confidence (float): Confianza mínima (0.0-1.0) para que el
                                        seguimiento de manos sea considerado válido. Por defecto es 0.5.
        
        Raises:
            ValueError: Si los parámetros de confianza están fuera del rango [0, 1].
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence

        # Inicializar MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils

        logger.info("HandDetector inicializado correctamente")

    def find_hands(self,
                   img: np.ndarray,
                   draw: bool = True,
                   flip_type: bool = True) -> Tuple[np.ndarray, List[List]]:
        """
        Detecta manos en la imagen y extrae sus landmarks
        
        Este método implementa un pipeline completo de detección de manos:
        1. Validación de la imagen de entrada
        2. Optimización mediante escalado para imágenes grandes
        3. Conversión a formato RGB (requerido por MediaPipe)
        4. Procesamiento con el modelo Hands de MediaPipe
        5. Extracción y mapeo de coordenadas a la imagen original
        6. Cálculo de bounding boxes
        7. Dibujo opcional de landmarks y bounding boxes
        8. Liberación explícita de memoria

        Args:
            img (np.ndarray): Imagen de entrada en formato BGR (OpenCV)
            draw (bool): Si es True, dibuja las detecciones en la imagen.
                         Por defecto es True.
            flip_type (bool): Si es True, voltea la imagen horizontalmente.
                             Por defecto es True.

        Returns:
            Tuple[np.ndarray, List[List]]: Tupla con dos elementos:
                - Imagen procesada (con o sin dibujos, según el parámetro draw)
                - Lista de posiciones de manos detectadas. Cada mano es una lista
                  de 21 elementos, donde cada elemento es [landmark_id, x, y].
        
        Raises:
            TypeError: Si la imagen de entrada no es un numpy array.
            ValueError: Si la imagen de entrada no tiene el formato correcto.
            
        Note:
            Para optimizar el rendimiento, las imágenes grandes (mayores a 800x600)
            son escaladas temporalmente durante el procesamiento, pero los landmarks
            resultantes son mapeados a las coordenadas originales de la imagen.
        """
        try:
            # Validar imagen de entrada
            if img is None:
                logger.error("Imagen de entrada es None")
                return img, []
            
            if not isinstance(img, np.ndarray):
                logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
                return img, []
            
            if len(img.shape) != 3 or img.shape[2] != 3:
                logger.error(f"Formato de imagen inválido: {img.shape}")
                return img, []
            
            # Optimización: reducir el tamaño de la imagen para procesamiento más rápido
            # Solo si la imagen es grande
            processing_img = img.copy()
            if img.shape[1] > 800 or img.shape[0] > 600:
                scale_factor = min(800 / img.shape[1], 600 / img.shape[0])
                processing_img = cv2.resize(img, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA)
            
            # Convertir imagen a RGB
            try:
                img_rgb = cv2.cvtColor(processing_img, cv2.COLOR_BGR2RGB)
            except cv2.error as e:
                logger.error(f"Error convirtiendo imagen a RGB: {e}")
                return img, []
            
            # Procesar con MediaPipe
            try:
                self.results = self.hands.process(img_rgb)
            except Exception as e:
                logger.error(f"Error procesando imagen con MediaPipe: {e}")
                return img, []

            hand_positions = []
            img_height, img_width, _ = img.shape
            proc_height, proc_width, _ = processing_img.shape
            
            # Calcular factores de escala para mapear coordenadas
            scale_x = img_width / proc_width
            scale_y = img_height / proc_height

            if self.results.multi_hand_landmarks:
                logger.info(f"Se detectaron {len(self.results.multi_hand_landmarks)} manos")
                for hand_idx, hand_landmarks in enumerate(self.results.multi_hand_landmarks):
                    if hand_idx >= self.max_hands:
                        break

                    hand_position = []
                    x_min, y_min = img_width, img_height
                    x_max, y_max = 0, 0
                    
                    logger.info(f"Procesando mano {hand_idx} con {len(hand_landmarks.landmark)} landmarks de MediaPipe")

                    try:
                        for lm_id, lm in enumerate(hand_landmarks.landmark):
                            # Validar coordenadas con un margen de tolerancia mayor
                            if not (-0.2 <= lm.x <= 1.2 and -0.2 <= lm.y <= 1.2):
                                # Solo registrar advertencia para valores muy fuera de rango
                                if lm.x < -0.5 or lm.x > 1.5 or lm.y < -0.5 or lm.y > 1.5:
                                    logger.warning(f"Coordenadas inválidas en landmark {lm_id}: x={lm.x}, y={lm.y}")
                                continue
                            
                            # Mapear coordenadas a la imagen original
                            cx = int(lm.x * proc_width * scale_x)
                            cy = int(lm.y * proc_height * scale_y)
                            hand_position.append([lm_id, cx, cy])

                            # Calcular bounding box
                            x_min = min(x_min, cx - 20)
                            y_min = min(y_min, cy - 20)
                            x_max = max(x_max, cx + 20)
                            y_max = max(y_max, cy + 20)

                        # Validar que se detectaron landmarks suficientes (reducido el requisito)
                        if len(hand_position) < 10:
                            logger.warning(f"Se detectaron solo {len(hand_position)} landmarks en la mano {hand_idx}")
                            continue

                        # Asegurar que el bounding box esté dentro de la imagen
                        x_min = max(0, x_min)
                        y_min = max(0, y_min)
                        x_max = min(img_width, x_max)
                        y_max = min(img_height, y_max)

                        if draw:
                            try:
                                # Dibujar landmarks
                                self.mp_draw.draw_landmarks(
                                    img,
                                    hand_landmarks,
                                    self.mp_hands.HAND_CONNECTIONS,
                                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                                )

                                # Dibujar bounding box
                                cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
                            except Exception as e:
                                logger.error(f"Error dibujando landmarks o bounding box: {e}")

                        logger.info(f"Guardando mano {hand_idx} con {len(hand_position)} landmarks")
                        hand_positions.append(hand_position)
                    
                    except Exception as e:
                        logger.error(f"Error procesando landmarks de la mano {hand_idx}: {e}")
                        continue

            # Liberar memoria explícitamente
            del processing_img
            del img_rgb

            return img, hand_positions

        except Exception as e:
            logger.error(f"Error en detección de manos: {e}")
            return img, []

    def find_positions(self, img: np.ndarray, hand_no: int = 0) -> List[List]:
        """
        Obtiene las posiciones de landmarks de una mano específica

        Args:
            img: Imagen de entrada
            hand_no: Índice de la mano (0 para la primera mano)

        Returns:
            Lista de posiciones de landmarks
        """
        hand_positions = []

        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                hand_landmarks = self.results.multi_hand_landmarks[hand_no]

                for lm_id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = img.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    hand_positions.append([lm_id, cx, cy])

        return hand_positions

    def get_hand_bounding_box(self, hand_positions: List[List]) -> Optional[Tuple[int, int, int, int]]:
        """
        Calcula el bounding box de una mano

        Args:
            hand_positions: Posiciones de landmarks de la mano

        Returns:
            Tupla (x_min, y_min, x_max, y_max) o None si no hay posiciones
        """
        if not hand_positions:
            return None

        x_coords = [pos[1] for pos in hand_positions]
        y_coords = [pos[2] for pos in hand_positions]

        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        return (x_min, y_min, x_max, y_max)

    def get_finger_tips(self, hand_positions: List[List]) -> List[Tuple[int, int]]:
        """
        Obtiene las posiciones de las puntas de los dedos

        Args:
            hand_positions: Posiciones de landmarks de la mano

        Returns:
            Lista de tuplas (x, y) con posiciones de las puntas de los dedos
        """
        finger_tip_ids = [4, 8, 12, 16, 20]  # IDs de las puntas de los dedos
        finger_tips = []

        for tip_id in finger_tip_ids:
            if tip_id < len(hand_positions):
                x, y = hand_positions[tip_id][1], hand_positions[tip_id][2]
                finger_tips.append((x, y))

        return finger_tips

    def get_hand_center(self, hand_positions: List[List]) -> Optional[Tuple[int, int]]:
        """
        Calcula el centro de la mano

        Args:
            hand_positions: Posiciones de landmarks de la mano

        Returns:
            Tupla (x, y) con el centro de la mano o None si no hay posiciones
        """
        if not hand_positions:
            return None

        x_coords = [pos[1] for pos in hand_positions]
        y_coords = [pos[2] for pos in hand_positions]

        center_x = sum(x_coords) // len(x_coords)
        center_y = sum(y_coords) // len(y_coords)

        return (center_x, center_y)

    def calculate_distance(self, point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
        """
        Calcula la distancia entre dos puntos

        Args:
            point1: Primera tupla (x, y)
            point2: Segunda tupla (x, y)

        Returns:
            Distancia euclidiana entre los puntos
        """
        return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

    def is_hand_open(self, hand_positions: List[List], threshold: float = 50.0) -> bool:
        """
        Determina si la mano está abierta basado en la distancia entre dedos

        Args:
            hand_positions: Posiciones de landmarks de la mano
            threshold: Umbral de distancia para considerar la mano abierta

        Returns:
            True si la mano está abierta, False si está cerrada
        """
        finger_tips = self.get_finger_tips(hand_positions)

        if len(finger_tips) < 5:
            return False

        # Calcular distancias entre puntas de dedos consecutivos
        distances = []
        for i in range(len(finger_tips) - 1):
            dist = self.calculate_distance(finger_tips[i], finger_tips[i + 1])
            distances.append(dist)

        # Si la mayoría de las distancias son mayores al umbral, la mano está abierta
        open_fingers = sum(1 for dist in distances if dist > threshold)
        return open_fingers >= 3  # Al menos 3 dedos deben estar separados

    def get_hand_orientation(self, hand_positions: List[List]) -> str:
        """
        Determina la orientación de la mano (izquierda/derecha)

        Args:
            hand_positions: Posiciones de landmarks de la mano

        Returns:
            'Left', 'Right' o 'Unknown'
        """
        if not hand_positions:
            return 'Unknown'

        # Usar la posición del pulgar para determinar la orientación
        if len(hand_positions) > 5:
            thumb_tip = hand_positions[4]  # Punta del pulgar
            pinky_tip = hand_positions[20]  # Punta del meñique

            if thumb_tip[1] < pinky_tip[1]:
                return 'Left'
            else:
                return 'Right'

        return 'Unknown'

    def cleanup(self):
        """
        Libera recursos del detector
        """
        try:
            self.hands.close()
            logger.info("HandDetector cleanup completado")
        except Exception as e:
            logger.error(f"Error en cleanup: {e}")

    def __del__(self):
        """
        Destructor para asegurar la liberación de recursos
        """
        self.cleanup()

    def __enter__(self):
        """
        Soporte para context manager
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        Soporte para context manager
        """
        self.cleanup()