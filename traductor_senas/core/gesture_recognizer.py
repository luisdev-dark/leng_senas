"""
Módulo mejorado de reconocimiento de gestos
Proporciona clases base para diferentes tipos de reconocimiento
"""

import cv2
import math
import logging
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from abc import ABC, abstractmethod
from traductor_senas.config.settings import DISTANCE_THRESHOLD, ANGLE_THRESHOLD

logger = logging.getLogger(__name__)

class GestureRecognizer(ABC):
    """
    Clase base abstracta para reconocimiento de gestos
    """

    def __init__(self, name: str):
        """
        Inicializa el reconocedor de gestos

        Args:
            name: Nombre del tipo de reconocimiento
        """
        self.name = name
        self.logger = logging.getLogger(f"{__name__}.{name}")

    @abstractmethod
    def recognize(self, img: cv2.Mat, hand_positions: List[List]) -> Tuple[cv2.Mat, str]:
        """
        Método abstracto para reconocer gestos

        Args:
            img: Imagen de entrada
            hand_positions: Posiciones de landmarks de la mano

        Returns:
            Tupla con la imagen procesada y el texto reconocido
        """
        pass

    def calculate_distance(self, point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
        """
        Calcula la distancia euclidiana entre dos puntos

        Args:
            point1: Primera tupla (x, y)
            point2: Segunda tupla (x, y)

        Returns:
            Distancia entre los puntos
        """
        return math.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def calculate_angle(self, point1: Tuple[int, int], point2: Tuple[int, int], point3: Tuple[int, int]) -> float:
        """
        Calcula el ángulo entre tres puntos

        Args:
            point1: Primer punto
            point2: Punto central
            point3: Tercer punto

        Returns:
            Ángulo en grados
        """
        vector1 = (point1[0] - point2[0], point1[1] - point2[1])
        vector2 = (point3[0] - point2[0], point3[1] - point2[1])

        dot_product = vector1[0] * vector2[0] + vector1[1] * vector2[1]
        magnitude1 = math.sqrt(vector1[0] ** 2 + vector1[1] ** 2)
        magnitude2 = math.sqrt(vector2[0] ** 2 + vector2[1] ** 2)

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        cos_angle = dot_product / (magnitude1 * magnitude2)
        cos_angle = max(-1.0, min(1.0, cos_angle))  # Clamp para evitar errores numéricos

        return math.degrees(math.acos(cos_angle))

    def get_finger_states(self, hand_positions: List[List], tip_ids: List[int]) -> List[bool]:
        """
        Determina el estado de los dedos (levantados/bajados)

        Args:
            hand_positions: Posiciones de landmarks de la mano
            tip_ids: IDs de las puntas de los dedos

        Returns:
            Lista de booleanos indicando si cada dedo está levantado
        """
        finger_states = []

        for tip_id in tip_ids:
            if tip_id < len(hand_positions):
                tip_pos = hand_positions[tip_id]
                pip_pos = hand_positions[tip_id - 2]  # PIP joint

                # Un dedo está levantado si la punta está por encima de la articulación PIP
                finger_up = tip_pos[2] < pip_pos[2]
                finger_states.append(finger_up)

        return finger_states

    def draw_text(self, img: cv2.Mat, text: str, position: Tuple[int, int],
                  color: Tuple[int, int, int] = (255, 255, 255),
                  scale: float = 2, thickness: int = 3) -> cv2.Mat:
        """
        Dibuja texto en la imagen

        Args:
            img: Imagen de entrada
            text: Texto a dibujar
            position: Posición (x, y) del texto
            color: Color BGR del texto
            scale: Escala del texto
            thickness: Grosor del texto

        Returns:
            Imagen con texto dibujado
        """
        cv2.putText(img, text, position, cv2.FONT_HERSHEY_COMPLEX, scale, color, thickness)
        return img

    def draw_rectangle(self, img: cv2.Mat, top_left: Tuple[int, int],
                      bottom_right: Tuple[int, int],
                      color: Tuple[int, int, int] = (0, 255, 0),
                      thickness: int = 2) -> cv2.Mat:
        """
        Dibuja un rectángulo en la imagen

        Args:
            img: Imagen de entrada
            top_left: Esquina superior izquierda (x, y)
            bottom_right: Esquina inferior derecha (x, y)
            color: Color BGR del rectángulo
            thickness: Grosor del rectángulo

        Returns:
            Imagen con rectángulo dibujado
        """
        cv2.rectangle(img, top_left, bottom_right, color, thickness)
        return img

class BasicGestureRecognizer(GestureRecognizer):
    """
    Reconocedor de gestos básicos (saludos, expresiones simples)
    """

    def __init__(self):
        super().__init__("basic_gestures")
        self.gestures = {
            # Saludos y Cortesías
            "hola": self._recognize_hola,
            "adios": self._recognize_adios,
            "gracias": self._recognize_gracias,
            "por_favor": self._recognize_por_favor,
            
            # Preguntas Básicas
            "que": self._recognize_que,
            "quien": self._recognize_quien,
            "donde": self._recognize_donde,
            "como": self._recognize_como,
            
            # Familia
            "mama": self._recognize_mama,
            "papa": self._recognize_papa,
            "hijo": self._recognize_hijo,
            
            # Conceptos Simples y Adjetivos
            "si": self._recognize_si,
            "no": self._recognize_no,
            "bien": self._recognize_bien,
            "mal": self._recognize_mal,
            "casa": self._recognize_casa,
            "yo": self._recognize_yo,
            "comer": self._recognize_comer
        }

    def recognize(self, img: cv2.Mat, hand_positions: List[List]) -> Tuple[cv2.Mat, str]:
        """
        Reconoce gestos básicos
        """
        # Validar imagen de entrada
        if img is None:
            self.logger.error("Imagen de entrada es None")
            return img, ""
        
        if not isinstance(img, np.ndarray):
            self.logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
            return img, ""
        
        # Validar posiciones de manos
        if not hand_positions:
            return img, ""
        
        if not isinstance(hand_positions, list):
            self.logger.error(f"hand_positions no es una lista: {type(hand_positions)}")
            return img, ""
        
        # Validar que haya suficientes landmarks (reducido el requisito temporalmente)
        if len(hand_positions) < 3:
            self.logger.warning(f"Insuficientes landmarks: {len(hand_positions)} < 3")
            return img, ""

        recognized_text = ""

        # Probar cada gesto
        for gesture_name, gesture_func in self.gestures.items():
            try:
                result = gesture_func(hand_positions)
                if result:
                    recognized_text = result
                    self.logger.info(f"Gesto reconocido: {recognized_text}")
                    break
            except Exception as e:
                self.logger.warning(f"Error reconociendo gesto {gesture_name}: {e}")
                continue

        # Dibujar el texto reconocido
        if recognized_text:
            try:
                img = self.draw_text(img, recognized_text, (50, 100), (255, 0, 0), 2, 3)
            except Exception as e:
                self.logger.error(f"Error dibujando texto: {e}")

        return img, recognized_text

    def _recognize_hola(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Hola'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Hola": dedos índice, medio y anular levantados, pulgar hacia afuera
        if (finger_states[1] and finger_states[2] and finger_states[3] and
            not finger_states[0] and not finger_states[4]):

            # Verificar ángulo del pulgar
            thumb_tip = tuple(hand_positions[4][1:3])
            thumb_ip = tuple(hand_positions[3][1:3])
            index_tip = tuple(hand_positions[8][1:3])

            angle = self.calculate_angle(thumb_tip, thumb_ip, index_tip)
            if 35 <= angle <= 45:
                return "Hola"

        return None

    def _recognize_como_estas(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de '¿Cómo estás?' (dos manos)"""
        # Este gesto requiere dos manos - se maneja en el código principal
        return None

    def _recognize_yo(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Yo'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Yo": solo el dedo meñique levantado
        if (not any(finger_states[:4]) and finger_states[4] and
            hand_positions[4][1] > hand_positions[3][1]):  # Pulgar hacia afuera
            return "Yo"

        return None

    # Saludos y Cortesías
    def _recognize_adios(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Adiós'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Adiós": todos los dedos extendidos
        if all(finger_states):
            return "Adiós"

        return None

    def _recognize_gracias(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Gracias'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Gracias": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición de la mano (palma hacia el cuerpo)
            # Usamos la posición de la muñeca (landmark 0) y la punta del dedo medio (landmark 12)
            wrist = tuple(hand_positions[0][1:3])
            middle_tip = tuple(hand_positions[12][1:3])
            
            # Si la punta del dedo medio está más arriba que la muñeca, la palma está hacia el cuerpo
            if middle_tip[1] < wrist[1]:
                return "Gracias"

        return None

    def _recognize_por_favor(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Por favor'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Por favor": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición de la mano (palma contra el pecho)
            # Usamos la posición de la muñeca (landmark 0) y la punta del dedo medio (landmark 12)
            wrist = tuple(hand_positions[0][1:3])
            middle_tip = tuple(hand_positions[12][1:3])
            
            # Si la punta del dedo medio está más abajo que la muñeca, la palma está hacia afuera
            if middle_tip[1] > wrist[1]:
                return "Por favor"

        return None

    # Preguntas Básicas
    def _recognize_que(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Qué'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Qué": solo el dedo índice extendido
        if finger_states[1] and not any(finger_states[0:1]) and not any(finger_states[2:5]):
            return "Qué"

        return None

    def _recognize_quien(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Quién'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Quién": solo el dedo índice extendido
        if finger_states[1] and not any(finger_states[0:1]) and not any(finger_states[2:5]):
            # Verificar posición cerca de la boca (usando landmarks faciales aproximados)
            # Asumimos que la mano está cerca de la boca si está en la parte superior de la imagen
            wrist = tuple(hand_positions[0][1:3])
            index_tip = tuple(hand_positions[8][1:3])
            
            # Si la muñeca está en la parte superior de la imagen
            if wrist[1] < 150:  # Ajustar este valor según la resolución de la cámara
                return "Quién"

        return None

    def _recognize_donde(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Dónde'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Dónde": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición de la mano (palma hacia abajo)
            # Usamos la posición de la muñeca (landmark 0) y la punta del dedo medio (landmark 12)
            wrist = tuple(hand_positions[0][1:3])
            middle_tip = tuple(hand_positions[12][1:3])
            
            # Si la punta del dedo medio está más abajo que la muñeca, la palma está hacia abajo
            if middle_tip[1] > wrist[1]:
                return "Dónde"

        return None

    def _recognize_como(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Cómo'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Cómo": puño cerrado que se abre rápidamente
        # Simplificado: todos los dedos cerrados excepto el índice
        if finger_states[1] and not any(finger_states[0:1]) and not any(finger_states[2:5]):
            return "Cómo"

        return None

    # Familia
    def _recognize_mama(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Mamá'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Mamá": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición cerca de la mejilla
            # Usamos la posición de la muñeca (landmark 0)
            wrist = tuple(hand_positions[0][1:3])
            
            # Si la muñeca está en la parte superior izquierda de la imagen (mejilla izquierda)
            if wrist[0] < 200 and wrist[1] < 200:  # Ajustar estos valores según la resolución de la cámara
                return "Mamá"

        return None

    def _recognize_papa(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Papá'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Papá": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición cerca de la frente
            # Usamos la posición de la muñeca (landmark 0)
            wrist = tuple(hand_positions[0][1:3])
            
            # Si la muñeca está en la parte superior de la imagen (frente)
            if wrist[1] < 150:  # Ajustar este valor según la resolución de la cámara
                return "Papá"

        return None

    def _recognize_hijo(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Hijo/Hija'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Hijo/Hija": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición desde el pecho hacia afuera
            # Usamos la posición de la muñeca (landmark 0) y la punta del dedo medio (landmark 12)
            wrist = tuple(hand_positions[0][1:3])
            middle_tip = tuple(hand_positions[12][1:3])
            
            # Si la punta del dedo medio está más arriba que la muñeca (movimiento hacia afuera)
            if middle_tip[1] < wrist[1]:
                return "Hijo/Hija"

        return None

    # Conceptos Simples y Adjetivos
    def _recognize_si(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Sí'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Sí": todos los dedos cerrados (puño)
        if not any(finger_states):
            return "Sí"

        return None

    def _recognize_no(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'No'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "No": dedos índice, corazón y pulgar extendidos (forma de "C")
        if finger_states[1] and finger_states[2] and not any(finger_states[3:5]):
            return "No"

        return None

    def _recognize_bien(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Bien/Bueno'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Bien/Bueno": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición desde la barbilla hacia adelante
            # Usamos la posición de la muñeca (landmark 0) y la punta del dedo medio (landmark 12)
            wrist = tuple(hand_positions[0][1:3])
            middle_tip = tuple(hand_positions[12][1:3])
            
            # Si la punta del dedo medio está más arriba que la muñeca (movimiento hacia adelante)
            if middle_tip[1] < wrist[1]:
                return "Bien/Bueno"

        return None

    def _recognize_mal(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Mal/Malo'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Mal/Malo": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición del dorso de la mano contra la barbilla
            # Usamos la posición de la muñeca (landmark 0) y la punta del dedo medio (landmark 12)
            wrist = tuple(hand_positions[0][1:3])
            middle_tip = tuple(hand_positions[12][1:3])
            
            # Si la punta del dedo medio está más abajo que la muñeca (dorso de la mano)
            if middle_tip[1] > wrist[1]:
                return "Mal/Malo"

        return None

    def _recognize_casa(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Casa'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para "Casa": todos los dedos extendidos
        if all(finger_states):
            # Verificar posición formando un techo
            # Usamos la posición de la muñeca (landmark 0) y las puntas de los dedos
            wrist = tuple(hand_positions[0][1:3])
            index_tip = tuple(hand_positions[8][1:3])
            pinky_tip = tuple(hand_positions[20][1:3])
            
            # Si las puntas de los dedos están más arriba que la muñeca (forma de techo)
            if index_tip[1] < wrist[1] and pinky_tip[1] < wrist[1]:
                return "Casa"

        return None

    def _recognize_comer(self, hand_positions: List[List]) -> Optional[str]:
        """Reconoce el gesto de 'Comer'"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]

        # Calcular distancias desde la punta del pulgar a las otras puntas
        thumb_tip = tuple(hand_positions[4][1:3])
        distances = []

        for tip_id in tip_ids[1:]:
            finger_tip = tuple(hand_positions[tip_id][1:3])
            distance = self.calculate_distance(thumb_tip, finger_tip)
            distances.append(distance)

        # Si todas las distancias son pequeñas, es el gesto de "comer"
        if all(dist < DISTANCE_THRESHOLD for dist in distances):
            return "Comer"

        return None

class NumberGestureRecognizer(GestureRecognizer):
    """
    Reconocedor de gestos numéricos (0-9)
    """

    def __init__(self):
        super().__init__("number_gestures")

    def recognize(self, img: cv2.Mat, hand_positions: List[List]) -> Tuple[cv2.Mat, str]:
        """
        Reconoce números del 0 al 9
        """
        # Validar imagen de entrada
        if img is None:
            self.logger.error("Imagen de entrada es None")
            return img, ""
        
        if not isinstance(img, np.ndarray):
            self.logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
            return img, ""
        
        # Validar posiciones de manos
        if not hand_positions:
            return img, ""
        
        if not isinstance(hand_positions, list):
            self.logger.error(f"hand_positions no es una lista: {type(hand_positions)}")
            return img, ""
        
        # Validar que haya suficientes landmarks (reducido el requisito temporalmente)
        if len(hand_positions) < 3:
            self.logger.warning(f"Insuficientes landmarks: {len(hand_positions)} < 3")
            return img, ""

        try:
            number = self._recognize_number(hand_positions)

            if number is not None:
                text = str(number)
                try:
                    img = self.draw_text(img, text, (50, 100), (0, 255, 0), 3, 4)
                    self.logger.info(f"Número reconocido: {text}")
                except Exception as e:
                    self.logger.error(f"Error dibujando texto: {e}")
                return img, text

        except Exception as e:
            self.logger.error(f"Error reconociendo número: {e}")

        return img, ""

    def _recognize_number(self, hand_positions: List[List]) -> Optional[int]:
        """Reconoce el número basado en los dedos levantados"""
        if len(hand_positions) < 21:
            return None

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Contar dedos levantados (excepto pulgar)
        raised_fingers = sum(finger_states[1:5])

        # Lógica especial para números específicos
        thumb_tip = tuple(hand_positions[4][1:3])
        index_tip = tuple(hand_positions[8][1:3])
        middle_tip = tuple(hand_positions[12][1:3])
        ring_tip = tuple(hand_positions[16][1:3])
        pinky_tip = tuple(hand_positions[20][1:3])

        # Número 0: todos los dedos cerrados
        if raised_fingers == 0:
            return 0

        # Número 1: solo índice levantado
        elif (finger_states[1] and not any(finger_states[2:5])):
            return 1

        # Número 2: índice y medio levantados
        elif (finger_states[1] and finger_states[2] and not any(finger_states[3:5])):
            return 2

        # Número 3: índice, medio y anular levantados
        elif (finger_states[1] and finger_states[2] and finger_states[3] and not finger_states[4]):
            return 3

        # Número 4: todos los dedos levantados
        elif all(finger_states[1:5]):
            return 4

        # Número 5: todos los dedos levantados + pulgar hacia adentro
        elif all(finger_states) and hand_positions[4][1] < hand_positions[3][1]:
            return 5

        # Lógica adicional para números 6-9
        elif raised_fingers == 3:
            # Podría ser 6, 7, 8, o 9 dependiendo de la posición
            thumb_index_dist = self.calculate_distance(thumb_tip, index_tip)

            if thumb_index_dist < 30:  # Dedos muy juntos
                if finger_states[4]:  # Meñique levantado
                    return 9
                else:
                    return 6
            else:
                return 8

        elif raised_fingers == 2:
            # Podría ser 7 u 8
            if finger_states[1] and finger_states[2]:  # Índice y medio
                return 7

        return None

class AlphabetGestureRecognizer(GestureRecognizer):
    """
    Reconocedor de gestos alfabéticos (A-Z)
    """

    def __init__(self):
        super().__init__("alphabet_gestures")
        self.letters = {
            'A': self._recognize_A,
            'B': self._recognize_B,
            'C': self._recognize_C,
            'D': self._recognize_D,
            'E': self._recognize_E,
            'F': self._recognize_F,
            'G': self._recognize_G,
            'H': self._recognize_H,
            'I': self._recognize_I,
            'J': self._recognize_J,
            'K': self._recognize_K,
            'L': self._recognize_L,
            'M': self._recognize_M,
            'N': self._recognize_N,
            'Ñ': self._recognize_Ñ,
            'O': self._recognize_O,
            'P': self._recognize_P,
            'Q': self._recognize_Q,
            'R': self._recognize_R,
            'S': self._recognize_S,
            'T': self._recognize_T,
            'U': self._recognize_U,
            'V': self._recognize_V,
            'W': self._recognize_W,
            'X': self._recognize_X,
            'Y': self._recognize_Y,
            'Z': self._recognize_Z
        }

    def recognize(self, img: cv2.Mat, hand_positions: List[List]) -> Tuple[cv2.Mat, str]:
        """
        Reconoce letras del alfabeto
        """
        # Validar imagen de entrada
        if img is None:
            self.logger.error("Imagen de entrada es None")
            return img, ""
        
        if not isinstance(img, np.ndarray):
            self.logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
            return img, ""
        
        # Validar posiciones de manos
        if not hand_positions:
            return img, ""
        
        if not isinstance(hand_positions, list):
            self.logger.error(f"hand_positions no es una lista: {type(hand_positions)}")
            return img, ""
        
        # Validar que haya suficientes landmarks (reducido el requisito temporalmente)
        if len(hand_positions) < 3:
            self.logger.warning(f"Insuficientes landmarks: {len(hand_positions)} < 3")
            return img, ""

        recognized_letter = ""

        # Probar cada letra
        for letter, letter_func in self.letters.items():
            try:
                result = letter_func(hand_positions)
                if result:
                    recognized_letter = letter
                    self.logger.info(f"Letra reconocida: {recognized_letter}")
                    break
            except Exception as e:
                self.logger.warning(f"Error reconociendo letra {letter}: {e}")
                continue

        # Dibujar la letra reconocida
        if recognized_letter:
            try:
                img = self.draw_text(img, recognized_letter, (50, 100), (0, 0, 255), 3, 4)
            except Exception as e:
                self.logger.error(f"Error dibujando texto: {e}")

        return img, recognized_letter

    def _recognize_A(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'A'"""
        if len(hand_positions) < 21:
            return False

        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'A': pulgar e índice forman círculo, otros dedos cerrados
        thumb_tip = tuple(hand_positions[4][1:3])
        index_tip = tuple(hand_positions[8][1:3])

        distance = self.calculate_distance(thumb_tip, index_tip)

        return (distance < 40 and
                finger_states[1] and not any(finger_states[2:5]) and
                hand_positions[4][1] > hand_positions[3][1])

    def _recognize_B(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'B'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)
        return all(finger_states) and hand_positions[4][1] < hand_positions[3][1]

    def _recognize_C(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'C'"""
        tip_ids = [4, 8, 12, 16, 20]
        distances = []

        thumb_tip = tuple(hand_positions[4][1:3])
        for tip_id in tip_ids[1:]:
            finger_tip = tuple(hand_positions[tip_id][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return all(dist < 85 for dist in distances)

    def _recognize_D(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'D'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        distances = []
        thumb_tip = tuple(hand_positions[4][1:3])

        for i in [1, 2, 3]:
            finger_tip = tuple(hand_positions[tip_ids[i]][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return (finger_states[1] and
                all(dist < 80 for dist in distances) and
                hand_positions[4][1] > hand_positions[3][1])

    def _recognize_E(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'E'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        distances = []
        thumb_tip = tuple(hand_positions[4][1:3])

        for i in range(4):
            finger_tip = tuple(hand_positions[tip_ids[i]][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return (not any(finger_states) and
                all(dist < 60 for dist in distances[:3]) and
                hand_positions[4][1] < hand_positions[3][1])

    def _recognize_F(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'F'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        thumb_tip = tuple(hand_positions[4][1:3])
        index_tip = tuple(hand_positions[8][1:3])

        return (finger_states[1] and finger_states[2] and
                self.calculate_distance(thumb_tip, index_tip) < 40)

    def _recognize_G(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'G'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        thumb_tip = tuple(hand_positions[4][1:3])
        index_tip = tuple(hand_positions[8][1:3])

        return (finger_states[1] and
                self.calculate_distance(thumb_tip, index_tip) < 65 and
                hand_positions[4][1] > hand_positions[3][1])

    def _recognize_H(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'H'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        return (finger_states[1] and finger_states[2] and
                not finger_states[3] and not finger_states[4])

    def _recognize_I(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'I'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        distances = []
        thumb_tip = tuple(hand_positions[4][1:3])

        for i in range(4):
            finger_tip = tuple(hand_positions[tip_ids[i]][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return (all(dist < 60 for dist in distances) and
                finger_states[4])

    def _recognize_L(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'L'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        thumb_tip = tuple(hand_positions[4][1:3])
        index_tip = tuple(hand_positions[8][1:3])
        middle_tip = tuple(hand_positions[12][1:3])

        angle = self.calculate_angle(thumb_tip, index_tip, middle_tip)

        return (finger_states[1] and finger_states[2] and
                35 <= angle <= 45)

    def _recognize_O(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'O'"""
        tip_ids = [4, 8, 12, 16, 20]

        thumb_tip = tuple(hand_positions[4][1:3])
        distances = []

        for tip_id in tip_ids[1:]:
            finger_tip = tuple(hand_positions[tip_id][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return all(dist < 45 for dist in distances)

    def _recognize_U(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'U'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        distances = []
        thumb_tip = tuple(hand_positions[4][1:3])

        for i in [1, 2]:
            finger_tip = tuple(hand_positions[tip_ids[i]][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return (finger_states[1] and finger_states[2] and
                all(dist < 60 for dist in distances))

    def _recognize_V(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'V'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        distances = []
        thumb_tip = tuple(hand_positions[4][1:3])

        for i in [2, 3]:
            finger_tip = tuple(hand_positions[tip_ids[i]][1:3])
            distances.append(self.calculate_distance(thumb_tip, finger_tip))

        return (finger_states[1] and finger_states[2] and
                all(dist < 50 for dist in distances))

    def _recognize_W(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'W'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        thumb_tip = tuple(hand_positions[4][1:3])
        ring_tip = tuple(hand_positions[16][1:3])

        return (finger_states[1] and finger_states[2] and finger_states[3] and
                self.calculate_distance(thumb_tip, ring_tip) < 40)

    def _recognize_X(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'X'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        return (not any(finger_states) and
                hand_positions[8][2] > hand_positions[7][2] and
                hand_positions[8][2] < hand_positions[6][2])

    def _recognize_Y(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'Y'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        return (finger_states[1] and finger_states[3] and
                hand_positions[4][1] > hand_positions[3][1] and
                finger_states[4])

    def _recognize_J(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'J'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'J': forma de la "I" con movimiento de curva
        # Simplificado: solo el dedo meñique extendido
        return (not any(finger_states[:4]) and finger_states[4])

    def _recognize_K(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'K'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'K': dedos índice y medio extendidos y separados, pulgar entre ellos
        return (finger_states[1] and finger_states[2] and
                not any(finger_states[3:5]) and
                hand_positions[4][1] > hand_positions[3][1])

    def _recognize_M(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'M'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'M': tres dedos (índice, medio y anular) sobre el pulgar
        return (not any(finger_states) and
                hand_positions[8][2] < hand_positions[6][2] and
                hand_positions[12][2] < hand_positions[10][2] and
                hand_positions[16][2] < hand_positions[14][2])

    def _recognize_N(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'N'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'N': dos dedos (índice y medio) sobre el pulgar
        return (not any(finger_states) and
                hand_positions[8][2] < hand_positions[6][2] and
                hand_positions[12][2] < hand_positions[10][2])

    def _recognize_Ñ(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'Ñ'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'Ñ': forma de la "N" con movimiento lateral
        # Simplificado: dos dedos (índice y medio) sobre el pulgar
        return (not any(finger_states) and
                hand_positions[8][2] < hand_positions[6][2] and
                hand_positions[12][2] < hand_positions[10][2])

    def _recognize_P(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'P'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'P': similar a la "K" pero apuntando hacia abajo
        return (finger_states[1] and finger_states[2] and
                not any(finger_states[3:5]) and
                hand_positions[4][1] > hand_positions[3][1] and
                hand_positions[8][2] > hand_positions[6][2])

    def _recognize_Q(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'Q'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'Q': similar a la "G" pero apuntando hacia abajo
        thumb_tip = tuple(hand_positions[4][1:3])
        index_tip = tuple(hand_positions[8][1:3])

        return (finger_states[1] and
                self.calculate_distance(thumb_tip, index_tip) < 65 and
                hand_positions[4][1] > hand_positions[3][1] and
                hand_positions[8][2] > hand_positions[6][2])

    def _recognize_R(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'R'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'R': dedos índice y medio cruzados
        return (finger_states[1] and finger_states[2] and
                not any(finger_states[3:5]) and
                hand_positions[8][1] < hand_positions[12][1])

    def _recognize_S(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'S'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'S': puño cerrado con el pulgar sobre los otros dedos
        return (not any(finger_states) and
                hand_positions[4][2] < hand_positions[3][2])

    def _recognize_T(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'T'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'T': puño cerrado con el pulgar asomando entre el índice y el medio
        return (not any(finger_states) and
                hand_positions[4][1] > hand_positions[3][1] and
                hand_positions[4][1] < hand_positions[8][1])

    def _recognize_Z(self, hand_positions: List[List]) -> bool:
        """Reconoce la letra 'Z'"""
        tip_ids = [4, 8, 12, 16, 20]
        finger_states = self.get_finger_states(hand_positions, tip_ids)

        # Para 'Z': se dibuja una "Z" en el aire con el dedo índice
        # Simplificado: solo el dedo índice extendido
        return (finger_states[1] and not any(finger_states[0:1]) and not any(finger_states[2:5]))

class GestureRecognitionManager:
    """
    Gestor principal de reconocimiento de gestos
    Coordina diferentes tipos de reconocedores
    """

    def __init__(self):
        self.recognizers = {
            'basicos': BasicGestureRecognizer(),
            'numeros': NumberGestureRecognizer(),
            'alfabeticos': AlphabetGestureRecognizer()
        }
        self.logger = logging.getLogger(__name__)

    def recognize_gesture(self, img: cv2.Mat, hand_positions: List[List],
                         gesture_type: str = 'basicos') -> Tuple[cv2.Mat, str]:
        """
        Reconoce gestos usando el tipo especificado

        Args:
            img: Imagen de entrada
            hand_positions: Posiciones de landmarks de la mano
            gesture_type: Tipo de gesto a reconocer

        Returns:
            Tupla con la imagen procesada y el texto reconocido
        """
        # Validar imagen de entrada
        if img is None:
            self.logger.error("Imagen de entrada es None")
            return img, ""
        
        if not isinstance(img, np.ndarray):
            self.logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
            return img, ""
        
        # Validar tipo de gesto
        if not isinstance(gesture_type, str):
            self.logger.error(f"gesture_type no es una cadena: {type(gesture_type)}")
            return img, ""
        
        if gesture_type not in self.recognizers:
            self.logger.warning(f"Tipo de gesto desconocido: {gesture_type}")
            return img, ""

        try:
            recognizer = self.recognizers[gesture_type]
            return recognizer.recognize(img, hand_positions)
        except Exception as e:
            self.logger.error(f"Error en recognize_gesture para {gesture_type}: {e}")
            return img, ""

    def recognize_all_types(self, img: cv2.Mat, hand_positions: List[List]) -> Tuple[cv2.Mat, Dict[str, str]]:
        """
        Reconoce todos los tipos de gestos simultáneamente

        Args:
            img: Imagen de entrada
            hand_positions: Posiciones de landmarks de la mano (una sola mano)

        Returns:
            Tupla con la imagen procesada y diccionario con resultados
        """
        # Validar imagen de entrada
        if img is None:
            self.logger.error("Imagen de entrada es None")
            return img, {gesture_type: "" for gesture_type in self.recognizers}
        
        if not isinstance(img, np.ndarray):
            self.logger.error(f"Imagen de entrada no es un numpy array: {type(img)}")
            return img, {gesture_type: "" for gesture_type in self.recognizers}
        
        # Validar posiciones de manos
        if not hand_positions:
            return img, {gesture_type: "" for gesture_type in self.recognizers}
        
        if not isinstance(hand_positions, list):
            self.logger.error(f"hand_positions no es una lista: {type(hand_positions)}")
            return img, {gesture_type: "" for gesture_type in self.recognizers}
        
        # Validar que haya suficientes landmarks (reducido el requisito temporalmente)
        if len(hand_positions) < 3:
            self.logger.warning(f"Insuficientes landmarks: {len(hand_positions)} < 3")
            return img, {gesture_type: "" for gesture_type in self.recognizers}

        results = {}
        combined_img = img.copy()

        for gesture_type, recognizer in self.recognizers.items():
            try:
                img_copy, result = recognizer.recognize(img.copy(), hand_positions)
                results[gesture_type] = result
                combined_img = img_copy
            except Exception as e:
                self.logger.error(f"Error reconociendo {gesture_type}: {e}")
                results[gesture_type] = ""

        return combined_img, results

    def get_available_types(self) -> List[str]:
        """
        Obtiene los tipos de gestos disponibles

        Returns:
            Lista de tipos de gestos disponibles
        """
        return list(self.recognizers.keys())

    def add_recognizer(self, name: str, recognizer: GestureRecognizer):
        """
        Agrega un nuevo reconocedor

        Args:
            name: Nombre del reconocedor
            recognizer: Instancia del reconocedor
        """
        self.recognizers[name] = recognizer
        self.logger.info(f"Reconocedor {name} agregado")

    def remove_recognizer(self, name: str):
        """
        Elimina un reconocedor

        Args:
            name: Nombre del reconocedor a eliminar
        """
        if name in self.recognizers:
            del self.recognizers[name]
            self.logger.info(f"Reconocedor {name} eliminado")