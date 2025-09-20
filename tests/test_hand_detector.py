"""
Pruebas unitarias para el módulo HandDetector

Este módulo contiene pruebas unitarias para la clase HandDetector,
que se encarga de detectar manos en imágenes y extraer sus landmarks.

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import numpy as np
import cv2
import os
import sys
from unittest.mock import patch, MagicMock

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traductor_senas.core.hand_detector import HandDetector
from traductor_senas.config.settings import HAND_DETECTION_CONFIDENCE, HAND_TRACKING_CONFIDENCE, MAX_HANDS


class TestHandDetector(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase HandDetector
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Crear una instancia de HandDetector para las pruebas
        self.detector = HandDetector(
            mode=False,
            max_hands=MAX_HANDS,
            detection_confidence=HAND_DETECTION_CONFIDENCE,
            tracking_confidence=HAND_TRACKING_CONFIDENCE
        )
        
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear una imagen de prueba con formato inválido
        self.invalid_image = np.zeros((480, 640), dtype=np.uint8)
        
        # Cargar una imagen real para pruebas (si existe)
        self.real_image_path = os.path.join(os.path.dirname(__file__), 'test_data', 'hand_image.jpg')
        self.real_image = None
        if os.path.exists(self.real_image_path):
            self.real_image = cv2.imread(self.real_image_path)
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Liberar recursos del detector
        self.detector.cleanup()
    
    def test_initialization(self):
        """
        Prueba la inicialización correcta del detector
        """
        # Verificar que los atributos se inicializaron correctamente
        self.assertEqual(self.detector.mode, False)
        self.assertEqual(self.detector.max_hands, MAX_HANDS)
        self.assertEqual(self.detector.detection_confidence, HAND_DETECTION_CONFIDENCE)
        self.assertEqual(self.detector.tracking_confidence, HAND_TRACKING_CONFIDENCE)
        
        # Verificar que los objetos de MediaPipe se crearon correctamente
        self.assertIsNotNone(self.detector.mp_hands)
        self.assertIsNotNone(self.detector.hands)
        self.assertIsNotNone(self.detector.mp_draw)
    
    def test_find_hands_with_none_image(self):
        """
        Prueba el comportamiento cuando se pasa una imagen None
        """
        # Llamar al método con imagen None
        result_img, hand_positions = self.detector.find_hands(None)
        
        # Verificar que se devolvió la imagen original (None) y una lista vacía
        self.assertIsNone(result_img)
        self.assertEqual(hand_positions, [])
    
    def test_find_hands_with_invalid_image(self):
        """
        Prueba el comportamiento cuando se pasa una imagen con formato inválido
        """
        # Llamar al método con imagen inválida
        result_img, hand_positions = self.detector.find_hands(self.invalid_image)
        
        # Verificar que se devolvió la imagen original y una lista vacía
        self.assertTrue(np.array_equal(result_img, self.invalid_image))
        self.assertEqual(hand_positions, [])
    
    def test_find_hands_with_empty_image(self):
        """
        Prueba el comportamiento con una imagen válida pero sin manos
        """
        # Llamar al método con imagen vacía
        result_img, hand_positions = self.detector.find_hands(self.test_image)
        
        # Verificar que se devolvió la imagen procesada y una lista vacía
        self.assertEqual(result_img.shape, self.test_image.shape)
        self.assertEqual(hand_positions, [])
    
    def test_find_positions_with_no_results(self):
        """
        Prueba el método find_positions cuando no hay resultados
        """
        # Llamar al método sin resultados previos
        hand_positions = self.detector.find_positions(self.test_image)
        
        # Verificar que se devolvió una lista vacía
        self.assertEqual(hand_positions, [])
    
    def test_get_hand_bounding_box_with_empty_list(self):
        """
        Prueba el método get_hand_bounding_box con una lista vacía
        """
        # Llamar al método con lista vacía
        bbox = self.detector.get_hand_bounding_box([])
        
        # Verificar que se devolvió None
        self.assertIsNone(bbox)
    
    def test_get_hand_bounding_box_with_valid_data(self):
        """
        Prueba el método get_hand_bounding_box con datos válidos
        """
        # Crear datos de prueba
        hand_positions = [
            [0, 100, 100],  # landmark 0
            [1, 150, 150],  # landmark 1
            [2, 200, 200]   # landmark 2
        ]
        
        # Llamar al método
        bbox = self.detector.get_hand_bounding_box(hand_positions)
        
        # Verificar que se devolvió el bounding box correcto
        self.assertEqual(bbox, (100, 100, 200, 200))
    
    def test_get_finger_tips_with_empty_list(self):
        """
        Prueba el método get_finger_tips con una lista vacía
        """
        # Llamar al método con lista vacía
        finger_tips = self.detector.get_finger_tips([])
        
        # Verificar que se devolvió una lista vacía
        self.assertEqual(finger_tips, [])
    
    def test_get_finger_tips_with_valid_data(self):
        """
        Prueba el método get_finger_tips con datos válidos
        """
        # Crear datos de prueba (solo algunos landmarks)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            hand_positions.append([i, 100 + i*10, 100 + i*10])
        
        # Llamar al método
        finger_tips = self.detector.get_finger_tips(hand_positions)
        
        # Verificar que se devolvieron las 5 puntas de los dedos
        self.assertEqual(len(finger_tips), 5)
        
        # Verificar que las coordenadas son correctas (IDs: 4, 8, 12, 16, 20)
        expected_tips = [
            (100 + 4*10, 100 + 4*10),  # ID 4
            (100 + 8*10, 100 + 8*10),  # ID 8
            (100 + 12*10, 100 + 12*10), # ID 12
            (100 + 16*10, 100 + 16*10), # ID 16
            (100 + 20*10, 100 + 20*10)  # ID 20
        ]
        
        self.assertEqual(finger_tips, expected_tips)
    
    def test_get_hand_center_with_empty_list(self):
        """
        Prueba el método get_hand_center con una lista vacía
        """
        # Llamar al método con lista vacía
        center = self.detector.get_hand_center([])
        
        # Verificar que se devolvió None
        self.assertIsNone(center)
    
    def test_get_hand_center_with_valid_data(self):
        """
        Prueba el método get_hand_center con datos válidos
        """
        # Crear datos de prueba
        hand_positions = [
            [0, 100, 100],  # landmark 0
            [1, 200, 200],  # landmark 1
            [2, 300, 300]   # landmark 2
        ]
        
        # Llamar al método
        center = self.detector.get_hand_center(hand_positions)
        
        # Verificar que se devolvió el centro correcto
        # (100+200+300)/3 = 200, (100+200+300)/3 = 200
        self.assertEqual(center, (200, 200))
    
    def test_calculate_distance(self):
        """
        Prueba el método calculate_distance
        """
        # Probar con puntos conocidos
        point1 = (0, 0)
        point2 = (3, 4)  # Distancia = 5
        
        distance = self.detector.calculate_distance(point1, point2)
        
        # Verificar que la distancia es correcta
        self.assertAlmostEqual(distance, 5.0, places=5)
    
    def test_is_hand_open_with_empty_list(self):
        """
        Prueba el método is_hand_open con una lista vacía
        """
        # Llamar al método con lista vacía
        is_open = self.detector.is_hand_open([])
        
        # Verificar que se devolvió False
        self.assertFalse(is_open)
    
    def test_is_hand_open_with_closed_hand(self):
        """
        Prueba el método is_hand_open con una mano cerrada
        """
        # Crear datos de prueba (puntas de dedos cercanas)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            hand_positions.append([i, 100, 100])  # Todas las puntas en el mismo punto
        
        # Llamar al método con umbral bajo
        is_open = self.detector.is_hand_open(hand_positions, threshold=1.0)
        
        # Verificar que se devolvió False (mano cerrada)
        self.assertFalse(is_open)
    
    def test_is_hand_open_with_open_hand(self):
        """
        Prueba el método is_hand_open con una mano abierta
        """
        # Crear datos de prueba (puntas de dedos separadas)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            hand_positions.append([i, 100 + i*50, 100 + i*50])  # Puntas separadas
        
        # Llamar al método con umbral alto
        is_open = self.detector.is_hand_open(hand_positions, threshold=10.0)
        
        # Verificar que se devolvió True (mano abierta)
        self.assertTrue(is_open)
    
    def test_get_hand_orientation_with_empty_list(self):
        """
        Prueba el método get_hand_orientation con una lista vacía
        """
        # Llamar al método con lista vacía
        orientation = self.detector.get_hand_orientation([])
        
        # Verificar que se devolvió 'Unknown'
        self.assertEqual(orientation, 'Unknown')
    
    def test_get_hand_orientation_with_left_hand(self):
        """
        Prueba el método get_hand_orientation con una mano izquierda
        """
        # Crear datos de prueba (pulgar a la izquierda del meñique)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            hand_positions.append([i, 100, 100])  # Todas las puntas en el mismo punto
        
        # Modificar posición del pulgar (ID 4) y meñique (ID 20)
        hand_positions[4] = [4, 90, 100]  # Pulgar a la izquierda
        hand_positions[20] = [20, 110, 100]  # Meñique a la derecha
        
        # Llamar al método
        orientation = self.detector.get_hand_orientation(hand_positions)
        
        # Verificar que se devolvió 'Left'
        self.assertEqual(orientation, 'Left')
    
    def test_get_hand_orientation_with_right_hand(self):
        """
        Prueba el método get_hand_orientation con una mano derecha
        """
        # Crear datos de prueba (pulgar a la derecha del meñique)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            hand_positions.append([i, 100, 100])  # Todas las puntas en el mismo punto
        
        # Modificar posición del pulgar (ID 4) y meñique (ID 20)
        hand_positions[4] = [4, 110, 100]  # Pulgar a la derecha
        hand_positions[20] = [20, 90, 100]  # Meñique a la izquierda
        
        # Llamar al método
        orientation = self.detector.get_hand_orientation(hand_positions)
        
        # Verificar que se devolvió 'Right'
        self.assertEqual(orientation, 'Right')
    
    def test_cleanup(self):
        """
        Prueba el método cleanup
        """
        # Llamar al método cleanup
        self.detector.cleanup()
        
        # Verificar que se llamó al método close de MediaPipe
        # (No hay una forma directa de verificar esto sin mock)
        # Pero al menos verificamos que no se lanza una excepción
        self.assertTrue(True)
    
    def test_context_manager(self):
        """
        Prueba el soporte para context manager
        """
        # Usar el detector como context manager
        with HandDetector() as detector:
            # Verificar que se creó una instancia
            self.assertIsInstance(detector, HandDetector)
            
            # Realizar una operación simple
            result_img, hand_positions = detector.find_hands(self.test_image)
            
            # Verificar que se devolvió una imagen y una lista
            self.assertEqual(result_img.shape, self.test_image.shape)
            self.assertIsInstance(hand_positions, list)
        
        # Verificar que se llamó al método cleanup al salir del contexto
        # (No hay una forma directa de verificar esto sin mock)
        # Pero al menos verificamos que no se lanza una excepción
        self.assertTrue(True)


if __name__ == '__main__':
    # Ejecutar las pruebas
    unittest.main()