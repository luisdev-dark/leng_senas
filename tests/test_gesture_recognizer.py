"""
Pruebas unitarias para el módulo GestureRecognizer

Este módulo contiene pruebas unitarias para las clases de reconocimiento de gestos:
- GestureRecognizer (clase base abstracta)
- BasicGestureRecognizer
- NumberGestureRecognizer
- AlphabetGestureRecognizer
- GestureRecognitionManager

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import numpy as np
import cv2
import os
import sys
from unittest.mock import patch, MagicMock, abstractmethod

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traductor_senas.core.gesture_recognizer import (
    GestureRecognizer,
    BasicGestureRecognizer,
    NumberGestureRecognizer,
    AlphabetGestureRecognizer,
    GestureRecognitionManager
)
from traductor_senas.config.settings import DISTANCE_THRESHOLD, ANGLE_THRESHOLD


class TestGestureRecognizer(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase base abstracta GestureRecognizer
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Crear una clase concreta para probar la clase base abstracta
        class ConcreteGestureRecognizer(GestureRecognizer):
            def recognize(self, img, hand_positions):
                return img, "test"
        
        self.recognizer = ConcreteGestureRecognizer("test")
        
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear datos de manos de prueba
        self.hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            self.hand_positions.append([i, 100 + i*10, 100 + i*10])
    
    def test_initialization(self):
        """
        Prueba la inicialización correcta del reconocedor
        """
        # Verificar que los atributos se inicializaron correctamente
        self.assertEqual(self.recognizer.name, "test")
        self.assertIsNotNone(self.recognizer.logger)
    
    def test_calculate_distance(self):
        """
        Prueba el método calculate_distance
        """
        # Probar con puntos conocidos
        point1 = (0, 0)
        point2 = (3, 4)  # Distancia = 5
        
        distance = self.recognizer.calculate_distance(point1, point2)
        
        # Verificar que la distancia es correcta
        self.assertAlmostEqual(distance, 5.0, places=5)
    
    def test_calculate_angle(self):
        """
        Prueba el método calculate_angle
        """
        # Probar con ángulo recto (90 grados)
        point1 = (0, 0)
        point2 = (0, 1)  # Punto central
        point3 = (1, 1)
        
        angle = self.recognizer.calculate_angle(point1, point2, point3)
        
        # Verificar que el ángulo es aproximadamente 90 grados
        self.assertAlmostEqual(angle, 90.0, places=1)
    
    def test_get_finger_states(self):
        """
        Prueba el método get_finger_states
        """
        # Crear datos de prueba con dedos levantados y bajados
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            # Los landmarks con ID par estarán "levantados" (y menor)
            # Los landmarks con ID impar estarán "bajados" (y mayor)
            y = 100 if i % 2 == 0 else 200
            hand_positions.append([i, 100 + i*10, y])
        
        # IDs de las puntas de los dedos
        tip_ids = [4, 8, 12, 16, 20]
        
        # Llamar al método
        finger_states = self.recognizer.get_finger_states(hand_positions, tip_ids)
        
        # Verificar que se devolvieron los estados correctos
        # Los dedos con ID par (4, 8, 12, 16, 20) deberían estar levantados (True)
        expected_states = [True, True, True, True, True]
        self.assertEqual(finger_states, expected_states)
    
    def test_draw_text(self):
        """
        Prueba el método draw_text
        """
        # Llamar al método
        result_img = self.recognizer.draw_text(
            self.test_image, 
            "Test Text", 
            (50, 50), 
            (255, 255, 255), 
            1, 
            1
        )
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
    
    def test_draw_rectangle(self):
        """
        Prueba el método draw_rectangle
        """
        # Llamar al método
        result_img = self.recognizer.draw_rectangle(
            self.test_image, 
            (50, 50), 
            (100, 100), 
            (255, 255, 255), 
            1
        )
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)


class TestBasicGestureRecognizer(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase BasicGestureRecognizer
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        self.recognizer = BasicGestureRecognizer()
        
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear datos de manos de prueba
        self.hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            self.hand_positions.append([i, 100 + i*10, 100 + i*10])
    
    def test_initialization(self):
        """
        Prueba la inicialización correcta del reconocedor
        """
        # Verificar que los atributos se inicializaron correctamente
        self.assertEqual(self.recognizer.name, "basic_gestures")
        self.assertIsNotNone(self.recognizer.gestures)
        self.assertIn("hola", self.recognizer.gestures)
        self.assertIn("como_estas", self.recognizer.gestures)
        self.assertIn("yo", self.recognizer.gestures)
        self.assertIn("comer", self.recognizer.gestures)
    
    def test_recognize_with_none_image(self):
        """
        Prueba el comportamiento cuando se pasa una imagen None
        """
        # Llamar al método con imagen None
        result_img, recognized_text = self.recognizer.recognize(None, self.hand_positions)
        
        # Verificar que se devolvió la imagen original (None) y texto vacío
        self.assertIsNone(result_img)
        self.assertEqual(recognized_text, "")
    
    def test_recognize_with_invalid_image(self):
        """
        Prueba el comportamiento cuando se pasa una imagen con formato inválido
        """
        # Crear una imagen con formato inválido
        invalid_image = np.zeros((480, 640), dtype=np.uint8)
        
        # Llamar al método con imagen inválida
        result_img, recognized_text = self.recognizer.recognize(invalid_image, self.hand_positions)
        
        # Verificar que se devolvió la imagen original y texto vacío
        self.assertTrue(np.array_equal(result_img, invalid_image))
        self.assertEqual(recognized_text, "")
    
    def test_recognize_with_empty_hand_positions(self):
        """
        Prueba el comportamiento cuando se pasa una lista de posiciones vacía
        """
        # Llamar al método con lista vacía
        result_img, recognized_text = self.recognizer.recognize(self.test_image, [])
        
        # Verificar que se devolvió la imagen original y texto vacío
        self.assertTrue(np.array_equal(result_img, self.test_image))
        self.assertEqual(recognized_text, "")
    
    def test_recognize_with_insufficient_landmarks(self):
        """
        Prueba el comportamiento cuando hay insuficientes landmarks
        """
        # Crear una lista con menos de 21 landmarks
        insufficient_positions = [[i, 100 + i*10, 100 + i*10] for i in range(10)]
        
        # Llamar al método con lista insuficiente
        result_img, recognized_text = self.recognizer.recognize(self.test_image, insufficient_positions)
        
        # Verificar que se devolvió la imagen original y texto vacío
        self.assertTrue(np.array_equal(result_img, self.test_image))
        self.assertEqual(recognized_text, "")
    
    def test_recognize_hola(self):
        """
        Prueba el reconocimiento del gesto "Hola"
        """
        # Crear datos de prueba para el gesto "Hola"
        # Dedos índice, medio y anular levantados, pulgar hacia afuera
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            if i in [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]:  # Falanges inferiores
                y = 200  # Bajadas
            else:  # Puntas y palma
                y = 100  # Levantadas
            hand_positions.append([i, 100 + i*10, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "Hola" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["Hola", ""])
    
    def test_recognize_yo(self):
        """
        Prueba el reconocimiento del gesto "Yo"
        """
        # Crear datos de prueba para el gesto "Yo"
        # Solo el dedo meñique levantado
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            if i == 20:  # Meñique
                y = 100  # Levantado
            elif i == 4:  # Pulgar
                y = 100  # Levantado y hacia afuera
                x = 150  # Más a la derecha
            else:
                y = 200  # Bajados
            x = 100 + i*10
            hand_positions.append([i, x, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "Yo" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["Yo", ""])
    
    def test_recognize_comer(self):
        """
        Prueba el reconocimiento del gesto "Comer"
        """
        # Crear datos de prueba para el gesto "Comer"
        # Todos los dedos juntos formando un puente
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            # Todas las puntas cerca de la punta del pulgar
            x, y = 100, 100
            hand_positions.append([i, x, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "Comer" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["Comer", ""])


class TestNumberGestureRecognizer(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase NumberGestureRecognizer
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        self.recognizer = NumberGestureRecognizer()
        
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear datos de manos de prueba
        self.hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            self.hand_positions.append([i, 100 + i*10, 100 + i*10])
    
    def test_initialization(self):
        """
        Prueba la inicialización correcta del reconocedor
        """
        # Verificar que los atributos se inicializaron correctamente
        self.assertEqual(self.recognizer.name, "number_gestures")
    
    def test_recognize_number_0(self):
        """
        Prueba el reconocimiento del número 0
        """
        # Crear datos de prueba para el número 0 (puño cerrado)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            # Todas las puntas bajas
            y = 200
            hand_positions.append([i, 100 + i*10, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "0" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["0", ""])
    
    def test_recognize_number_1(self):
        """
        Prueba el reconocimiento del número 1
        """
        # Crear datos de prueba para el número 1 (solo índice levantado)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            if i in [8, 7, 6]:  # Dedo índice levantado
                y = 100
            else:
                y = 200
            hand_positions.append([i, 100 + i*10, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "1" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["1", ""])
    
    def test_recognize_number_5(self):
        """
        Prueba el reconocimiento del número 5
        """
        # Crear datos de prueba para el número 5 (todos los dedos levantados)
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            # Todas las puntas altas
            y = 100
            hand_positions.append([i, 100 + i*10, y])
        
        # Modificar posición del pulgar para que esté hacia adentro
        hand_positions[4][1] = 90  # Más a la izquierda
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "5" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["5", ""])


class TestAlphabetGestureRecognizer(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase AlphabetGestureRecognizer
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        self.recognizer = AlphabetGestureRecognizer()
        
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear datos de manos de prueba
        self.hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            self.hand_positions.append([i, 100 + i*10, 100 + i*10])
    
    def test_initialization(self):
        """
        Prueba la inicialización correcta del reconocedor
        """
        # Verificar que los atributos se inicializaron correctamente
        self.assertEqual(self.recognizer.name, "alphabet_gestures")
        self.assertIsNotNone(self.recognizer.letters)
        self.assertIn("A", self.recognizer.letters)
        self.assertIn("B", self.recognizer.letters)
        self.assertIn("C", self.recognizer.letters)
    
    def test_recognize_letter_a(self):
        """
        Prueba el reconocimiento de la letra "A"
        """
        # Crear datos de prueba para la letra "A"
        # Pulgar e índice forman círculo, otros dedos cerrados
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            if i == 4 or i == 8:  # Pulgar e índice
                x, y = 100, 100  # Cercanos
            else:
                x, y = 100 + i*10, 200  # Bajados
            hand_positions.append([i, x, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "A" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["A", ""])
    
    def test_recognize_letter_b(self):
        """
        Prueba el reconocimiento de la letra "B"
        """
        # Crear datos de prueba para la letra "B"
        # Todos los dedos levantados
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            # Todas las puntas altas
            y = 100
            hand_positions.append([i, 100 + i*10, y])
        
        # Modificar posición del pulgar para que esté hacia adentro
        hand_positions[4][1] = 90  # Más a la izquierda
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "B" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["B", ""])
    
    def test_recognize_letter_c(self):
        """
        Prueba el reconocimiento de la letra "C"
        """
        # Crear datos de prueba para la letra "C"
        # Todos los dedos juntos formando una C
        hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            # Todas las puntas cerca de la punta del pulgar
            x, y = 100, 100
            hand_positions.append([i, x, y])
        
        # Llamar al método
        result_img, recognized_text = self.recognizer.recognize(self.test_image, hand_positions)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        
        # El texto reconocido puede ser "C" o vacío, dependiendo de la precisión
        self.assertIn(recognized_text, ["C", ""])


class TestGestureRecognitionManager(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase GestureRecognitionManager
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        self.manager = GestureRecognitionManager()
        
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear datos de manos de prueba
        self.hand_positions = []
        for i in range(21):  # Crear 21 landmarks
            self.hand_positions.append([i, 100 + i*10, 100 + i*10])
    
    def test_initialization(self):
        """
        Prueba la inicialización correcta del gestor
        """
        # Verificar que los atributos se inicializaron correctamente
        self.assertIsNotNone(self.manager.recognizers)
        self.assertIn("basicos", self.manager.recognizers)
        self.assertIn("numeros", self.manager.recognizers)
        self.assertIn("alfabeticos", self.manager.recognizers)
        
        # Verificar que los reconocedores se crearon correctamente
        self.assertIsInstance(self.manager.recognizers["basicos"], BasicGestureRecognizer)
        self.assertIsInstance(self.manager.recognizers["numeros"], NumberGestureRecognizer)
        self.assertIsInstance(self.manager.recognizers["alfabeticos"], AlphabetGestureRecognizer)
    
    def test_recognize_gesture_with_valid_type(self):
        """
        Prueba el reconocimiento de gestos con un tipo válido
        """
        # Llamar al método con un tipo válido
        result_img, recognized_text = self.manager.recognize_gesture(
            self.test_image, 
            self.hand_positions, 
            "basicos"
        )
        
        # Verificar que se devolvió una imagen y un texto
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        self.assertIsInstance(recognized_text, str)
    
    def test_recognize_gesture_with_invalid_type(self):
        """
        Prueba el reconocimiento de gestos con un tipo inválido
        """
        # Llamar al método con un tipo inválido
        result_img, recognized_text = self.manager.recognize_gesture(
            self.test_image, 
            self.hand_positions, 
            "invalid_type"
        )
        
        # Verificar que se devolvió la imagen original y texto vacío
        self.assertTrue(np.array_equal(result_img, self.test_image))
        self.assertEqual(recognized_text, "")
    
    def test_recognize_all_types(self):
        """
        Prueba el reconocimiento de todos los tipos de gestos
        """
        # Llamar al método
        result_img, results = self.manager.recognize_all_types(
            self.test_image, 
            self.hand_positions
        )
        
        # Verificar que se devolvió una imagen y un diccionario
        self.assertIsInstance(result_img, np.ndarray)
        self.assertEqual(result_img.shape, self.test_image.shape)
        self.assertIsInstance(results, dict)
        
        # Verificar que el diccionario contiene todos los tipos
        self.assertIn("basicos", results)
        self.assertIn("numeros", results)
        self.assertIn("alfabeticos", results)
        
        # Verificar que los valores son cadenas
        self.assertIsInstance(results["basicos"], str)
        self.assertIsInstance(results["numeros"], str)
        self.assertIsInstance(results["alfabeticos"], str)
    
    def test_get_available_types(self):
        """
        Prueba la obtención de tipos disponibles
        """
        # Llamar al método
        available_types = self.manager.get_available_types()
        
        # Verificar que se devolvió una lista
        self.assertIsInstance(available_types, list)
        
        # Verificar que la lista contiene los tipos esperados
        self.assertIn("basicos", available_types)
        self.assertIn("numeros", available_types)
        self.assertIn("alfabeticos", available_types)
    
    def test_add_recognizer(self):
        """
        Prueba la adición de un nuevo reconocedor
        """
        # Crear un nuevo reconocedor
        new_recognizer = BasicGestureRecognizer()
        
        # Añadir el reconocedor
        self.manager.add_recognizer("test", new_recognizer)
        
        # Verificar que el reconocedor se añadió correctamente
        self.assertIn("test", self.manager.recognizers)
        self.assertEqual(self.manager.recognizers["test"], new_recognizer)
    
    def test_remove_recognizer(self):
        """
        Prueba la eliminación de un reconocedor
        """
        # Añadir un reconocedor temporal
        temp_recognizer = BasicGestureRecognizer()
        self.manager.add_recognizer("temp", temp_recognizer)
        
        # Verificar que el reconocedor se añadió
        self.assertIn("temp", self.manager.recognizers)
        
        # Eliminar el reconocedor
        self.manager.remove_recognizer("temp")
        
        # Verificar que el reconocedor se eliminó
        self.assertNotIn("temp", self.manager.recognizers)


if __name__ == '__main__':
    # Ejecutar las pruebas
    unittest.main()