"""
Pruebas unitarias para la aplicación de escritorio

Este módulo contiene pruebas unitarias para la aplicación de escritorio del traductor de señas,
probando la inicialización de componentes, el procesamiento de gestos y el manejo de eventos.

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import numpy as np
import cv2
import os
import sys
import time
from unittest.mock import patch, MagicMock

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Importar el módulo después de configurar el path
import front


class TestFrontApp(unittest.TestCase):
    """
    Clase de pruebas unitarias para la aplicación de escritorio
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Guardar el estado original de las variables globales
        self.original_globals = {
            'camera': front.camera,
            'hand_detector': front.hand_detector,
            'gesture_manager': front.gesture_manager
        }
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Restaurar el estado original de las variables globales
        for key, value in self.original_globals.items():
            setattr(front, key, value)
        
        # Liberar recursos si es necesario
        if front.camera is not None:
            front.release_resources()
    
    def test_initialize_components_success(self):
        """
        Prueba la inicialización exitosa de componentes
        """
        # Mockear las clases y funciones para evitar usar componentes reales
        with patch('front.VideoUtils') as mock_video_utils, \
             patch('front.HandDetector') as mock_hand_detector, \
             patch('front.GestureRecognitionManager') as mock_gesture_manager:
            
            # Configurar los mocks
            mock_camera = MagicMock()
            mock_video_utils.initialize_camera.return_value = mock_camera
            mock_detector_instance = MagicMock()
            mock_hand_detector.return_value = mock_detector_instance
            mock_manager_instance = MagicMock()
            mock_gesture_manager.return_value = mock_manager_instance
            
            # Llamar a la función
            result = front.initialize_components()
            
            # Verificar que se devolvió True
            self.assertTrue(result)
            
            # Verificar que se llamaron a las funciones correctas
            mock_video_utils.initialize_camera.assert_called_once()
            mock_hand_detector.assert_called_once()
            mock_gesture_manager.assert_called_once()
            
            # Verificar que las variables globales se establecieron correctamente
            self.assertEqual(front.camera, mock_camera)
            self.assertEqual(front.hand_detector, mock_detector_instance)
            self.assertEqual(front.gesture_manager, mock_manager_instance)
    
    def test_initialize_components_failure(self):
        """
        Prueba la inicialización fallida de componentes
        """
        # Mockear las clases y funciones para simular un error
        with patch('front.VideoUtils') as mock_video_utils:
            # Configurar el mock para simular un error
            mock_video_utils.initialize_camera.return_value = None
            
            # Llamar a la función
            result = front.initialize_components()
            
            # Verificar que se devolvió False
            self.assertFalse(result)
            
            # Verificar que se llamó a la función correcta
            mock_video_utils.initialize_camera.assert_called_once()
    
    def test_release_resources(self):
        """
        Prueba la liberación de recursos
        """
        # Mockear las clases y funciones para evitar liberar recursos reales
        with patch('front.VideoUtils') as mock_video_utils:
            # Establecer una cámara de prueba
            front.camera = MagicMock()
            
            # Llamar a la función
            front.release_resources()
            
            # Verificar que se llamó a la función correcta
            mock_video_utils.release_camera.assert_called_once_with(front.camera)
            
            # Verificar que las variables globales se establecieron correctamente
            self.assertIsNone(front.camera)
    
    def test_process_gesture_recognition_with_no_hand_positions(self):
        """
        Prueba el procesamiento de reconocimiento de gestos sin posiciones de manos
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Establecer un modo y gestor de prueba
        front.current_mode = 'basicos'
        front.gesture_manager = MagicMock()
        
        # Llamar a la función con una lista vacía
        result_image = front.process_gesture_recognition(test_image, [])
        
        # Verificar que se devolvió la imagen original
        self.assertTrue(np.array_equal(result_image, test_image))
        
        # Verificar que no se llamó al gestor de reconocimiento
        front.gesture_manager.recognize_gesture.assert_not_called()
    
    def test_process_gesture_recognition_with_basicos_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'basicos'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        front.current_mode = 'basicos'
        front.gesture_manager = MagicMock()
        front.gesture_manager.recognize_gesture.return_value = (test_image, 'Hola')
        front.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = front.process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        front.gesture_manager.recognize_gesture.assert_called_once_with(
            test_image, hand_positions, 'basicos'
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(front.recognition_results['basicos'], 'Hola')
    
    def test_process_gesture_recognition_with_numeros_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'numeros'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        front.current_mode = 'numeros'
        front.gesture_manager = MagicMock()
        front.gesture_manager.recognize_gesture.return_value = (test_image, '5')
        front.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = front.process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        front.gesture_manager.recognize_gesture.assert_called_once_with(
            test_image, hand_positions, 'numeros'
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(front.recognition_results['numeros'], '5')
    
    def test_process_gesture_recognition_with_alfabeticos_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'alfabeticos'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        front.current_mode = 'alfabeticos'
        front.gesture_manager = MagicMock()
        front.gesture_manager.recognize_gesture.return_value = (test_image, 'A')
        front.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = front.process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        front.gesture_manager.recognize_gesture.assert_called_once_with(
            test_image, hand_positions, 'alfabeticos'
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(front.recognition_results['alfabeticos'], 'A')
    
    def test_process_gesture_recognition_with_todos_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'todos'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        front.current_mode = 'todos'
        front.gesture_manager = MagicMock()
        front.gesture_manager.recognize_all_types.return_value = (
            test_image, 
            {'basicos': 'Hola', 'numeros': '5', 'alfabeticos': 'A'}
        )
        front.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = front.process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        front.gesture_manager.recognize_all_types.assert_called_once_with(
            test_image, hand_positions
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(front.recognition_results['basicos'], 'Hola')
        self.assertEqual(front.recognition_results['numeros'], '5')
        self.assertEqual(front.recognition_results['alfabeticos'], 'A')
    
    def test_process_gesture_recognition_with_exception(self):
        """
        Prueba el procesamiento de reconocimiento de gestos cuando ocurre una excepción
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        front.current_mode = 'basicos'
        front.gesture_manager = MagicMock()
        front.gesture_manager.recognize_gesture.side_effect = Exception("Test exception")
        front.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = front.process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se devolvió la imagen original
        self.assertTrue(np.array_equal(result_image, test_image))
        
        # Verificar que no se modificaron los resultados
        self.assertEqual(front.recognition_results['basicos'], '')
    
    @patch('cv2.waitKey')
    @patch('cv2.imshow')
    @patch('cv2.putText')
    def test_main_loop_with_basicos_mode(self, mock_put_text, mock_show, mock_wait_key):
        """
        Prueba el bucle principal en modo 'basicos'
        """
        # Mockear las clases y funciones para evitar usar componentes reales
        with patch('front.VideoUtils') as mock_video_utils, \
             patch('front.HandDetector') as mock_hand_detector, \
             patch('front.GestureRecognitionManager') as mock_gesture_manager, \
             patch('cv2.namedWindow'), \
             patch('cv2.resizeWindow'), \
             patch('time.sleep'), \
             patch('front.initialize_components') as mock_init, \
             patch('front.release_resources') as mock_release:
            
            # Configurar los mocks
            mock_camera = MagicMock()
            mock_video_utils.initialize_camera.return_value = mock_camera
            mock_video_utils.get_frame.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
            mock_detector_instance = MagicMock()
            mock_hand_detector.return_value = mock_detector_instance
            mock_detector_instance.find_hands.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), [])
            mock_manager_instance = MagicMock()
            mock_gesture_manager.return_value = mock_manager_instance
            mock_manager_instance.recognize_gesture.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), "Hola")
            mock_init.return_value = True
            mock_wait_key.return_value = 27  # Tecla ESC para salir
            
            # Llamar a la función main
            front.main()
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
            
            # Verificar que se llamó a release_resources
            mock_release.assert_called_once()
            
            # Verificar que se llamó a las funciones de OpenCV
            mock_show.assert_called()
            mock_wait_key.assert_called()
    
    @patch('cv2.waitKey')
    @patch('cv2.imshow')
    @patch('cv2.putText')
    def test_main_loop_with_mode_change(self, mock_put_text, mock_show, mock_wait_key):
        """
        Prueba el bucle principal con cambio de modo
        """
        # Mockear las clases y funciones para evitar usar componentes reales
        with patch('front.VideoUtils') as mock_video_utils, \
             patch('front.HandDetector') as mock_hand_detector, \
             patch('front.GestureRecognitionManager') as mock_gesture_manager, \
             patch('cv2.namedWindow'), \
             patch('cv2.resizeWindow'), \
             patch('time.sleep'), \
             patch('front.initialize_components') as mock_init, \
             patch('front.release_resources') as mock_release:
            
            # Configurar los mocks
            mock_camera = MagicMock()
            mock_video_utils.initialize_camera.return_value = mock_camera
            mock_video_utils.get_frame.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
            mock_detector_instance = MagicMock()
            mock_hand_detector.return_value = mock_detector_instance
            mock_detector_instance.find_hands.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), [])
            mock_manager_instance = MagicMock()
            mock_gesture_manager.return_value = mock_manager_instance
            mock_manager_instance.recognize_gesture.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), "Hola")
            mock_init.return_value = True
            
            # Simular secuencia de teclas: 2 (cambiar a números), luego ESC (salir)
            mock_wait_key.side_effect = [ord('2'), 27]
            
            # Llamar a la función main
            front.main()
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
            
            # Verificar que se llamó a release_resources
            mock_release.assert_called_once()
            
            # Verificar que se llamó a las funciones de OpenCV
            mock_show.assert_called()
            self.assertGreaterEqual(mock_wait_key.call_count, 2)
    
    @patch('cv2.waitKey')
    @patch('cv2.imshow')
    @patch('cv2.putText')
    def test_main_loop_with_camera_error(self, mock_put_text, mock_show, mock_wait_key):
        """
        Prueba el bucle principal cuando hay un error con la cámara
        """
        # Mockear las clases y funciones para simular un error
        with patch('front.VideoUtils') as mock_video_utils, \
             patch('front.HandDetector') as mock_hand_detector, \
             patch('front.GestureRecognitionManager') as mock_gesture_manager, \
             patch('cv2.namedWindow'), \
             patch('cv2.resizeWindow'), \
             patch('time.sleep'), \
             patch('front.initialize_components') as mock_init, \
             patch('front.release_resources') as mock_release:
            
            # Configurar los mocks
            mock_camera = MagicMock()
            mock_video_utils.initialize_camera.return_value = mock_camera
            # Simular error de cámara después de unos cuantos frames
            mock_video_utils.get_frame.side_effect = [
                (True, np.zeros((480, 640, 3), dtype=np.uint8)),
                (True, np.zeros((480, 640, 3), dtype=np.uint8)),
                (False, None)  # Error de cámara
            ]
            mock_detector_instance = MagicMock()
            mock_hand_detector.return_value = mock_detector_instance
            mock_detector_instance.find_hands.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), [])
            mock_manager_instance = MagicMock()
            mock_gesture_manager.return_value = mock_manager_instance
            mock_manager_instance.recognize_gesture.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), "Hola")
            mock_init.return_value = True
            mock_wait_key.return_value = 27  # Tecla ESC para salir
            
            # Llamar a la función main
            front.main()
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
            
            # Verificar que se llamó a release_resources
            mock_release.assert_called_once()
            
            # Verificar que se llamó a las funciones de OpenCV
            mock_show.assert_called()
            mock_wait_key.assert_called()
    
    @patch('sys.exit')
    def test_main_with_initialization_error(self, mock_exit):
        """
        Prueba la función main cuando falla la inicialización
        """
        # Mockear la función initialize_components para simular un error
        with patch('front.initialize_components') as mock_init:
            mock_init.return_value = False
            
            # Llamar a la función main
            front.main()
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
            
            # Verificar que se llamó a sys.exit
            mock_exit.assert_called_once_with(1)


if __name__ == '__main__':
    # Ejecutar las pruebas
    unittest.main()