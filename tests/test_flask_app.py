"""
Pruebas unitarias para la aplicación Flask

Este módulo contiene pruebas unitarias para la aplicación Flask del traductor de señas,
probando las rutas, la inicialización de componentes y el manejo de errores.

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import numpy as np
import cv2
import os
import sys
import json
import tempfile
from unittest.mock import patch, MagicMock

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask_app import app, initialize_components, release_resources, process_gesture_recognition


class TestFlaskApp(unittest.TestCase):
    """
    Clase de pruebas unitarias para la aplicación Flask
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Crear un cliente de prueba para la aplicación Flask
        app.config['TESTING'] = True
        app.config['WTF_CSRF_ENABLED'] = False
        self.client = app.test_client()
        
        # Guardar el estado original de las variables globales
        self.original_globals = {
            'camera': app.camera,
            'hand_detector': app.hand_detector,
            'gesture_manager': app.gesture_manager,
            'current_mode': app.current_mode,
            'recognition_results': app.recognition_results,
            'is_processing': app.is_processing
        }
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Restaurar el estado original de las variables globales
        for key, value in self.original_globals.items():
            setattr(app, key, value)
        
        # Liberar recursos si es necesario
        if app.camera is not None:
            release_resources()
    
    def test_index_route(self):
        """
        Prueba la ruta principal ('/')
        """
        # Hacer una petición GET a la ruta principal
        response = self.client.get('/')
        
        # Verificar que la respuesta es exitosa
        self.assertEqual(response.status_code, 200)
        
        # Verificar que la respuesta contiene el HTML esperado
        self.assertIn(b'<!DOCTYPE html>', response.data)
        self.assertIn(b'Traductor de Se\xc3\xb1as', response.data)  # Codificación UTF-8 para "Señas"
    
    def test_start_basicos_route(self):
        """
        Prueba la ruta '/start-basicos'
        """
        # Mockear la función initialize_components para evitar usar una cámara real
        with patch('flask_app.initialize_components') as mock_init:
            mock_init.return_value = True
            
            # Hacer una petición GET a la ruta
            response = self.client.get('/start-basicos')
            
            # Verificar que la respuesta es exitosa
            self.assertEqual(response.status_code, 200)
            
            # Verificar que la respuesta es JSON
            self.assertEqual(response.content_type, 'application/json')
            
            # Verificar el contenido del JSON
            data = json.loads(response.data)
            self.assertEqual(data['status'], 'success')
            self.assertEqual(data['mode'], 'basicos')
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
    
    def test_start_basicos_route_with_initialization_error(self):
        """
        Prueba la ruta '/start-basicos' cuando falla la inicialización
        """
        # Mockear la función initialize_components para simular un error
        with patch('flask_app.initialize_components') as mock_init:
            mock_init.return_value = False
            
            # Hacer una petición GET a la ruta
            response = self.client.get('/start-basicos')
            
            # Verificar que la respuesta es exitosa
            self.assertEqual(response.status_code, 200)
            
            # Verificar que la respuesta es JSON
            self.assertEqual(response.content_type, 'application/json')
            
            # Verificar el contenido del JSON
            data = json.loads(response.data)
            self.assertEqual(data['status'], 'error')
            self.assertIn('message', data)
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
    
    def test_start_numeros_route(self):
        """
        Prueba la ruta '/start-numeros'
        """
        # Mockear la función initialize_components para evitar usar una cámara real
        with patch('flask_app.initialize_components') as mock_init:
            mock_init.return_value = True
            
            # Hacer una petición GET a la ruta
            response = self.client.get('/start-numeros')
            
            # Verificar que la respuesta es exitosa
            self.assertEqual(response.status_code, 200)
            
            # Verificar que la respuesta es JSON
            self.assertEqual(response.content_type, 'application/json')
            
            # Verificar el contenido del JSON
            data = json.loads(response.data)
            self.assertEqual(data['status'], 'success')
            self.assertEqual(data['mode'], 'numeros')
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
    
    def test_start_alfabeticos_route(self):
        """
        Prueba la ruta '/start-alfabeticos'
        """
        # Mockear la función initialize_components para evitar usar una cámara real
        with patch('flask_app.initialize_components') as mock_init:
            mock_init.return_value = True
            
            # Hacer una petición GET a la ruta
            response = self.client.get('/start-alfabeticos')
            
            # Verificar que la respuesta es exitosa
            self.assertEqual(response.status_code, 200)
            
            # Verificar que la respuesta es JSON
            self.assertEqual(response.content_type, 'application/json')
            
            # Verificar el contenido del JSON
            data = json.loads(response.data)
            self.assertEqual(data['status'], 'success')
            self.assertEqual(data['mode'], 'alfabeticos')
            
            # Verificar que se llamó a initialize_components
            mock_init.assert_called_once()
    
    def test_stop_camera_route(self):
        """
        Prueba la ruta '/stop-camera'
        """
        # Mockear la función release_resources para evitar liberar recursos reales
        with patch('flask_app.release_resources') as mock_release:
            # Hacer una petición GET a la ruta
            response = self.client.get('/stop-camera')
            
            # Verificar que la respuesta es exitosa
            self.assertEqual(response.status_code, 200)
            
            # Verificar que la respuesta es JSON
            self.assertEqual(response.content_type, 'application/json')
            
            # Verificar el contenido del JSON
            data = json.loads(response.data)
            self.assertEqual(data['status'], 'success')
            self.assertEqual(data['message'], 'Cámara detenida')
            
            # Verificar que se llamó a release_resources
            mock_release.assert_called_once()
    
    def test_get_dates_route(self):
        """
        Prueba la ruta '/get-dates'
        """
        # Establecer un modo y resultados de prueba
        app.current_mode = 'basicos'
        app.recognition_results = {'basicos': 'Hola', 'numeros': '', 'alfabeticos': ''}
        
        # Hacer una petición GET a la ruta
        response = self.client.get('/get-dates')
        
        # Verificar que la respuesta es exitosa
        self.assertEqual(response.status_code, 200)
        
        # Verificar que la respuesta es JSON
        self.assertEqual(response.content_type, 'application/json')
        
        # Verificar el contenido del JSON
        data = json.loads(response.data)
        self.assertEqual(data['dates'], 'Hola')
    
    def test_get_dates_route_with_no_results(self):
        """
        Prueba la ruta '/get-dates' cuando no hay resultados
        """
        # Establecer un modo y resultados de prueba
        app.current_mode = 'basicos'
        app.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Hacer una petición GET a la ruta
        response = self.client.get('/get-dates')
        
        # Verificar que la respuesta es exitosa
        self.assertEqual(response.status_code, 200)
        
        # Verificar que la respuesta es JSON
        self.assertEqual(response.content_type, 'application/json')
        
        # Verificar el contenido del JSON
        data = json.loads(response.data)
        self.assertEqual(data['dates'], '')
    
    def test_get_results_route(self):
        """
        Prueba la ruta '/get-results'
        """
        # Establecer resultados de prueba
        app.recognition_results = {'basicos': 'Hola', 'numeros': '5', 'alfabeticos': 'A'}
        
        # Hacer una petición GET a la ruta
        response = self.client.get('/get-results')
        
        # Verificar que la respuesta es exitosa
        self.assertEqual(response.status_code, 200)
        
        # Verificar que la respuesta es JSON
        self.assertEqual(response.content_type, 'application/json')
        
        # Verificar el contenido del JSON
        data = json.loads(response.data)
        self.assertEqual(data['basicos'], 'Hola')
        self.assertEqual(data['numeros'], '5')
        self.assertEqual(data['alfabeticos'], 'A')
    
    def test_video_feed_route_with_uninitialized_components(self):
        """
        Prueba la ruta '/video-feed' cuando los componentes no están inicializados
        """
        # Asegurar que los componentes no estén inicializados
        app.camera = None
        app.hand_detector = None
        app.gesture_manager = None
        
        # Hacer una petición GET a la ruta
        response = self.client.get('/video-feed')
        
        # Verificar que la respuesta es un error
        self.assertEqual(response.status_code, 200)
        
        # Verificar que la respuesta es JSON
        self.assertEqual(response.content_type, 'application/json')
        
        # Verificar el contenido del JSON
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'error')
        self.assertIn('message', data)
    
    def test_404_error_handler(self):
        """
        Prueba el manejador de errores 404
        """
        # Hacer una petición a una ruta que no existe
        response = self.client.get('/nonexistent-route')
        
        # Verificar que la respuesta es un error 404
        self.assertEqual(response.status_code, 404)
        
        # Verificar que la respuesta es JSON
        self.assertEqual(response.content_type, 'application/json')
        
        # Verificar el contenido del JSON
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'error')
        self.assertEqual(data['message'], 'Página no encontrada')
    
    def test_500_error_handler(self):
        """
        Prueba el manejador de errores 500
        """
        # Mockear una ruta que lance una excepción
        @app.route('/test-error')
        def test_error():
            raise Exception("Test exception")
        
        # Hacer una petición a la ruta que lanza una excepción
        response = self.client.get('/test-error')
        
        # Verificar que la respuesta es un error 500
        self.assertEqual(response.status_code, 500)
        
        # Verificar que la respuesta es JSON
        self.assertEqual(response.content_type, 'application/json')
        
        # Verificar el contenido del JSON
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'error')
        self.assertEqual(data['message'], 'Error interno del servidor')
        
        # Eliminar la ruta de prueba
        app.url_map._rules.clear()
        app.view_functions.clear()


class TestFlaskAppFunctions(unittest.TestCase):
    """
    Clase de pruebas unitarias para las funciones de la aplicación Flask
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Guardar el estado original de las variables globales
        self.original_globals = {
            'camera': app.camera,
            'hand_detector': app.hand_detector,
            'gesture_manager': app.gesture_manager,
            'current_mode': app.current_mode,
            'recognition_results': app.recognition_results,
            'is_processing': app.is_processing
        }
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Restaurar el estado original de las variables globales
        for key, value in self.original_globals.items():
            setattr(app, key, value)
        
        # Liberar recursos si es necesario
        if app.camera is not None:
            release_resources()
    
    def test_initialize_components_success(self):
        """
        Prueba la inicialización exitosa de componentes
        """
        # Mockear las clases y funciones para evitar usar componentes reales
        with patch('flask_app.VideoUtils') as mock_video_utils, \
             patch('flask_app.HandDetector') as mock_hand_detector, \
             patch('flask_app.GestureRecognitionManager') as mock_gesture_manager:
            
            # Configurar los mocks
            mock_camera = MagicMock()
            mock_video_utils.initialize_camera.return_value = mock_camera
            mock_detector_instance = MagicMock()
            mock_hand_detector.return_value = mock_detector_instance
            mock_manager_instance = MagicMock()
            mock_gesture_manager.return_value = mock_manager_instance
            
            # Llamar a la función
            result = initialize_components()
            
            # Verificar que se devolvió True
            self.assertTrue(result)
            
            # Verificar que se llamaron a las funciones correctas
            mock_video_utils.initialize_camera.assert_called_once()
            mock_hand_detector.assert_called_once()
            mock_gesture_manager.assert_called_once()
            
            # Verificar que las variables globales se establecieron correctamente
            self.assertEqual(app.camera, mock_camera)
            self.assertEqual(app.hand_detector, mock_detector_instance)
            self.assertEqual(app.gesture_manager, mock_manager_instance)
    
    def test_initialize_components_failure(self):
        """
        Prueba la inicialización fallida de componentes
        """
        # Mockear las clases y funciones para simular un error
        with patch('flask_app.VideoUtils') as mock_video_utils:
            # Configurar el mock para simular un error
            mock_video_utils.initialize_camera.return_value = None
            
            # Llamar a la función
            result = initialize_components()
            
            # Verificar que se devolvió False
            self.assertFalse(result)
            
            # Verificar que se llamó a la función correcta
            mock_video_utils.initialize_camera.assert_called_once()
    
    def test_release_resources(self):
        """
        Prueba la liberación de recursos
        """
        # Mockear las clases y funciones para evitar liberar recursos reales
        with patch('flask_app.VideoUtils') as mock_video_utils:
            # Establecer una cámara de prueba
            app.camera = MagicMock()
            app.is_processing = True
            
            # Llamar a la función
            release_resources()
            
            # Verificar que se llamó a la función correcta
            mock_video_utils.release_camera.assert_called_once_with(app.camera)
            
            # Verificar que las variables globales se establecieron correctamente
            self.assertIsNone(app.camera)
            self.assertFalse(app.is_processing)
    
    def test_process_gesture_recognition_with_no_hand_positions(self):
        """
        Prueba el procesamiento de reconocimiento de gestos sin posiciones de manos
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Establecer un modo de prueba
        app.current_mode = 'basicos'
        app.gesture_manager = MagicMock()
        
        # Llamar a la función con una lista vacía
        result_image = process_gesture_recognition(test_image, [])
        
        # Verificar que se devolvió la imagen original
        self.assertTrue(np.array_equal(result_image, test_image))
        
        # Verificar que no se llamó al gestor de reconocimiento
        app.gesture_manager.recognize_gesture.assert_not_called()
    
    def test_process_gesture_recognition_with_basicos_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'basicos'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        app.current_mode = 'basicos'
        app.gesture_manager = MagicMock()
        app.gesture_manager.recognize_gesture.return_value = (test_image, 'Hola')
        app.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        app.gesture_manager.recognize_gesture.assert_called_once_with(
            test_image, hand_positions, 'basicos'
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(app.recognition_results['basicos'], 'Hola')
    
    def test_process_gesture_recognition_with_numeros_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'numeros'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        app.current_mode = 'numeros'
        app.gesture_manager = MagicMock()
        app.gesture_manager.recognize_gesture.return_value = (test_image, '5')
        app.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        app.gesture_manager.recognize_gesture.assert_called_once_with(
            test_image, hand_positions, 'numeros'
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(app.recognition_results['numeros'], '5')
    
    def test_process_gesture_recognition_with_alfabeticos_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'alfabeticos'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        app.current_mode = 'alfabeticos'
        app.gesture_manager = MagicMock()
        app.gesture_manager.recognize_gesture.return_value = (test_image, 'A')
        app.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        app.gesture_manager.recognize_gesture.assert_called_once_with(
            test_image, hand_positions, 'alfabeticos'
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(app.recognition_results['alfabeticos'], 'A')
    
    def test_process_gesture_recognition_with_todos_mode(self):
        """
        Prueba el procesamiento de reconocimiento de gestos en modo 'todos'
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        app.current_mode = 'todos'
        app.gesture_manager = MagicMock()
        app.gesture_manager.recognize_all_types.return_value = (
            test_image, 
            {'basicos': 'Hola', 'numeros': '5', 'alfabeticos': 'A'}
        )
        app.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se llamó al gestor de reconocimiento con los parámetros correctos
        app.gesture_manager.recognize_all_types.assert_called_once_with(
            test_image, hand_positions
        )
        
        # Verificar que se actualizaron los resultados
        self.assertEqual(app.recognition_results['basicos'], 'Hola')
        self.assertEqual(app.recognition_results['numeros'], '5')
        self.assertEqual(app.recognition_results['alfabeticos'], 'A')
    
    def test_process_gesture_recognition_with_exception(self):
        """
        Prueba el procesamiento de reconocimiento de gestos cuando ocurre una excepción
        """
        # Crear una imagen de prueba
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Crear posiciones de manos de prueba
        hand_positions = [[i, 100 + i*10, 100 + i*10] for i in range(21)]
        
        # Establecer un modo y gestor de prueba
        app.current_mode = 'basicos'
        app.gesture_manager = MagicMock()
        app.gesture_manager.recognize_gesture.side_effect = Exception("Test exception")
        app.recognition_results = {'basicos': '', 'numeros': '', 'alfabeticos': ''}
        
        # Llamar a la función
        result_image = process_gesture_recognition(test_image, hand_positions)
        
        # Verificar que se devolvió la imagen original
        self.assertTrue(np.array_equal(result_image, test_image))
        
        # Verificar que no se modificaron los resultados
        self.assertEqual(app.recognition_results['basicos'], '')


if __name__ == '__main__':
    # Ejecutar las pruebas
    unittest.main()