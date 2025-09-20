"""
Pruebas unitarias para el módulo de configuración

Este módulo contiene pruebas unitarias para el módulo de configuración settings.py,
probando la carga de configuración, la validación de parámetros y el manejo de errores.

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import os
import sys
import tempfile
import yaml
from unittest.mock import patch, mock_open

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traductor_senas.config.settings import (
    get_config,
    validate_config,
    get_default_config,
    save_config,
    create_config_file,
    HAND_DETECTION_CONFIDENCE,
    HAND_TRACKING_CONFIDENCE,
    MAX_HANDS,
    DISTANCE_THRESHOLD,
    ANGLE_THRESHOLD,
    COLORS
)


class TestSettings(unittest.TestCase):
    """
    Clase de pruebas unitarias para el módulo de configuración
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Crear un archivo de configuración temporal
        self.temp_config = {
            'default_camera_index': 0,
            'camera_width': 640,
            'camera_height': 480,
            'hand_detection_confidence': 0.7,
            'hand_tracking_confidence': 0.5,
            'max_hands': 2,
            'distance_threshold': 50,
            'angle_threshold': 45,
            'flask_host': '0.0.0.0',
            'flask_port': 5000,
            'flask_debug': False,
            'colors': {
                'text': (0, 255, 0),
                'highlight': (0, 0, 255),
                'background': (0, 0, 0)
            }
        }
        
        # Crear un archivo temporal
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False)
        yaml.dump(self.temp_config, self.temp_file)
        self.temp_file_path = self.temp_file.name
        self.temp_file.close()
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Eliminar el archivo temporal
        if os.path.exists(self.temp_file_path):
            os.unlink(self.temp_file_path)
    
    def test_get_config_with_existing_file(self):
        """
        Prueba la carga de configuración con un archivo existente
        """
        # Mockear la función _get_config_file_path para devolver el archivo temporal
        with patch('traductor_senas.config.settings._get_config_file_path', return_value=self.temp_file_path):
            # Llamar a la función
            config = get_config()
            
            # Verificar que se devolvió la configuración correcta
            self.assertEqual(config['default_camera_index'], 0)
            self.assertEqual(config['camera_width'], 640)
            self.assertEqual(config['camera_height'], 480)
            self.assertEqual(config['hand_detection_confidence'], 0.7)
            self.assertEqual(config['hand_tracking_confidence'], 0.5)
            self.assertEqual(config['max_hands'], 2)
            self.assertEqual(config['distance_threshold'], 50)
            self.assertEqual(config['angle_threshold'], 45)
            self.assertEqual(config['flask_host'], '0.0.0.0')
            self.assertEqual(config['flask_port'], 5000)
            self.assertEqual(config['flask_debug'], False)
            self.assertEqual(config['colors']['text'], (0, 255, 0))
            self.assertEqual(config['colors']['highlight'], (0, 0, 255))
            self.assertEqual(config['colors']['background'], (0, 0, 0))
    
    def test_get_config_with_nonexistent_file(self):
        """
        Prueba la carga de configuración con un archivo inexistente
        """
        # Mockear la función _get_config_file_path para devolver un archivo inexistente
        with patch('traductor_senas.config.settings._get_config_file_path', return_value='nonexistent_file.yaml'):
            # Mockear la función get_default_config
            with patch('traductor_senas.config.settings.get_default_config') as mock_get_default:
                mock_get_default.return_value = self.temp_config
                
                # Llamar a la función
                config = get_config()
                
                # Verificar que se llamó a get_default_config
                mock_get_default.assert_called_once()
                
                # Verificar que se devolvió la configuración por defecto
                self.assertEqual(config, self.temp_config)
    
    def test_get_config_with_invalid_yaml(self):
        """
        Prueba la carga de configuración con un archivo YAML inválido
        """
        # Crear un archivo YAML inválido
        with open(self.temp_file_path, 'w') as f:
            f.write("invalid: yaml: content: [")
        
        # Mockear la función _get_config_file_path para devolver el archivo inválido
        with patch('traductor_senas.config.settings._get_config_file_path', return_value=self.temp_file_path):
            # Mockear la función get_default_config
            with patch('traductor_senas.config.settings.get_default_config') as mock_get_default:
                mock_get_default.return_value = self.temp_config
                
                # Llamar a la función
                config = get_config()
                
                # Verificar que se llamó a get_default_config
                mock_get_default.assert_called_once()
                
                # Verificar que se devolvió la configuración por defecto
                self.assertEqual(config, self.temp_config)
    
    def test_validate_config_with_valid_config(self):
        """
        Prueba la validación de una configuración válida
        """
        # Llamar a la función con una configuración válida
        result = validate_config(self.temp_config)
        
        # Verificar que se devolvió True
        self.assertTrue(result)
    
    def test_validate_config_with_invalid_camera_index(self):
        """
        Prueba la validación de una configuración con índice de cámara inválido
        """
        # Crear una configuración con índice de cámara inválido
        invalid_config = self.temp_config.copy()
        invalid_config['default_camera_index'] = -1
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_camera_width(self):
        """
        Prueba la validación de una configuración con ancho de cámara inválido
        """
        # Crear una configuración con ancho de cámara inválido
        invalid_config = self.temp_config.copy()
        invalid_config['camera_width'] = -1
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_camera_height(self):
        """
        Prueba la validación de una configuración con alto de cámara inválido
        """
        # Crear una configuración con alto de cámara inválido
        invalid_config = self.temp_config.copy()
        invalid_config['camera_height'] = -1
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_detection_confidence(self):
        """
        Prueba la validación de una configuración con confianza de detección inválida
        """
        # Crear una configuración con confianza de detección inválida
        invalid_config = self.temp_config.copy()
        invalid_config['hand_detection_confidence'] = 1.5  # Fuera del rango [0, 1]
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_tracking_confidence(self):
        """
        Prueba la validación de una configuración con confianza de seguimiento inválida
        """
        # Crear una configuración con confianza de seguimiento inválida
        invalid_config = self.temp_config.copy()
        invalid_config['hand_tracking_confidence'] = -0.5  # Fuera del rango [0, 1]
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_max_hands(self):
        """
        Prueba la validación de una configuración con número máximo de manos inválido
        """
        # Crear una configuración con número máximo de manos inválido
        invalid_config = self.temp_config.copy()
        invalid_config['max_hands'] = 0  # Debe ser al menos 1
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_distance_threshold(self):
        """
        Prueba la validación de una configuración con umbral de distancia inválido
        """
        # Crear una configuración con umbral de distancia inválido
        invalid_config = self.temp_config.copy()
        invalid_config['distance_threshold'] = -1  # Debe ser positivo
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_angle_threshold(self):
        """
        Prueba la validación de una configuración con umbral de ángulo inválido
        """
        # Crear una configuración con umbral de ángulo inválido
        invalid_config = self.temp_config.copy()
        invalid_config['angle_threshold'] = 200  # Debe estar entre 0 y 180
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_validate_config_with_invalid_flask_port(self):
        """
        Prueba la validación de una configuración con puerto de Flask inválido
        """
        # Crear una configuración con puerto de Flask inválido
        invalid_config = self.temp_config.copy()
        invalid_config['flask_port'] = 70000  # Fuera del rango [0, 65535]
        
        # Llamar a la función
        result = validate_config(invalid_config)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_get_default_config(self):
        """
        Prueba la obtención de la configuración por defecto
        """
        # Llamar a la función
        config = get_default_config()
        
        # Verificar que se devolvió una configuración
        self.assertIsInstance(config, dict)
        
        # Verificar que la configuración tiene todas las claves esperadas
        expected_keys = [
            'default_camera_index', 'camera_width', 'camera_height',
            'hand_detection_confidence', 'hand_tracking_confidence', 'max_hands',
            'distance_threshold', 'angle_threshold',
            'flask_host', 'flask_port', 'flask_debug', 'colors'
        ]
        
        for key in expected_keys:
            self.assertIn(key, config)
        
        # Verificar que los valores son válidos
        self.assertIsInstance(config['default_camera_index'], int)
        self.assertGreaterEqual(config['default_camera_index'], 0)
        
        self.assertIsInstance(config['camera_width'], int)
        self.assertGreater(config['camera_width'], 0)
        
        self.assertIsInstance(config['camera_height'], int)
        self.assertGreater(config['camera_height'], 0)
        
        self.assertIsInstance(config['hand_detection_confidence'], float)
        self.assertGreaterEqual(config['hand_detection_confidence'], 0)
        self.assertLessEqual(config['hand_detection_confidence'], 1)
        
        self.assertIsInstance(config['hand_tracking_confidence'], float)
        self.assertGreaterEqual(config['hand_tracking_confidence'], 0)
        self.assertLessEqual(config['hand_tracking_confidence'], 1)
        
        self.assertIsInstance(config['max_hands'], int)
        self.assertGreater(config['max_hands'], 0)
        
        self.assertIsInstance(config['distance_threshold'], (int, float))
        self.assertGreater(config['distance_threshold'], 0)
        
        self.assertIsInstance(config['angle_threshold'], (int, float))
        self.assertGreaterEqual(config['angle_threshold'], 0)
        self.assertLessEqual(config['angle_threshold'], 180)
        
        self.assertIsInstance(config['flask_host'], str)
        
        self.assertIsInstance(config['flask_port'], int)
        self.assertGreaterEqual(config['flask_port'], 0)
        self.assertLessEqual(config['flask_port'], 65535)
        
        self.assertIsInstance(config['flask_debug'], bool)
        
        self.assertIsInstance(config['colors'], dict)
        self.assertIn('text', config['colors'])
        self.assertIn('highlight', config['colors'])
        self.assertIn('background', config['colors'])
    
    def test_save_config(self):
        """
        Prueba el guardado de la configuración
        """
        # Crear un archivo temporal para guardar la configuración
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            temp_file_path = temp_file.name
        
        try:
            # Llamar a la función
            save_config(self.temp_config, temp_file_path)
            
            # Verificar que el archivo se creó
            self.assertTrue(os.path.exists(temp_file_path))
            
            # Cargar la configuración desde el archivo
            with open(temp_file_path, 'r') as f:
                loaded_config = yaml.safe_load(f)
            
            # Verificar que la configuración cargada es igual a la guardada
            self.assertEqual(loaded_config, self.temp_config)
        
        finally:
            # Eliminar el archivo temporal
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    def test_create_config_file(self):
        """
        Prueba la creación de un archivo de configuración
        """
        # Crear un directorio temporal
        with tempfile.TemporaryDirectory() as temp_dir:
            config_file_path = os.path.join(temp_dir, 'config.yaml')
            
            # Llamar a la función
            result = create_config_file(config_file_path)
            
            # Verificar que se devolvió True
            self.assertTrue(result)
            
            # Verificar que el archivo se creó
            self.assertTrue(os.path.exists(config_file_path))
            
            # Cargar la configuración desde el archivo
            with open(config_file_path, 'r') as f:
                loaded_config = yaml.safe_load(f)
            
            # Verificar que la configuración cargada es válida
            self.assertTrue(validate_config(loaded_config))
    
    def test_create_config_file_with_existing_file(self):
        """
        Prueba la creación de un archivo de configuración cuando el archivo ya existe
        """
        # Llamar a la función con un archivo que ya existe
        result = create_config_file(self.temp_file_path)
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_create_config_file_with_invalid_path(self):
        """
        Prueba la creación de un archivo de configuración con una ruta inválida
        """
        # Llamar a la función con una ruta inválida
        result = create_config_file('/invalid/path/config.yaml')
        
        # Verificar que se devolvió False
        self.assertFalse(result)
    
    def test_constants(self):
        """
        Prueba que las constantes tienen los valores esperados
        """
        # Verificar que las constantes tienen los valores esperados
        self.assertIsInstance(HAND_DETECTION_CONFIDENCE, float)
        self.assertGreaterEqual(HAND_DETECTION_CONFIDENCE, 0)
        self.assertLessEqual(HAND_DETECTION_CONFIDENCE, 1)
        
        self.assertIsInstance(HAND_TRACKING_CONFIDENCE, float)
        self.assertGreaterEqual(HAND_TRACKING_CONFIDENCE, 0)
        self.assertLessEqual(HAND_TRACKING_CONFIDENCE, 1)
        
        self.assertIsInstance(MAX_HANDS, int)
        self.assertGreater(MAX_HANDS, 0)
        
        self.assertIsInstance(DISTANCE_THRESHOLD, (int, float))
        self.assertGreater(DISTANCE_THRESHOLD, 0)
        
        self.assertIsInstance(ANGLE_THRESHOLD, (int, float))
        self.assertGreaterEqual(ANGLE_THRESHOLD, 0)
        self.assertLessEqual(ANGLE_THRESHOLD, 180)
        
        self.assertIsInstance(COLORS, dict)
        self.assertIn('text', COLORS)
        self.assertIn('highlight', COLORS)
        self.assertIn('background', COLORS)
        
        # Verificar que los colores son tuplas de 3 elementos
        for color_name, color_value in COLORS.items():
            self.assertIsInstance(color_value, tuple)
            self.assertEqual(len(color_value), 3)
            for component in color_value:
                self.assertIsInstance(component, int)
                self.assertGreaterEqual(component, 0)
                self.assertLessEqual(component, 255)


if __name__ == '__main__':
    # Ejecutar las pruebas
    unittest.main()