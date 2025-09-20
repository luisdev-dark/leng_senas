"""
Pruebas unitarias para el módulo helpers

Este módulo contiene pruebas unitarias para las clases de utilidades:
- VideoUtils
- ImageUtils
- LoggingUtils

Autor: Equipo de desarrollo del traductor de señas
Versión: 2.0
Fecha: Septiembre 2023
"""

import unittest
import numpy as np
import cv2
import os
import sys
import logging
import tempfile
from unittest.mock import patch, MagicMock, mock_open

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traductor_senas.utils.helpers import VideoUtils, ImageUtils, LoggingUtils


class TestVideoUtils(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase VideoUtils
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Crear un archivo de video temporal para las pruebas
        self.temp_video = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
        self.temp_video_path = self.temp_video.name
        self.temp_video.close()
        
        # Crear un video de prueba
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.temp_video_path, fourcc, 20.0, (640, 480))
        
        # Escribir algunos frames
        for _ in range(10):
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            out.write(frame)
        
        out.release()
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Eliminar el archivo temporal
        if os.path.exists(self.temp_video_path):
            os.unlink(self.temp_video_path)
    
    def test_initialize_camera_with_valid_index(self):
        """
        Prueba la inicialización de la cámara con un índice válido
        """
        # Mockear cv2.VideoCapture para evitar usar una cámara real
        with patch('cv2.VideoCapture') as mock_capture:
            # Configurar el mock
            mock_camera = MagicMock()
            mock_camera.isOpened.return_value = True
            mock_camera.get.side_effect = lambda prop: {
                cv2.CAP_PROP_FRAME_WIDTH: 640,
                cv2.CAP_PROP_FRAME_HEIGHT: 480,
                cv2.CAP_PROP_FPS: 30
            }.get(prop, 0)
            mock_capture.return_value = mock_camera
            
            # Llamar al método
            camera = VideoUtils.initialize_camera(0, 640, 480)
            
            # Verificar que se llamó a cv2.VideoCapture con el índice correcto
            mock_capture.assert_called_once_with(0)
            
            # Verificar que se configuraron las propiedades correctas
            mock_camera.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 640)
            mock_camera.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            mock_camera.set.assert_any_call(cv2.CAP_PROP_FPS, 30)
            
            # Verificar que se devolvió el objeto de la cámara
            self.assertEqual(camera, mock_camera)
    
    def test_initialize_camera_with_invalid_index(self):
        """
        Prueba la inicialización de la cámara con un índice inválido
        """
        # Mockear cv2.VideoCapture para simular un error
        with patch('cv2.VideoCapture') as mock_capture:
            # Configurar el mock para simular que no se pudo abrir la cámara
            mock_camera = MagicMock()
            mock_camera.isOpened.return_value = False
            mock_capture.return_value = mock_camera
            
            # Llamar al método
            camera = VideoUtils.initialize_camera(999, 640, 480)
            
            # Verificar que se llamó a cv2.VideoCapture con el índice correcto
            mock_capture.assert_called_once_with(999)
            
            # Verificar que se devolvió None
            self.assertIsNone(camera)
    
    def test_initialize_camera_with_invalid_parameters(self):
        """
        Prueba la inicialización de la cámara con parámetros inválidos
        """
        # Probar con índice negativo
        camera = VideoUtils.initialize_camera(-1, 640, 480)
        self.assertIsNone(camera)
        
        # Probar con ancho inválido
        camera = VideoUtils.initialize_camera(0, -1, 480)
        self.assertIsNone(camera)
        
        # Probar con alto inválido
        camera = VideoUtils.initialize_camera(0, 640, -1)
        self.assertIsNone(camera)
    
    def test_release_camera(self):
        """
        Prueba la liberación de la cámara
        """
        # Crear un mock de la cámara
        mock_camera = MagicMock()
        
        # Llamar al método
        VideoUtils.release_camera(mock_camera)
        
        # Verificar que se llamó al método release
        mock_camera.release.assert_called_once()
    
    def test_release_camera_with_none(self):
        """
        Prueba la liberación de la cámara cuando se pasa None
        """
        # Llamar al método con None
        # No debería lanzar una excepción
        VideoUtils.release_camera(None)
        self.assertTrue(True)  # Si llegamos aquí, no hubo excepción
    
    def test_get_frame_with_valid_camera(self):
        """
        Prueba la obtención de un frame con una cámara válida
        """
        # Crear un mock de la cámara
        mock_camera = MagicMock()
        mock_camera.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
        
        # Llamar al método
        success, frame = VideoUtils.get_frame(mock_camera)
        
        # Verificar que se llamó al método read
        mock_camera.read.assert_called_once()
        
        # Verificar que se devolvieron los valores correctos
        self.assertTrue(success)
        self.assertIsInstance(frame, np.ndarray)
        self.assertEqual(frame.shape, (480, 640, 3))
    
    def test_get_frame_with_invalid_camera(self):
        """
        Prueba la obtención de un frame con una cámara inválida
        """
        # Crear un mock de la cámara que simula un error
        mock_camera = MagicMock()
        mock_camera.read.return_value = (False, None)
        
        # Llamar al método
        success, frame = VideoUtils.get_frame(mock_camera)
        
        # Verificar que se llamó al método read
        mock_camera.read.assert_called_once()
        
        # Verificar que se devolvieron los valores correctos
        self.assertFalse(success)
        self.assertIsNone(frame)
    
    def test_get_frame_with_none_camera(self):
        """
        Prueba la obtención de un frame cuando se pasa None
        """
        # Llamar al método con None
        success, frame = VideoUtils.get_frame(None)
        
        # Verificar que se devolvieron los valores correctos
        self.assertFalse(success)
        self.assertIsNone(frame)


class TestImageUtils(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase ImageUtils
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Crear una imagen de prueba (fondo negro)
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    def test_resize_image_with_valid_parameters(self):
        """
        Prueba el redimensionamiento de una imagen con parámetros válidos
        """
        # Llamar al método
        resized_image = ImageUtils.resize_image(self.test_image, 320, 240)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(resized_image, np.ndarray)
        
        # Verificar que el tamaño es correcto
        self.assertEqual(resized_image.shape, (240, 320, 3))
    
    def test_resize_image_with_invalid_image(self):
        """
        Prueba el redimensionamiento de una imagen con una imagen inválida
        """
        # Llamar al método con None
        result = ImageUtils.resize_image(None, 320, 240)
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
        
        # Llamar al método con un objeto que no es una imagen
        result = ImageUtils.resize_image("not_an_image", 320, 240)
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
    
    def test_resize_image_with_invalid_parameters(self):
        """
        Prueba el redimensionamiento de una imagen con parámetros inválidos
        """
        # Probar con ancho inválido
        result = ImageUtils.resize_image(self.test_image, -1, 240)
        
        # Verificar que se devolvió la imagen original
        self.assertTrue(np.array_equal(result, self.test_image))
        
        # Probar con alto inválido
        result = ImageUtils.resize_image(self.test_image, 320, -1)
        
        # Verificar que se devolvió la imagen original
        self.assertTrue(np.array_equal(result, self.test_image))
    
    def test_convert_to_grayscale_with_valid_image(self):
        """
        Prueba la conversión a escala de grises con una imagen válida
        """
        # Llamar al método
        gray_image = ImageUtils.convert_to_grayscale(self.test_image)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(gray_image, np.ndarray)
        
        # Verificar que la imagen resultante es en escala de grises (1 canal)
        self.assertEqual(len(gray_image.shape), 2)
    
    def test_convert_to_grayscale_with_invalid_image(self):
        """
        Prueba la conversión a escala de grises con una imagen inválida
        """
        # Llamar al método con None
        result = ImageUtils.convert_to_grayscale(None)
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
        
        # Llamar al método con un objeto que no es una imagen
        result = ImageUtils.convert_to_grayscale("not_an_image")
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
    
    def test_apply_blur_with_valid_image(self):
        """
        Prueba la aplicación de desenfoque con una imagen válida
        """
        # Llamar al método
        blurred_image = ImageUtils.apply_blur(self.test_image, kernel_size=(5, 5))
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(blurred_image, np.ndarray)
        
        # Verificar que la imagen resultante tiene el mismo tamaño
        self.assertEqual(blurred_image.shape, self.test_image.shape)
    
    def test_apply_blur_with_invalid_image(self):
        """
        Prueba la aplicación de desenfoque con una imagen inválida
        """
        # Llamar al método con None
        result = ImageUtils.apply_blur(None)
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
        
        # Llamar al método con un objeto que no es una imagen
        result = ImageUtils.apply_blur("not_an_image")
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
    
    def test_apply_threshold_with_valid_image(self):
        """
        Prueba la aplicación de umbral con una imagen válida
        """
        # Crear una imagen en escala de grises
        gray_image = cv2.cvtColor(self.test_image, cv2.COLOR_BGR2GRAY)
        
        # Llamar al método
        thresholded_image = ImageUtils.apply_threshold(gray_image, threshold=128)
        
        # Verificar que se devolvió una imagen
        self.assertIsInstance(thresholded_image, np.ndarray)
        
        # Verificar que la imagen resultante es binaria (valores 0 o 255)
        unique_values = np.unique(thresholded_image)
        self.assertTrue(np.all(np.isin(unique_values, [0, 255])))
    
    def test_apply_threshold_with_invalid_image(self):
        """
        Prueba la aplicación de umbral con una imagen inválida
        """
        # Llamar al método con None
        result = ImageUtils.apply_threshold(None)
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
        
        # Llamar al método con un objeto que no es una imagen
        result = ImageUtils.apply_threshold("not_an_image")
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
    
    def test_find_contours_with_valid_image(self):
        """
        Prueba la búsqueda de contornos con una imagen válida
        """
        # Crear una imagen binaria con un contorno simple
        binary_image = np.zeros((480, 640), dtype=np.uint8)
        cv2.rectangle(binary_image, (100, 100), (200, 200), 255, -1)
        
        # Llamar al método
        contours = ImageUtils.find_contours(binary_image)
        
        # Verificar que se devolvió una lista
        self.assertIsInstance(contours, list)
        
        # Debería haber al menos un contorno
        self.assertGreater(len(contours), 0)
    
    def test_find_contours_with_invalid_image(self):
        """
        Prueba la búsqueda de contornos con una imagen inválida
        """
        # Llamar al método con None
        result = ImageUtils.find_contours(None)
        
        # Verificar que se devolvió None
        self.assertIsNone(result)
        
        # Llamar al método con un objeto que no es una imagen
        result = ImageUtils.find_contours("not_an_image")
        
        # Verificar que se devolvió None
        self.assertIsNone(result)


class TestLoggingUtils(unittest.TestCase):
    """
    Clase de pruebas unitarias para la clase LoggingUtils
    """
    
    def setUp(self):
        """
        Configuración inicial para cada prueba
        """
        # Guardar la configuración de logging original
        self.original_logging_level = logging.getLogger().level
        self.original_handlers = logging.getLogger().handlers.copy()
    
    def tearDown(self):
        """
        Limpieza después de cada prueba
        """
        # Restaurar la configuración de logging original
        logging.getLogger().setLevel(self.original_logging_level)
        logging.getLogger().handlers = self.original_handlers
    
    def test_setup_logging(self):
        """
        Prueba la configuración del logging
        """
        # Llamar al método
        LoggingUtils.setup_logging(level=logging.INFO)
        
        # Verificar que el nivel de logging se configuró correctamente
        self.assertEqual(logging.getLogger().level, logging.INFO)
        
        # Verificar que se agregó un handler
        self.assertGreater(len(logging.getLogger().handlers), 0)
    
    def test_setup_logging_with_file(self):
        """
        Prueba la configuración del logging con archivo
        """
        # Crear un archivo temporal
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as temp_file:
            temp_log_path = temp_file.name
        
        try:
            # Llamar al método con archivo
            LoggingUtils.setup_logging(level=logging.INFO, log_file=temp_log_path)
            
            # Verificar que el nivel de logging se configuró correctamente
            self.assertEqual(logging.getLogger().level, logging.INFO)
            
            # Verificar que se agregaron handlers
            self.assertGreater(len(logging.getLogger().handlers), 0)
            
            # Verificar que el archivo de log se creó
            self.assertTrue(os.path.exists(temp_log_path))
            
            # Escribir un mensaje de log
            logger = logging.getLogger(__name__)
            logger.info("Test message")
            
            # Verificar que el mensaje se escribió en el archivo
            with open(temp_log_path, 'r') as f:
                log_content = f.read()
                self.assertIn("Test message", log_content)
        
        finally:
            # Eliminar el archivo temporal
            if os.path.exists(temp_log_path):
                os.unlink(temp_log_path)
    
    def test_get_logger(self):
        """
        Prueba la obtención de un logger
        """
        # Llamar al método
        logger = LoggingUtils.get_logger("test_logger")
        
        # Verificar que se devolvió un logger
        self.assertIsInstance(logger, logging.Logger)
        
        # Verificar que el nombre es correcto
        self.assertEqual(logger.name, "test_logger")
    
    def test_log_exception(self):
        """
        Prueba el registro de excepciones
        """
        # Crear un logger
        logger = LoggingUtils.get_logger("test_logger")
        
        # Crear una excepción de prueba
        test_exception = ValueError("Test exception")
        
        # Mockear el método exception del logger
        with patch.object(logger, 'exception') as mock_exception:
            # Llamar al método
            LoggingUtils.log_exception(logger, test_exception, "Test context")
            
            # Verificar que se llamó al método exception con el mensaje correcto
            mock_exception.assert_called_once()
            args = mock_exception.call_args[0]
            self.assertIn("Test context", args[0])
            self.assertIn("Test exception", args[0])
    
    def test_log_performance(self):
        """
        Prueba el registro de rendimiento
        """
        # Crear un logger
        logger = LoggingUtils.get_logger("test_logger")
        
        # Mockear el método info del logger
        with patch.object(logger, 'info') as mock_info:
            # Llamar al método
            LoggingUtils.log_performance(logger, "test_operation", 1.5)
            
            # Verificar que se llamó al método info con el mensaje correcto
            mock_info.assert_called_once()
            args = mock_info.call_args[0]
            self.assertIn("test_operation", args[0])
            self.assertIn("1.5", args[0])
    
    def test_create_log_directory(self):
        """
        Prueba la creación de un directorio de logs
        """
        # Crear un directorio temporal
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = os.path.join(temp_dir, "logs")
            
            # Llamar al método
            LoggingUtils.create_log_directory(log_dir)
            
            # Verificar que el directorio se creó
            self.assertTrue(os.path.exists(log_dir))
            self.assertTrue(os.path.isdir(log_dir))
    
    def test_rotate_logs(self):
        """
        Prueba la rotación de logs
        """
        # Crear un directorio temporal
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = os.path.join(temp_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
            
            # Crear algunos archivos de log de prueba
            log_files = []
            for i in range(5):
                log_file = os.path.join(log_dir, f"test_{i}.log")
                with open(log_file, 'w') as f:
                    f.write(f"Log content {i}")
                log_files.append(log_file)
            
            # Modificar la fecha de creación de los archivos
            # para simular que algunos son más antiguos
            old_time = time.time() - (3 * 24 * 60 * 60)  # 3 días atrás
            for i in range(2):
                os.utime(log_files[i], (old_time, old_time))
            
            # Llamar al método para mantener solo 2 archivos
            LoggingUtils.rotate_logs(log_dir, max_files=2)
            
            # Verificar que solo quedan los 2 archivos más recientes
            remaining_files = [f for f in os.listdir(log_dir) if f.endswith('.log')]
            self.assertEqual(len(remaining_files), 2)
            self.assertIn("test_3.log", remaining_files)
            self.assertIn("test_4.log", remaining_files)


if __name__ == '__main__':
    # Ejecutar las pruebas
    unittest.main()