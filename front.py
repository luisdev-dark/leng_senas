"""
Interfaz de escritorio mejorada que utiliza la arquitectura modular del traductor de señas
"""

import cv2
import numpy as np
import logging
import sys
import os
import time

# Agregar el directorio raíz al path para importar los módulos
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Importar módulos de la arquitectura modular
from traductor_senas.core.hand_detector import HandDetector
from traductor_senas.core.gesture_recognizer import GestureRecognitionManager
from traductor_senas.utils.helpers import VideoUtils, LoggingUtils
from traductor_senas.config.settings import get_config

# Configurar logging
LoggingUtils.setup_logging()
logger = logging.getLogger(__name__)

# Obtener configuración
config = get_config()

def main():
    """Función principal de la interfaz de escritorio"""
    global camera, hand_detector, gesture_manager
    
    try:
        # Inicializar cámara
        camera = VideoUtils.initialize_camera(
            camera_index=config['default_camera_index'],
            width=config['camera_width'],
            height=config['camera_height']
        )
        
        if camera is None:
            logger.error("No se pudo inicializar la cámara")
            return
        
        # Inicializar detector de manos
        hand_detector = HandDetector(
            detection_confidence=config['hand_detection_confidence'],
            tracking_confidence=config['hand_tracking_confidence'],
            max_hands=config['max_hands']
        )
        
        # Inicializar gestor de reconocimiento
        gesture_manager = GestureRecognitionManager()
        
        logger.info("Componentes inicializados correctamente")
        
        # Bucle principal
        current_mode = "todos"  # Modo por defecto: reconocer todos los tipos
        recognition_results = {"basicos": "", "numeros": "", "alfabeticos": ""}
        
        # Variables para control de rendimiento
        frame_count = 0
        last_time = time.time()
        fps = 0
        
        # Limitar el procesamiento a un FPS razonable para reducir carga de CPU
        target_fps = 20
        frame_interval = 1.0 / target_fps
        
        # Crear ventana para mostrar instrucciones
        cv2.namedWindow("Instrucciones", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Instrucciones", 400, 200)
        
        instructions = """
        Controles:
        1 - Gestos Básicos
        2 - Números
        3 - Alfabeto
        4 - Todos los modos
        ESC - Salir
        """
        
        # Crear imagen de instrucciones una sola vez para reutilizarla
        instructions_img = np.ones((200, 400, 3), dtype=np.uint8) * 240
        cv2.putText(instructions_img, instructions, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
        while True:
            try:
                # Control de FPS
                current_time = time.time()
                elapsed = current_time - last_time
                
                if elapsed < frame_interval:
                    # Esperar activamente para no sobrecargar la CPU
                    time.sleep(frame_interval - elapsed)
                
                last_time = time.time()
                
                # Obtener frame de la cámara
                success, frame = VideoUtils.get_frame(camera)
                if not success or frame is None:
                    logger.warning("No se pudo obtener frame de la cámara")
                    break
                
                # Detectar manos
                frame, hand_positions = hand_detector.find_hands(frame, draw=True)
                
                # Procesar reconocimiento según el modo actual
                if hand_positions:
                    if current_mode == "todos":
                        # Reconocer todos los tipos de gestos
                        frame, results = gesture_manager.recognize_all_types(frame, hand_positions)
                        recognition_results.update(results)
                    else:
                        # Reconocer solo el modo actual
                        frame, result = gesture_manager.recognize_gesture(frame, hand_positions, current_mode)
                        recognition_results[current_mode] = result
                
                # Calcular FPS para monitoreo
                frame_count += 1
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - (current_time - 30))
                    logger.debug(f"FPS actual: {fps:.2f}")
                
                # Mostrar resultados en la imagen
                y_offset = 30
                for gesture_type, result in recognition_results.items():
                    if result:
                        cv2.putText(frame, f"{gesture_type.capitalize()}: {result}",
                                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                                   1, config['colors']['text'], 2)
                        y_offset += 40
                
                # Mostrar modo actual y FPS
                cv2.putText(frame, f"Modo: {current_mode} | FPS: {fps:.1f}",
                           (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                           0.7, config['colors']['highlight'], 2)
                
                # Mostrar frame
                cv2.imshow("Traductor de Señas", frame)
                
                # Mostrar instrucciones (reutilizando la imagen creada previamente)
                cv2.imshow("Instrucciones", instructions_img)
                
                # Manejar teclas
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('1'):
                    current_mode = "basicos"
                    logger.info(f"Modo cambiado a: {current_mode}")
                elif key == ord('2'):
                    current_mode = "numeros"
                    logger.info(f"Modo cambiado a: {current_mode}")
                elif key == ord('3'):
                    current_mode = "alfabeticos"
                    logger.info(f"Modo cambiado a: {current_mode}")
                elif key == ord('4'):
                    current_mode = "todos"
                    logger.info(f"Modo cambiado a: {current_mode}")
                elif key == 27:  # Tecla ESC
                    break
                    
            except Exception as e:
                logger.error(f"Error en el bucle principal: {e}")
                break
        
        logger.info("Aplicación finalizada por el usuario")
        
    except Exception as e:
        logger.error(f"Error en la aplicación: {e}")
    finally:
        # Liberar recursos
        try:
            if camera is not None:
                VideoUtils.release_camera(camera)
            cv2.destroyAllWindows()
            logger.info("Recursos liberados correctamente")
        except Exception as e:
            logger.error(f"Error liberando recursos: {e}")

if __name__ == "__main__":
    main()