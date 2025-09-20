# Traductor de Lenguaje de Señas Mejorado

Un sistema mejorado para traducir lenguaje de señas a texto en tiempo real, utilizando visión por computadora y aprendizaje automático.

## Características

- **Reconocimiento de gestos básicos**: Hola, ¿Cómo estás?, Yo, Comer
- **Reconocimiento de números**: Del 0 al 9
- **Reconocimiento alfabético**: Letras A-Z (selección de letras más comunes)
- **Interfaz web moderna**: Interfaz responsive con controles intuitivos
- **Interfaz de escritorio**: Aplicación de escritorio con controles por teclado
- **Arquitectura modular**: Código organizado y mantenible
- **Manejo robusto de errores**: Validaciones y manejo de excepciones mejorado
- **Optimización de rendimiento**: Control de FPS y uso eficiente de memoria

## Arquitectura del Proyecto

El proyecto sigue una arquitectura modular con los siguientes componentes principales:

```
traductor_senas/
├── config/
│   └── settings.py          # Configuración centralizada
├── core/
│   ├── hand_detector.py    # Detección de manos con MediaPipe
│   └── gesture_recognizer.py # Reconocimiento de gestos
└── utils/
    └── helpers.py           # Utilidades y funciones auxiliares

Archivos principales:
├── app_modular.py          # Aplicación Flask modular
├── flask_app.py            # Aplicación Flask mejorada (compatibilidad)
├── front.py                # Interfaz de escritorio
└── templates/
    └── index.html           # Interfaz web moderna
```

## Instalación

### Requisitos previos

- Python 3.7 o superior
- OpenCV
- MediaPipe
- Flask
- NumPy

### Instalación de dependencias

```bash
pip install opencv-python mediapipe flask numpy pyyaml psutil
```

## Uso

### Interfaz Web

1. Ejecutar la aplicación Flask:
   ```bash
   python app_modular.py
   ```

2. Abrir un navegador web y acceder a `http://localhost:5000`

3. Usar los controles para:
   - Iniciar/detener la cámara
   - Seleccionar el modo de reconocimiento
   - Ver los resultados en tiempo real

### Interfaz de Escritorio

1. Ejecutar la aplicación de escritorio:
   ```bash
   python front.py
   ```

2. Usar los controles de teclado:
   - `1`: Modo de gestos básicos
   - `2`: Modo de números
   - `3`: Modo alfabético
   - `4`: Modo completo (todos los gestos)
   - `ESC`: Salir

## Configuración

El archivo `traductor_senas/config/settings.py` contiene todas las opciones de configuración:

- Parámetros de la cámara (resolución, FPS)
- Umbrales de reconocimiento
- Colores de la interfaz
- Configuración de logging

## Gestos Reconocidos

### Gestos Básicos
- **Hola**: Mano con dedos índice, medio y anular levantados
- **Yo**: Solo el dedo meñique levantado
- **Comer**: Todos los dedos juntos formando un puente

### Números
- **0**: Puño cerrado
- **1-5**: Conteo de dedos estándar
- **6-9**: Posiciones especiales de los dedos

### Alfabeto
- **A, B, C, D, E, F, G, H, I, L, O, U, V, W, X, Y**: Letras del alfabeto representadas con posiciones específicas de los dedos

## Mejoras Implementadas

### 1. Archivo de Configuración Centralizado
- Creación de `settings.py` con todas las opciones de configuración
- Eliminación de valores hardcodeados
- Fácil personalización del sistema

### 2. Unificación de Versiones
- Integración de la versión monolítica y modular
- Mantenimiento de compatibilidad con rutas existentes
- Eliminación de código duplicado

### 3. Interfaz Web Mejorada
- Diseño responsive y moderno
- Controles intuitivos para cambiar modos
- Visualización clara de resultados
- Información sobre gestos reconocidos

### 4. Manejo de Errores y Validaciones
- Validación exhaustiva de entradas
- Manejo robusto de excepciones
- Logging detallado para depuración
- Mensajes de error claros para el usuario

### 5. Optimización de Rendimiento
- Control de FPS para reducir carga de CPU
- Reducción de resolución para procesamiento más rápido
- Compresión ajustada para streaming
- Liberación explícita de memoria
- Reutilización de objetos cuando es posible

## Arquitectura de Clases

### GestureRecognizer
Clase base abstracta para reconocimiento de gestos.

#### Métodos principales:
- `recognize()`: Método abstracto para reconocimiento
- `calculate_distance()`: Cálculo de distancia euclidiana
- `calculate_angle()`: Cálculo de ángulos entre puntos
- `get_finger_states()`: Determina qué dedos están levantados

### HandDetector
Detección de manos utilizando MediaPipe.

#### Métodos principales:
- `find_hands()`: Detecta manos en una imagen
- Procesamiento optimizado con escala de imágenes grandes

### GestureRecognitionManager
Gestor central que coordina diferentes tipos de reconocimiento.

#### Métodos principales:
- `recognize_gesture()`: Reconoce un tipo específico de gesto
- `recognize_all_types()`: Reconoce todos los tipos de gestos
- `add_recognizer()`: Agrega nuevos reconocedores

## Contribución

1. Hacer un fork del proyecto
2. Crear una rama para la característica (`git checkout -b feature/nueva-caracteristica`)
3. Commit de los cambios (`git commit -am 'Añadir nueva característica'`)
4. Push a la rama (`git push origin feature/nueva-caracteristica`)
5. Crear un Pull Request

## Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo LICENSE para más detalles.

## Créditos

- Desarrollado originalmente como proyecto de visión por computadora
- Mejorado con arquitectura modular y buenas prácticas
- Utiliza MediaPipe para detección de manos y puntos clave