# Manual de Usuario - Traductor de Lenguaje de Señas

## Tabla de Contenido

1. [Introducción](#introducción)
2. [Requisitos del Sistema](#requisitos-del-sistema)
3. [Instalación](#instalación)
4. [Interfaz Web](#interfaz-web)
   - [Inicio de la Aplicación Web](#inicio-de-la-aplicación-web)
   - [Controles de la Interfaz Web](#controles-de-la-interfaz-web)
   - [Modos de Reconocimiento](#modos-de-reconocimiento)
5. [Interfaz de Escritorio](#interfaz-de-escritorio)
   - [Inicio de la Aplicación de Escritorio](#inicio-de-la-aplicación-de-escritorio)
   - [Controles de Teclado](#controles-de-teclado)
6. [Gestos Reconocidos](#gestos-reconocidos)
   - [Gestos Básicos](#gestos-básicos)
   - [Números](#números)
   - [Alfabeto](#alfabeto)
7. [Solución de Problemas](#solución-de-problemas)
8. [Preguntas Frecuentes](#preguntas-frecuentes)

---

## Introducción

El Traductor de Lenguaje de Señas es una aplicación innovadora que utiliza visión por computadora y aprendizaje automático para traducir gestos de lenguaje de señas a texto en tiempo real. Este sistema ha sido diseñado para facilitar la comunicación entre personas que utilizan lenguaje de señas y aquellas que no lo dominan.

La aplicación ofrece dos interfaces de usuario:

1. **Interfaz Web**: Una aplicación web moderna y responsive accesible desde cualquier navegador.
2. **Interfaz de Escritorio**: Una aplicación de escritorio con controles intuitivos por teclado.

### Características Principales

- Reconocimiento de gestos básicos (Hola, ¿Cómo estás?, Yo, Comer, etc.)
- Reconocimiento de números del 0 al 9
- Reconocimiento alfabético (letras A-Z)
- Detección en tiempo real utilizando la cámara del dispositivo
- Arquitectura modular para un mantenimiento sencillo
- Interfaz intuitiva y fácil de usar

---

## Requisitos del Sistema

Antes de instalar y utilizar el Traductor de Lenguaje de Señas, asegúrese de que su sistema cumple con los siguientes requisitos:

### Hardware

- Cámara web (mínimo 640x480 de resolución)
- Procesador de 1.6 GHz o superior
- 2 GB de RAM o más
- Espacio en disco: 100 MB (para la aplicación y dependencias)

### Software

- **Sistema Operativo**: Windows 10 o superior, macOS 10.14 o superior, o Linux Ubuntu 18.04 o superior
- **Python**: Versión 3.7 o superior
- **Navegador Web** (para la interfaz web): Chrome, Firefox, Safari o Edge (versiones actualizadas)

### Dependencias de Python

La aplicación requiere las siguientes bibliotecas de Python:

- OpenCV (cv2)
- MediaPipe
- Flask
- NumPy
- PyYAML
- psutil

---

## Instalación

Siga estos pasos para instalar el Traductor de Lenguaje de Señas en su sistema:

### Paso 1: Clonar el repositorio

Si está descargando el código desde un repositorio, abra una terminal o símbolo del sistema y ejecute:

```bash
git clone https://github.com/usuario/traductor-lenguaje-senas.git
cd traductor-lenguaje-senas
```

Si tiene los archivos en un paquete comprimido, extráigalos en una carpeta de su elección.

### Paso 2: Instalar las dependencias

En la terminal o símbolo del sistema, navegue hasta el directorio del proyecto e instale las dependencias necesarias:

```bash
pip install opencv-python mediapipe flask numpy pyyaml psutil
```

### Paso 3: Verificar la instalación

Para asegurarse de que todo se ha instalado correctamente, puede ejecutar el siguiente comando:

```bash
python -c "import cv2, mediapipe, flask, numpy; print('Todas las dependencias se han instalado correctamente')"
```

Si no aparece ningún mensaje de error, la instalación ha sido exitosa.

---

## Interfaz Web

La interfaz web del Traductor de Lenguaje de Señas es una aplicación moderna y responsive que se ejecuta en su navegador web.

### Inicio de la Aplicación Web

Para iniciar la aplicación web:

1. Abra una terminal o símbolo del sistema.
2. Navegue hasta el directorio del proyecto.
3. Ejecute el siguiente comando:

```bash
python app_modular.py
```

4. Una vez iniciada la aplicación, verá un mensaje similar a este:

```
 * Running on http://0.0.0.0:5000/ (Press CTRL+C to quit)
```

5. Abra su navegador web y acceda a la siguiente dirección:

```
http://localhost:5000
```

### Controles de la Interfaz Web

La interfaz web consta de los siguientes elementos:

#### 1. Ventana de Video

Muestra la imagen en tiempo real de su cámara web con los gestos reconocidos superpuestos.

#### 2. Controles Principales

- **Iniciar Cámara**: Comienza la captura de video y el reconocimiento de gestos.
- **Detener Cámara**: Detiene la captura de video y libera los recursos de la cámara.
- **Actualizar Resultados**: Refresca la información de los gestos reconocidos.

#### 3. Botones de Modo

Estos botones le permiten seleccionar el tipo de gestos que desea reconocer:

- **Gestos Básicos**: Reconoce gestos comunes como saludos, preguntas, etc.
- **Números**: Reconoce números del 0 al 9.
- **Alfabeto**: Reconoce letras del alfabeto en lenguaje de señas.
- **Todos**: Reconoce todos los tipos de gestos simultáneamente.

#### 4. Panel de Resultados

Muestra los resultados del reconocimiento en tiempo real, organizados por categorías:

- **Gestos Básicos**: Muestra el gesto básico reconocido (si corresponde al modo seleccionado).
- **Números**: Muestra el número reconocido (si corresponde al modo seleccionado).
- **Alfabeto**: Muestra la letra reconocida (si corresponde al modo seleccionado).

### Modos de Reconocimiento

#### Modo Gestos Básicos

En este modo, la aplicación reconoce gestos básicos de comunicación como:

- Hola
- ¿Cómo estás?
- Yo
- Comer
- Gracias
- Por favor
- Y muchos otros

#### Modo Números

En este modo, la aplicación reconoce números del 0 al 9 representados con los dedos de la mano.

#### Modo Alfabeto

En este modo, la aplicación reconoce letras del alfabeto representadas con posiciones específicas de los dedos.

#### Modo Todos

Este modo reconoce simultáneamente gestos básicos, números y letras del alfabeto, mostrando los resultados en sus respectivos paneles.

---

## Interfaz de Escritorio

La interfaz de escritorio es una aplicación que se ejecuta directamente en su sistema operativo sin necesidad de un navegador web.

### Inicio de la Aplicación de Escritorio

Para iniciar la aplicación de escritorio:

1. Abra una terminal o símbolo del sistema.
2. Navegue hasta el directorio del proyecto.
3. Ejecute el siguiente comando:

```bash
python front.py
```

Se abrirá una ventana mostrando la imagen de su cámara web y otra ventana con las instrucciones de uso.

### Controles de Teclado

La interfaz de escritorio se controla principalmente mediante el teclado:

| Tecla | Función |
|-------|---------|
| **1** | Cambia al modo de Gestos Básicos |
| **2** | Cambia al modo de Números |
| **3** | Cambia al modo de Alfabeto |
| **4** | Cambia al modo Todos (reconoce todos los tipos de gestos) |
| **ESC** | Cierra la aplicación |

### Elementos de la Interfaz de Escritorio

#### 1. Ventana Principal

Muestra la imagen en tiempo real de su cámara web con los siguientes elementos:

- **Video en vivo**: Imagen de la cámara con el seguimiento de manos.
- **Resultados de reconocimiento**: Texto superpuesto que muestra los gestos reconocidos.
- **Información de estado**: Modo actual y FPS (cuadros por segundo).

#### 2. Ventana de Instrucciones

Muestra los controles de teclado disponibles para facilitar el uso de la aplicación.

---

## Gestos Reconocidos

El Traductor de Lenguaje de Señas puede reconocer una variedad de gestos organizados en tres categorías principales.

### Gestos Básicos

Estos son algunos de los gestos básicos que la aplicación puede reconocer:

#### Hola
- **Descripción**: Mano con dedos índice, medio y anular levantados.
- **Cómo realizar**: Levante los dedos índice, medio y anular manteniendo el pulgar y el meñique bajados.

#### Yo
- **Descripción**: Solo el dedo meñique levantado.
- **Cómo realizar**: Levante únicamente el dedo meñique manteniendo los otros dedos bajados.

#### Comer
- **Descripción**: Todos los dedos juntos formando un puente.
- **Cómo realizar**: Junte todos los dedos de la mano como si llevara comida a la boca.

#### ¿Cómo estás?
- **Descripción**: Requiere dos manos para el reconocimiento completo.
- **Cómo realizar**: Este gesto se reconoce cuando se muestran ambas manos en posiciones específicas.

#### Gracias
- **Descripción**: Todos los dedos extendidos con la palma hacia el cuerpo.
- **Cómo realizar**: Extienda todos los dedos con la palma de la mano mirando hacia usted.

#### Por favor
- **Descripción**: Todos los dedos extendidos con la palma hacia afuera.
- **Cómo realizar**: Extienda todos los dedos con la palma de la mano mirando hacia afuera.

### Números

La aplicación puede reconocer números del 0 al 9:

#### 0
- **Descripción**: Puño cerrado.
- **Cómo realizar**: Cierra todos los dedos formando un puño.

#### 1-5
- **Descripción**: Conteo estándar de dedos.
- **Cómo realizar**: 
  - **1**: Levantar solo el dedo índice.
  - **2**: Levantar los dedos índice y corazón.
  - **3**: Levantar los dedos índice, corazón y anular.
  - **4**: Levantar todos los dedos excepto el pulgar.
  - **5**: Levantar todos los dedos.

#### 6-9
- **Descripción**: Posiciones especiales de los dedos.
- **Cómo realizar**:
  - **6**: Pulgar junto a los dedos índice y corazón.
  - **7**: Pulgar junto a los dedos índice, corazón y anular.
  - **8**: Pulgar junto a los dedos índice y corazón.
  - **9**: Pulgar junto al dedo índice.

### Alfabeto

La aplicación puede reconocer letras del alfabeto en lenguaje de señas:

#### A
- **Descripción**: Pulgar e índice forman un círculo, otros dedos cerrados.
- **Cómo realizar**: Una el pulgar con el dedo índice formando un círculo, manteniendo los otros dedos cerrados.

#### B
- **Descripción**: Todos los dedos extendidos y juntos.
- **Cómo realizar**: Extienda todos los dedos manteniéndolos juntos.

#### C
- **Descripción**: Todos los dedos curvados formando una "C".
- **Cómo realizar**: Curve todos los dedos como si sostuviera una pelota pequeña.

#### D
- **Descripción**: Índice apuntando, pulgar sobre los demás dedos.
- **Cómo realizar**: Apunte con el dedo índice y coloque el pulgar sobre los demás dedos.

#### E
- **Descripción**: Todos los dedos doblados sobre el pulgar.
- **Cómo realizar**: Doble todos los dedos sobre el pulgar.

#### F
- **Descripción**: Índice y pulgar tocándose, otros dedos extendidos.
- **Cómo realizar**: Una el dedo índice y el pulgar, manteniendo los otros dedos extendidos.

#### G
- **Descripción**: Índice y pulgar en línea recta.
- **Cómo realizar**: Extienda el dedo índice y el pulgar en línea recta.

#### H
- **Descripción**: Índice y corazón extendidos y separados.
- **Cómo realizar**: Extienda los dedos índice y corazón manteniéndolos separados.

#### I
- **Descripción**: Solo el dedo meñique levantado.
- **Cómo realizar**: Levante únicamente el dedo meñique.

#### L
- **Descripción**: Índice y pulgar en forma de "L".
- **Cómo realizar**: Forme una "L" con el dedo índice y el pulgar.

#### O
- **Descripción**: Todos los dedos juntos formando un círculo.
- **Cómo realizar**: Junte todos los dedos formando un círculo.

#### U
- **Descripción**: Índice y corazón extendidos y juntos.
- **Cómo realizar**: Extienda los dedos índice y corazón manteniéndolos juntos.

#### V
- **Descripción**: Índice y corazón extendidos formando una "V".
- **Cómo realizar**: Extienda los dedos índice y corazón formando una "V".

#### W
- **Descripción**: Índice, corazón y anular extendidos y juntos.
- **Cómo realizar**: Extienda los dedos índice, corazón y anular manteniéndolos juntos.

#### X
- **Descripción**: Índice doblado.
- **Cómo realizar**: Doble el dedo índice como si fuera un gancho.

#### Y
- **Descripción**: Pulgar y meñique levantados.
- **Cómo realizar**: Levante el pulgar y el meñique manteniendo los otros dedos bajados.

---

## Solución de Problemas

En esta sección se describen algunos problemas comunes que pueden surgir al utilizar el Traductor de Lenguaje de Señas y sus posibles soluciones.

### La cámara no se inicia

**Problema**: Al hacer clic en "Iniciar Cámara" aparece un mensaje de error.

**Posibles causas y soluciones**:

1. **La cámara está siendo utilizada por otra aplicación**:
   - Cierre todas las aplicaciones que puedan estar utilizando la cámara (Skype, Zoom, etc.).
   - Reinicie el navegador si está utilizando la interfaz web.

2. **Permisos de cámara denegados**:
   - En la interfaz web, asegúrese de haber otorgado permisos de cámara al navegador.
   - En la interfaz de escritorio, verifique los permisos de la cámara en la configuración del sistema.

3. **Controladores de cámara desactualizados**:
   - Actualice los controladores de su cámara web.
   - Pruebe la cámara en otra aplicación para verificar que funciona correctamente.

4. **Índice de cámara incorrecto**:
   - Si tiene varias cámaras conectadas, puede que necesite especificar un índice diferente.
   - Modifique el archivo `traductor_senas/config/settings.py` y cambie el valor de `DEFAULT_CAMERA_INDEX`.

### El reconocimiento de gestos no funciona correctamente

**Problema**: La aplicación detecta las manos pero no reconoce los gestos correctamente.

**Posibles causas y soluciones**:

1. **Condiciones de iluminación deficientes**:
   - Asegúrese de tener una buena iluminación, preferiblemente luz frontal.
   - Evite contraluces y sombras fuertes sobre sus manos.

2. **Manos demasiado cerca o demasiado lejos de la cámara**:
   - Mantenga sus manos a una distancia adecuada de la cámara (aproximadamente 30-50 cm).
   - Asegúrese de que sus manos ocupen una parte significativa de la imagen.

3. **Movimientos rápidos**:
   - Realice los gestos de forma lenta y deliberada.
   - Mantenga cada gesto durante al menos 1-2 segundos para permitir su reconocimiento.

4. **Gestos incorrectos**:
   - Consulte la sección [Gestos Reconocidos](#gestos-reconocidos) para asegurarse de que está realizando los gestos correctamente.
   - Practique frente a un espejo para verificar la posición de sus manos.

### La aplicación se ejecuta lentamente

**Problema**: La aplicación responde lentamente o el video se entrecorta.

**Posibles causas y soluciones**:

1. **Recursos insuficientes del sistema**:
   - Cierre otras aplicaciones que puedan estar consumiendo recursos del sistema.
   - Verifique que su sistema cumple con los [Requisitos del Sistema](#requisitos-del-sistema).

2. **Resolución de video demasiado alta**:
   - Reduzca la resolución de la cámara en el archivo de configuración.
   - Modifique el archivo `traductor_senas/config/settings.py` y ajuste los valores de `CAMERA_WIDTH` y `CAMERA_HEIGHT`.

3. **Procesos en segundo plano**:
   - Cierre aplicaciones innecesarias que puedan estar ejecutándose en segundo plano.
   - Reinicie su sistema para liberar recursos.

### Errores al iniciar la aplicación

**Problema**: Aparecen mensajes de error al intentar iniciar la aplicación.

**Posibles causas y soluciones**:

1. **Dependencias faltantes**:
   - Verifique que todas las dependencias se han instalado correctamente siguiendo las instrucciones de [Instalación](#instalación).
   - Reinstale las dependencias con el comando: `pip install opencv-python mediapipe flask numpy pyyaml psutil`

2. **Versiones incompatibles**:
   - Asegúrese de estar utilizando Python 3.7 o superior.
   - Actualice las bibliotecas a sus versiones más recientes.

3. **Archivos corruptos**:
   - Si descargó el código desde un repositorio, intente clonarlo nuevamente.
   - Si recibió los archivos en un paquete, solicite una nueva copia.

---

## Preguntas Frecuentes

### ¿Puedo utilizar mi propia cámara web?

Sí, el Traductor de Lenguaje de Señas es compatible con la mayoría de las cámaras web USB y las cámaras integradas en portátiles. Asegúrese de que la cámara tenga una resolución mínima de 640x480 píxeles.

### ¿Necesito conexión a Internet para utilizar la aplicación?

No, una vez instaladas todas las dependencias, la aplicación funciona completamente sin conexión a Internet. El procesamiento de imágenes y el reconocimiento de gestos se realizan localmente en su dispositivo.

### ¿Puedo agregar nuevos gestos al sistema?

La versión actual del Traductor de Lenguaje de Señas incluye un conjunto predefinido de gestos. Si tiene conocimientos de programación, puede extender el sistema agregando nuevos gestos modificando los archivos en el directorio `traductor_senas/core/gesture_recognizer.py`.

### ¿Es compatible con Mac y Linux?

Sí, la aplicación es compatible con Windows, macOS y Linux, siempre que se cumplan los requisitos del sistema y se instalen las dependencias necesarias.

### ¿Puedo utilizar la aplicación en un dispositivo móvil?

La interfaz web está diseñada para ser responsive y puede funcionar en navegadores móviles, pero el rendimiento puede variar dependiendo de las capacidades del dispositivo. Para una mejor experiencia, se recomienda utilizar la aplicación en un ordenador de escritorio o portátil.

### ¿Cómo puedo mejorar la precisión del reconocimiento?

Para mejorar la precisión del reconocimiento:

1. Asegúrese de tener una buena iluminación.
2. Mantenga sus manos a una distancia adecuada de la cámara (30-50 cm).
3. Realice los gestos de forma clara y deliberada.
4. Evite movimientos rápidos.
5. Asegúrese de que sus manos estén completamente visibles en la cámara.

### ¿La aplicación guarda mis datos o imágenes?

No, el Traductor de Lenguaje de Señas no guarda ni transmite sus datos o imágenes. Todo el procesamiento se realiza localmente en su dispositivo y no se almacena ninguna información personal.

### ¿Puedo utilizar la aplicación con dos manos?

Sí, la aplicación puede detectar hasta dos manos simultáneamente. Algunos gestos específicos, como "¿Cómo estás?", requieren el uso de ambas manos para su reconocimiento completo.

### ¿Cómo puedo cerrar la aplicación correctamente?

- **Interfaz Web**: Haga clic en el botón "Detener Cámara" y luego cierre la pestaña del navegador. Para detener completamente el servidor, presione `Ctrl+C` en la terminal donde ejecutó la aplicación.
- **Interfaz de Escritorio**: Presione la tecla `ESC` o cierre la ventana haciendo clic en el botón de cerrar de la ventana.

---

## Contacto y Soporte

Si tiene alguna pregunta, comentario o necesita ayuda adicional con el Traductor de Lenguaje de Señas, no dude en contactar al equipo de desarrollo a través de:

- **Correo electrónico**: soporte@traductorsenas.com
- **Sitio web**: www.traductorsenas.com
- **Repositorio de GitHub**: https://github.com/usuario/traductor-lenguaje-senas

---

## Agradecimientos

El Traductor de Lenguaje de Señas ha sido posible gracias al trabajo de un equipo dedicado y al uso de tecnologías de código abierto como MediaPipe, OpenCV y Flask. Agradecemos a todos los colaboradores y a la comunidad que ha hecho posible este proyecto.