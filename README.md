# Traductor de Lenguaje de Señas

## 📋 Descripción

Proyecto para traducir lenguaje de señas a texto usando Python, OpenCV y MediaPipe. Incluye reconocimiento de números, letras del alfabeto y gestos básicos.

## 🚀 Instalación Rápida

### 1. Entorno Virtual (Python 3.10+)
```bash
# Crear entorno virtual
py -3.10 -m venv traductor_env_py310

# Activar entorno
traductor_env_py310\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Verificar Instalación
```bash
py -3.10 -c "import mediapipe as mp; print('MediaPipe:', mp.__version__); import cv2; print('OpenCV:', cv2.__version__)"
```

## 🎯 Uso

### Opción 1: Interfaz Gráfica
```bash
python front.py
```

### Opción 2: Servidor Web
```bash
python flask_app.py
```
Luego abre: `http://localhost:5000`

## 📁 Estructura del Proyecto

```
├── alfabetic.py          # Reconocimiento de letras A-Z
├── countFinger.py        # Conteo de dedos para números 0-9
├── flask_app.py          # Aplicación web Flask
├── front.py              # Interfaz principal
├── posicion.py           # Detección de manos
├── senas.py              # Gestos básicos (Hola, ¿Cómo estás?, etc.)
├── requirements.txt      # Dependencias del proyecto
├── templates/            # Archivos HTML
└── traductor_senas/      # Nueva arquitectura modular
    ├── config/           # Configuración centralizada
    ├── core/             # Módulos principales
    ├── utils/            # Funciones auxiliares
    └── README_MODULAR.md # Documentación detallada
```

## 🛠️ Tecnologías

- **Python 3.10+** (requerido para MediaPipe)
- **MediaPipe 0.10.5** - Detección y seguimiento de manos
- **OpenCV 4.11.0** - Procesamiento de imágenes y video
- **Flask** - Framework web
- **NumPy** - Cálculos numéricos

## 📊 Características

- ✅ Reconocimiento de números (0-9)
- ✅ Reconocimiento de letras (A-Z)
- ✅ Gestos básicos (Hola, ¿Cómo estás?, Yo, Comer)
- ✅ Interfaz web con Flask
- ✅ Arquitectura modular escalable
- ✅ Configuración centralizada

## 🔧 Solución de Problemas

### Error con MediaPipe
```bash
# Instalar versión específica
pip uninstall mediapipe -y
pip install mediapipe==0.10.5
```

### Cámara no detectada
- Verificar que la cámara esté conectada
- Probar diferentes índices (0, 1, 2)
- Verificar permisos de cámara

## 📝 Notas

- Requiere Python 3.10 o superior
- Compatible con Windows, Linux y macOS
- Usa MediaPipe optimizado para Python 3.10

## 📄 Licencia

MIT License

---

**Versión**: 2.0.0
**Estado**: Funcional y optimizado
**Última actualización**: 2025
