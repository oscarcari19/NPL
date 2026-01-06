"""
Configuración centralizada del sistema
"""

import os
from pathlib import Path

# ============ RUTAS ============
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Crear directorios si no existen
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# ============ CAMERA CONFIG ============
CAMERA_CONFIG = {
    "frame_width": 640,
    "frame_height": 480,
    "fps": 30,
    "camera_index": 0,  # 0=webcam, 1=USB, 2=OBS
}

# ============ YOLO CONFIG ============
YOLO_CONFIG = {
    "model_name": "yolo11n.pt",
    "confidence_threshold": 0.5,
    "iou_threshold": 0.45,
    "use_cuda": True,
}

# ============ NLP CONFIG ============
NLP_CONFIG = {
    "model_name": "t5-small",  # Opciones: "t5-small", "t5-base", "facebook/bart-large-cnn"
    "max_length": 150,
    "min_length": 30,
    "num_beams": 4,
    "temperature": 0.7,
    "use_cuda": True,
}

# ============ EVENT RULES ============
EVENT_RULES = {
    # Aglomeración de personas
    "crowding": {
        "enabled": True,
        "person_threshold": 5,
        "severity": "medium",
    },
    # Riesgo de tráfico (persona + moto)
    "traffic_risk": {
        "enabled": True,
        "severity": "high",
    },
    # Presencia de vehículos
    "vehicle_presence": {
        "enabled": True,
        "severity": "low",
    },
    # Detección general de objetos
    "object_detection": {
        "enabled": True,
        "severity": "low",
    },
}

# ============ SYSTEM CONFIG ============
SYSTEM_CONFIG = {
    "report_interval": 30,  # Generar reporte cada N frames
    "display_video": True,  # Mostrar ventana de video
    "log_level": "INFO",  # DEBUG, INFO, WARNING, ERROR
    "save_reports": False,  # Guardar reportes en archivo
    "report_output_file": "reports.log",
}

# ============ CLASSES MAPPING (YOLO) ============
# Clases que YOLO11n puede detectar
YOLO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    # ... más clases disponibles en YOLO
}

# ============ FUNCIONES DE CONFIGURACIÓN ============

def get_config(section: str) -> dict:
    """
    Obtiene la configuración de una sección
    
    Args:
        section: nombre de la sección (camera, yolo, nlp, etc.)
        
    Returns:
        diccionario de configuración
    """
    configs = {
        "camera": CAMERA_CONFIG,
        "yolo": YOLO_CONFIG,
        "nlp": NLP_CONFIG,
        "events": EVENT_RULES,
        "system": SYSTEM_CONFIG,
    }
    return configs.get(section, {})


def update_config(section: str, updates: dict):
    """
    Actualiza la configuración de una sección
    
    Args:
        section: nombre de la sección
        updates: diccionario con actualizaciones
    """
    global CAMERA_CONFIG, YOLO_CONFIG, NLP_CONFIG, EVENT_RULES, SYSTEM_CONFIG
    
    if section == "camera":
        CAMERA_CONFIG.update(updates)
    elif section == "yolo":
        YOLO_CONFIG.update(updates)
    elif section == "nlp":
        NLP_CONFIG.update(updates)
    elif section == "events":
        EVENT_RULES.update(updates)
    elif section == "system":
        SYSTEM_CONFIG.update(updates)


if __name__ == "__main__":
    # Test de configuración
    print("Configuración del sistema:")
    print(f"\nCamera: {get_config('camera')}")
    print(f"\nYOLO: {get_config('yolo')}")
    print(f"\nNLP: {get_config('nlp')}")
    print(f"\nSystem: {get_config('system')}")
