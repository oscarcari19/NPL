"""
Ejemplo de uso avanzado del sistema
Muestra cómo usar los módulos independientemente
"""

import sys
from pathlib import Path
import numpy as np
import cv2

# Agregar proyecto al path
sys.path.insert(0, str(Path(__file__).parent))

from camera.video_stream import VideoStream, list_available_cameras
from detector.yolo_detector import YOLODetector
from analyzer.event_analyzer import EventAnalyzer
from nlp.report_generator import ReportGenerator
from config import get_config, update_config
from utils import DeviceManager, PerformanceMonitor, ReportWriter


def example_1_detect_from_image():
    """Ejemplo 1: Detectar objetos en una imagen"""
    print("\n" + "="*60)
    print("EJEMPLO 1: Detección en imagen estática (CUDA)")
    print("="*60)
    
    # Crear imagen de prueba (rojo, verde, azul)
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[:, :] = (0, 255, 0)  # Verde
    
    # Inicializar detector (CUDA obligatorio)
    try:
        detector = YOLODetector()
        detector.load_model()
    except RuntimeError as e:
        print(f"Error: {e}")
        return
    
    print("Detectando objetos...")
    detections = detector.detect(image)
    
    print(f"Detecciones encontradas: {len(detections)}")
    for det in detections:
        print(f"  - {det['class_name']}: {det['confidence']:.2f}")


def example_2_event_analysis():
    """Ejemplo 2: Análisis de eventos"""
    print("\n" + "="*60)
    print("EJEMPLO 2: Análisis de eventos")
    print("="*60)
    
    analyzer = EventAnalyzer()
    
    # Simular detecciones
    test_cases = [
        {
            "name": "Tráfico normal",
            "detections": [
                {"class_name": "car", "class_id": 2, "confidence": 0.95, "bbox": {}},
                {"class_name": "car", "class_id": 2, "confidence": 0.88, "bbox": {}},
            ]
        },
        {
            "name": "Riesgo de tráfico",
            "detections": [
                {"class_name": "person", "class_id": 0, "confidence": 0.93, "bbox": {}},
                {"class_name": "motorcycle", "class_id": 3, "confidence": 0.90, "bbox": {}},
            ]
        },
        {
            "name": "Aglomeración",
            "detections": [
                {"class_name": "person", "class_id": 0, "confidence": 0.93 + i*0.01, "bbox": {}}
                for i in range(8)  # 8 personas
            ]
        },
    ]
    
    for test_case in test_cases:
        print(f"\nCaso: {test_case['name']}")
        print(f"  Detecciones: {len(test_case['detections'])}")
        
        summary = analyzer.analyze(test_case['detections'])
        
        if summary['events']:
            for event in summary['events']:
                print(f"    ⚠️  [{event['severity']}] {event['description']}")
        else:
            print(f"    ✓ Sin eventos")


def example_3_nlp_generation():
    """Ejemplo 3: Generación de reportes NLP (CUDA)"""
    print("\n" + "="*60)
    print("EJEMPLO 3: Generación de reportes NLP")
    print("="*60)
    
    try:
        generator = ReportGenerator(model_name="t5-small")
        generator.load_model()
    except RuntimeError as e:
        print(f"Error: {e}")
        return
    
    # Datos de prueba
    event_summaries = [
        {
            "frame_number": 1,
            "total_detections": 3,
            "class_counts": {"person": 2, "motorcycle": 1},
            "events": [
                {
                    "type": "traffic_risk",
                    "severity": "high",
                    "description": "Personas en motocicleta detectadas",
                    "details": {"persons": 2, "motorcycles": 1}
                }
            ]
        },
        {
            "frame_number": 2,
            "total_detections": 8,
            "class_counts": {"person": 8},
            "events": [
                {
                    "type": "crowding",
                    "severity": "medium",
                    "description": "Aglomeración detectada: 8 personas",
                    "details": {"person_count": 8}
                }
            ]
        },
    ]
    
    for summary in event_summaries:
        print(f"\nFrame {summary['frame_number']}:")
        print(f"  Detecciones: {summary['total_detections']}")
        
        report = generator.generate_report(summary)
        print(f"  Reporte: {report}")


def example_4_video_stream():
    """Ejemplo 4: Captura de video en tiempo real (30 frames)"""
    print("\n" + "="*60)
    print("EJEMPLO 4: Captura de video en tiempo real")
    print("="*60)
    
    # Listar cámaras
    cameras = list_available_cameras()
    if not cameras:
        print("No hay cámaras disponibles")
        return
    
    camera_idx = cameras[0]
    print(f"Usando cámara: {camera_idx}")
    
    stream = VideoStream(camera_index=camera_idx)
    if not stream.start():
        print("Error al iniciar cámara")
        return
    
    frame_count = 0
    print("Capturando 30 frames...")
    
    while frame_count < 30:
        ret, frame = stream.read_frame()
        if not ret:
            break
        
        frame_count += 1
        
        # Información del frame
        h, w = frame.shape[:2]
        if frame_count % 10 == 0:
            print(f"  Frame {frame_count}: {w}x{h}")
    
    stream.release()
    print(f"Captura completada: {frame_count} frames")


def example_5_full_pipeline():
    """Ejemplo 5: Pipeline completo"""
    print("\n" + "="*60)
    print("EJEMPLO 5: Pipeline completo (30 frames)")
    print("="*60)
    
    # Información de dispositivo
    DeviceManager.print_device_info()
    
    # Listar cámaras
    cameras = list_available_cameras()
    if not cameras:
        print("No hay cámaras disponibles")
        return
    
    camera_idx = cameras[0]
    
    # Inicializar componentes
    print("\nInitializando componentes...")
    stream = VideoStream(camera_index=camera_idx)
    detector = YOLODetector(use_cuda=True)
    analyzer = EventAnalyzer()
    generator = ReportGenerator(model_name="t5-small")
    monitor = PerformanceMonitor()
    
    # Cargar modelos (CUDA obligatorio)
    try:
        if not stream.start() or not detector.load_model() or not generator.load_model():
            print("Error al inicializar")
            return
    except RuntimeError as e:
        print(f"Error: {e}")
        return
    
    print("Procesando 30 frames...")
    frame_count = 0
    
    while frame_count < 30:
        import time
        t_start = time.time()
        
        # Captura
        ret, frame = stream.read_frame()
        if not ret:
            break
        
        # Detección
        detections = detector.detect(frame)
        
        # Análisis
        summary = analyzer.analyze(detections)
        
        # Reporte (cada 10 frames)
        report = None
        if frame_count % 10 == 0 and summary['events']:
            report = generator.generate_report(summary)
        
        # Timing
        frame_time = time.time() - t_start
        monitor.record_frame_time(frame_time)
        
        frame_count += 1
        
        # Mostrar progreso
        if frame_count % 10 == 0:
            stats = monitor.get_stats()
            print(f"\nFrame {frame_count}:")
            print(f"  Detecciones: {len(detections)}")
            print(f"  Eventos: {len(summary['events'])}")
            print(f"  FPS: {stats['fps']:.2f}")
            if report:
                print(f"  Reporte: {report[:60]}...")
    
    # Estadísticas finales
    stream.release()
    stats = monitor.get_stats()
    
    print("\n" + "="*60)
    print("ESTADÍSTICAS FINALES")
    print("="*60)
    print(f"FPS promedio: {stats['fps']:.2f}")
    print(f"Tiempo promedio frame: {stats['avg_ms']:.2f}ms")
    print(f"Min/Max: {stats['min_ms']:.2f}ms / {stats['max_ms']:.2f}ms")
    print(f"Frames procesados: {stats['total_frames']}")
    print()


def main():
    """Menú principal"""
    print("\n" + "="*60)
    print("EJEMPLOS DE USO - SISTEMA DE DETECCIÓN Y REPORTES")
    print("="*60)
    
    examples = {
        "1": ("Detección en imagen", example_1_detect_from_image),
        "2": ("Análisis de eventos", example_2_event_analysis),
        "3": ("Generación de reportes NLP", example_3_nlp_generation),
        "4": ("Captura de video", example_4_video_stream),
        "5": ("Pipeline completo", example_5_full_pipeline),
    }
    
    print("\nEjemplos disponibles:")
    for key, (desc, _) in examples.items():
        print(f"  {key}. {desc}")
    print("  0. Salir")
    
    try:
        choice = input("\nSelecciona un ejemplo (0-5): ").strip()
        
        if choice == "0":
            print("¡Hasta luego!")
            return
        
        if choice in examples:
            _, example_func = examples[choice]
            example_func()
        else:
            print("Opción inválida")
            
    except KeyboardInterrupt:
        print("\n\nInterrupción por usuario")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
