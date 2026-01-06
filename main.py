import logging
import sys
import time
import cv2
import torch
from pathlib import Path

# Verificar CUDA antes de cargar cualquier cosa
if not torch.cuda.is_available():
    print("="*60)
    print("ERROR CRÍTICO: CUDA NO DETECTADO")
    print("="*60)
    print("Este sistema REQUIERE GPU NVIDIA con CUDA")
    print("Verifica:")
    print("  1. GPU NVIDIA conectada (nvidia-smi)")
    print("  2. CUDA Toolkit 11.8+ instalado")
    print("  3. Drivers NVIDIA actualizados")
    print("="*60)
    sys.exit(1)

# Agregar rutas de módulos
sys.path.insert(0, str(Path(__file__).parent))

from camera.video_stream import VideoStream, list_available_cameras
from detector.yolo_detector import YOLODetector
from analyzer.event_analyzer import EventAnalyzer
from nlp.report_generator import ReportGenerator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class IntelligentReportingSystem:
    """Sistema inteligente de detección y generación automática de reportes"""
    
    def __init__(self, camera_index: int = 0, model_name: str = "t5-small", 
                 display: bool = True):
        """
        Inicializa el sistema
        
        Args:
            camera_index: índice de cámara (0=webcam, 1=USB, 2=OBS)
            model_name: modelo NLP a usar
            display: mostrar video con detecciones
            
        NOTA: CUDA es OBLIGATORIO
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA es requerido - no se encontró GPU")
        
        self.camera_index = camera_index
        self.display = display
        self.running = False
        
        # Inicializar componentes (CUDA es forzado)
        self.video_stream = VideoStream(camera_index=camera_index)
        self.detector = YOLODetector()  # Sin parámetro use_cuda
        self.analyzer = EventAnalyzer()
        self.report_generator = ReportGenerator(model_name=model_name)  # Sin parámetro use_cuda
        
        # Estadísticas
        self.frame_count = 0
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.report_interval = 30  # Generar reporte cada 30 frames
        
    def initialize(self) -> bool:
        """Inicializa todos los componentes del sistema"""
        logger.info("=" * 60)
        logger.info("SISTEMA INTELIGENTE DE DETECCIÓN Y REPORTES")
        logger.info("GPU CUDA OBLIGATORIO")
        logger.info("=" * 60)
        
        # Información de cámara
        logger.info("\n[1/4] Inicializando captura de video...")
        if not self.video_stream.start():
            logger.error("Error al inicializar cámara")
            return False
        logger.info(f"✓ Cámara iniciada (índice: {self.camera_index})")
        
        # Cargar detector YOLO
        logger.info("\n[2/4] Cargando modelo YOLO11n (CUDA obligatorio)...")
        try:
            if not self.detector.load_model():
                logger.error("Error al cargar YOLO11n")
                return False
        except RuntimeError as e:
            logger.error(f"Error crítico: {e}")
            return False
        
        device_info = self.detector.get_device_info()
        logger.info(f"✓ YOLO11n cargado en CUDA")
        logger.info(f"  - GPU: {device_info['gpu_name']}")
        logger.info(f"  - CUDA: {device_info['cuda_version']}")
        
        # Cargar modelo NLP
        logger.info("\n[3/4] Cargando modelo NLP (CUDA obligatorio)...")
        try:
            if not self.report_generator.load_model():
                logger.error("Error al cargar modelo NLP")
                return False
        except RuntimeError as e:
            logger.error(f"Error crítico: {e}")
            return False
        
        logger.info(f"✓ Modelo NLP cargado: {self.report_generator.model_name}")
        
        logger.info("\n[4/4] Sistema inicializado correctamente")
        logger.info("=" * 60)
        
        return True
    
    def process_frame(self, frame) -> dict:
        """
        Procesa un frame a través del pipeline completo
        
        Args:
            frame: frame de video en formato OpenCV
            
        Returns:
            diccionario con resultados del procesamiento
        """
        # Detección con YOLO
        detections = self.detector.detect(frame)
        
        # Análisis de eventos
        event_summary = self.analyzer.analyze(detections)
        
        # Obtener estadísticas de la ventana (si hay 30+ frames)
        statistics = None
        if self.frame_count >= 30:
            statistics = self.analyzer.get_statistics()
        
        # Generación de reporte en texto
        text_report = None
        pdf_path = None
        
        if self.frame_count % self.report_interval == 0 and event_summary.get("events"):
            # Generar reporte en texto
            text_report = self.report_generator.generate_report(event_summary, statistics)
            
            # Generar reporte en PDF
            pdf_path = self.report_generator.generate_pdf_report(
                self.frame_count, 
                event_summary, 
                statistics
            )
        
        return {
            "detections": detections,
            "event_summary": event_summary,
            "text_report": text_report,
            "pdf_path": pdf_path,
            "statistics": statistics
        }
    
    def draw_detections(self, frame, detections):
        """Dibuja bounding boxes en el frame"""
        for det in detections:
            bbox = det["bbox"]
            x1, y1, x2, y2 = int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"])
            
            # Dibujar bounding box
            color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Etiqueta
            label = f"{det['class_name']} ({det['confidence']:.2f})"
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def run(self):
        """Ejecuta el pipeline principal en tiempo real"""
        if not self.initialize():
            logger.error("No se pudo inicializar el sistema")
            return
        
        self.running = True
        logger.info("\nIniciando procesamiento de video...")
        logger.info("Presiona 'q' para salir\n")
        
        try:
            while self.running:
                # Leer frame
                ret, frame = self.video_stream.read_frame()
                if not ret:
                    logger.warning("No se pudo leer frame")
                    break
                
                self.frame_count += 1
                
                # Procesar frame
                result = self.process_frame(frame)
                detections = result["detections"]
                event_summary = result["event_summary"]
                text_report = result["text_report"]
                pdf_path = result["pdf_path"]
                statistics = result["statistics"]
                
                # Mostrar detecciones en video
                if self.display:
                    frame_display = self.draw_detections(frame, detections)
                    
                    # Mostrar información
                    info_text = f"Frame: {self.frame_count} | Detecciones: {len(detections)}"
                    cv2.putText(frame_display, info_text, (10, 30),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    cv2.imshow("Real-time Detection", frame_display)
                    
                    # Control de salida
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.running = False
                
                # Mostrar eventos en consola
                if event_summary.get("events"):
                    logger.info(f"\n[FRAME {self.frame_count}] Eventos detectados:")
                    for event in event_summary["events"]:
                        logger.info(f"  - [{event['severity'].upper()}] {event['description']}")
                
                # Mostrar reporte generado
                if text_report:
                    logger.info(f"\n[REPORTE - FRAME {self.frame_count}]")
                    logger.info(f"{text_report}\n")
                    
                    # Notificar si PDF fue generado
                    if pdf_path:
                        logger.info(f"📄 PDF generado: {pdf_path}\n")
                
                # Calcular FPS
                self.fps_counter += 1
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    fps = self.fps_counter / (current_time - self.last_fps_time)
                    logger.info(f"FPS: {fps:.2f}")
                    self.fps_counter = 0
                    self.last_fps_time = current_time
        
        except KeyboardInterrupt:
            logger.info("\nInterrupción por usuario")
        except Exception as e:
            logger.error(f"Error durante ejecución: {e}", exc_info=True)
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Detiene el sistema y libera recursos"""
        logger.info("\nDeteniendo sistema...")
        self.running = False
        self.video_stream.release()
        if self.display:
            cv2.destroyAllWindows()
        logger.info("Sistema detenido correctamente")


def main():
    """Función principal"""
    # Listar cámaras disponibles
    available_cameras = list_available_cameras()
    logger.info(f"Cámaras disponibles: {available_cameras}")
    
    if not available_cameras:
        logger.error("No hay cámaras disponibles en el sistema")
        return
    
    # Seleccionar cámara
    print("\nCámaras disponibles:")
    for i, cam_id in enumerate(available_cameras):
        print(f"  {i}: Cámara {cam_id}")
    
    try:
        selection = input("\nSelecciona el índice de cámara (default: 0): ").strip()
        camera_index = available_cameras[int(selection) if selection else 0]
    except (ValueError, IndexError):
        camera_index = available_cameras[0]
        logger.info(f"Usando cámara por defecto: {camera_index}")
    
    # Opciones
    model_name = "t5-small"
    display = True
    
    # CUDA ES OBLIGATORIO - sin try/except especial
    try:
        system = IntelligentReportingSystem(
            camera_index=camera_index,
            model_name=model_name,
            display=display
        )
    except RuntimeError as e:
        logger.error(f"Error crítico: {e}")
        return
    
    # Ejecutar
    system.run()


if __name__ == "__main__":
    main()
