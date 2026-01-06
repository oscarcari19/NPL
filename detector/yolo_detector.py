import torch
import logging
from ultralytics import YOLO
from typing import List, Dict, Any
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class YOLODetector:
    """Detector de objetos usando YOLO11n con CUDA (OBLIGATORIO)"""
    
    def __init__(self, model_name: str = "yolo11n.pt"):
        """
        Inicializa el detector YOLO11n
        
        Args:
            model_name: nombre del modelo (yolo11n.pt es el más liviano)
            
        NOTA: CUDA es OBLIGATORIO - sin GPU no funcionará
        """
        # VERIFICAR CUDA DISPONIBLE
        if not torch.cuda.is_available():
            logger.error("ERROR CRÍTICO: CUDA no está disponible")
            logger.error("Este sistema REQUIERE GPU NVIDIA con CUDA")
            logger.error("Instala: CUDA Toolkit 11.8+ y cuDNN")
            raise RuntimeError("CUDA es obligatorio para este sistema")
        
        self.model_name = model_name
        self.device = "cuda"  # SIEMPRE CUDA
        self.model = None
        self.class_names = {}
        
        # Buscar modelo localmente primero
        self.model_path = self._find_model(model_name)
        
    def _find_model(self, model_name: str) -> Path:
        """Busca el modelo localmente"""
        # Ruta esperada en la carpeta proyecto
        project_root = Path(__file__).parent.parent
        model_paths = [
            project_root / model_name,
            project_root / "models" / model_name,
            Path(model_name),
        ]
        
        for path in model_paths:
            if path.exists():
                logger.info(f"Modelo encontrado localmente: {path}")
                return path
        
        logger.warning(f"Modelo no encontrado localmente, usando Ultralytics HUB")
        return None
        
    def load_model(self) -> bool:
        """Carga el modelo YOLO11n desde ruta local o descarga"""
        try:
            if self.model_path and self.model_path.exists():
                logger.info(f"Cargando YOLO11n desde: {self.model_path}")
                self.model = YOLO(str(self.model_path))
            else:
                logger.info(f"Descargando YOLO11n: {self.model_name}")
                self.model = YOLO(self.model_name)
            
            # SIEMPRE en CUDA
            self.model.to(self.device)
            
            # Obtener nombres de clases
            self.class_names = self.model.names
            
            # Compilar CUDA
            logger.info("Compilando CUDA...")
            dummy = torch.randn(1, 3, 640, 640).to(self.device)
            _ = self.model.predict(dummy, verbose=False)
            
            logger.info(f"✓ YOLO11n cargado en CUDA exitosamente")
            return True
            
        except Exception as e:
            logger.error(f"Error al cargar YOLO11n: {e}")
            raise RuntimeError(f"No se pudo cargar YOLO11n: {e}")
    
    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Realiza detección en un frame
        
        Args:
            frame: imagen en formato OpenCV (BGR)
            
        Returns:
            lista de detecciones estructuradas
        """
        if self.model is None:
            logger.warning("Modelo no cargado")
            return []
        
        try:
            # Realizar predicción
            results = self.model.predict(frame, verbose=False, conf=0.5)
            
            detections = []
            for result in results:
                # Iterar sobre cada detección en el resultado
                if result.boxes is not None:
                    for i, box in enumerate(result.boxes):
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = self.class_names.get(class_id, f"unknown_{class_id}")
                        
                        # Coordenadas del bounding box
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        detections.append({
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": confidence,
                            "bbox": {
                                "x1": float(x1),
                                "y1": float(y1),
                                "x2": float(x2),
                                "y2": float(y2)
                            }
                        })
            
            return detections
            
        except Exception as e:
            logger.error(f"Error durante detección: {e}")
            return []
    
    def get_device_info(self) -> Dict[str, Any]:
        """Retorna información del dispositivo"""
        return {
            "device": self.device,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        }


if __name__ == "__main__":
    detector = YOLODetector()
    
    # Mostrar información del dispositivo
    device_info = detector.get_device_info()
    print(f"Device Info: {device_info}")
    
    # Cargar modelo
    if detector.load_model():
        print("Modelo cargado correctamente")
        print(f"Clases disponibles: {detector.class_names}")
