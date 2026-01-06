import cv2
import logging
from typing import Optional, Tuple, Any

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoStream:
    """Captura de video en tiempo real desde webcam, USB o cámara virtual OBS"""
    
    def __init__(self, camera_index: int = 0, frame_width: int = 640, frame_height: int = 480):
        """
        Inicializa la captura de video
        
        Args:
            camera_index: 0=webcam, 1=USB, 2=OBS Virtual
            frame_width: ancho del frame
            frame_height: alto del frame
        """
        self.camera_index = camera_index
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.cap = None
        self.is_open = False
        
    def start(self) -> bool:
        """Inicia la captura de video"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            
            if not self.cap.isOpened():
                logger.error(f"No se pudo abrir la cámara en índice {self.camera_index}")
                return False
            
            # Configurar resolución
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.is_open = True
            logger.info(f"Cámara iniciada (índice: {self.camera_index})")
            return True
            
        except Exception as e:
            logger.error(f"Error al iniciar cámara: {e}")
            return False
    
    def read_frame(self) -> Tuple[bool, Optional[Any]]:
        """Lee un frame de la cámara"""
        if not self.is_open or self.cap is None:
            return False, None
        
        try:
            ret, frame = self.cap.read()
            if not ret:
                logger.warning("No se pudo leer frame")
                return False, None
            return True, frame
            
        except Exception as e:
            logger.error(f"Error al leer frame: {e}")
            return False, None
    
    def release(self):
        """Libera la cámara"""
        if self.cap is not None:
            self.cap.release()
            self.is_open = False
            logger.info("Cámara liberada")
    
    def __del__(self):
        """Libera la cámara al destruir objeto"""
        self.release()


def list_available_cameras(max_cameras: int = 5) -> list:
    """Lista cámaras disponibles en el sistema"""
    available = []
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            available.append(i)
            cap.release()
    return available


if __name__ == "__main__":
    # Test de cámaras disponibles
    cameras = list_available_cameras()
    print(f"Cámaras disponibles: {cameras}")
    
    if cameras:
        stream = VideoStream(camera_index=cameras[0])
        if stream.start():
            print("Presiona 'q' para salir")
            while True:
                ret, frame = stream.read_frame()
                if not ret:
                    break
                
                cv2.imshow("Video Stream", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            stream.release()
            cv2.destroyAllWindows()
