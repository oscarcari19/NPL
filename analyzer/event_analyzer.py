import logging
from typing import List, Dict, Any
from collections import defaultdict, deque
import statistics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EventAnalyzer:
    """Analiza eventos basados en detecciones YOLO con sliding window"""
    
    def __init__(self):
        """Inicializa el analizador de eventos con sliding window"""
        self.frame_history = {}  # Historial completo de frames
        self.window_size = 30  # Ventana de 30 frames para agregación
        self.frame_window = deque(maxlen=self.window_size)  # Cola circular de últimos 30 frames
        self.frame_count = 0
    
    def analyze(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analiza detecciones y genera eventos
        
        Args:
            detections: lista de detecciones de YOLO
            
        Returns:
            diccionario con información de evento
        """
        self.frame_count += 1
        
        # Contar clases detectadas en este frame
        class_counts = defaultdict(int)
        for detection in detections:
            class_name = detection["class_name"]
            class_counts[class_name] += 1
        
        # Guardar frame en historial y ventana
        frame_data = {
            "frame_number": self.frame_count,
            "total_detections": len(detections),
            "class_counts": dict(class_counts),
            "detections": detections
        }
        
        self.frame_history[self.frame_count] = frame_data
        self.frame_window.append(frame_data)
        
        # Analizar eventos
        events = self._detect_events(class_counts, len(detections))
        frame_data["events"] = events
        
        return frame_data
    
    def _detect_events(self, class_counts: Dict[str, int], total_objects: int) -> List[Dict[str, Any]]:
        """
        Detecta eventos basados en reglas de lógica
        
        Args:
            class_counts: conteo de clases detectadas
            total_objects: total de objetos detectados
            
        Returns:
            lista de eventos detectados
        """
        events = []
        
        # Evento: Personas detectadas (siempre reportar)
        persons = class_counts.get("person", 0)
        if persons > 0:
            events.append({
                "type": "person_presence",
                "severity": "low",
                "description": f"{persons} persona(s) detectada(s)",
                "details": {
                    "person_count": persons
                }
            })
        
        # Evento: Riesgo de tráfico (persona + moto sin casco)
        motorcycles = class_counts.get("motorcycle", 0)
        
        if persons > 0 and motorcycles > 0:
            # Asumir que no hay casco si no se detecta explícitamente
            events.append({
                "type": "traffic_risk",
                "severity": "high",
                "description": "Persona(s) en motocicleta detectada(s)",
                "details": {
                    "persons": persons,
                    "motorcycles": motorcycles,
                    "risk_factor": "Posible conducción sin casco"
                }
            })
        
        # Evento: Aglomeración de personas (>5)
        if persons > 5:
            events.append({
                "type": "crowding",
                "severity": "medium",
                "description": f"Aglomeración detectada: {persons} personas",
                "details": {
                    "person_count": persons,
                    "threshold": 5
                }
            })
        
        # Evento: Detección de vehículos
        cars = class_counts.get("car", 0)
        trucks = class_counts.get("truck", 0)
        buses = class_counts.get("bus", 0)
        vehicles = cars + trucks + buses
        
        if vehicles > 0:
            events.append({
                "type": "vehicle_presence",
                "severity": "low",
                "description": f"Vehículos detectados en escena",
                "details": {
                    "cars": cars,
                    "trucks": trucks,
                    "buses": buses,
                    "total_vehicles": vehicles
                }
            })
        
        # Evento: Objetos varios
        for class_name, count in class_counts.items():
            if class_name not in ["person", "motorcycle", "car", "truck", "bus"]:
                events.append({
                    "type": "object_detection",
                    "severity": "low",
                    "description": f"{count} {class_name}(s) detectado(s)",
                    "details": {
                        "object_type": class_name,
                        "count": count
                    }
                })
        
        return events
    
    def get_frame_summary(self, frame_number: int = None) -> Dict[str, Any]:
        """Obtiene el resumen de un frame específico"""
        if frame_number is None:
            frame_number = self.frame_count
        
        if frame_number in self.frame_history:
            return self.frame_history[frame_number]
        else:
            return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Calcula estadísticas agregadas de la ventana de 30 frames
        
        Returns:
            diccionario con estadísticas de la ventana actual
        """
        if not self.frame_window:
            return {
                "window_frames": 0,
                "class_statistics": {},
                "total_detections": {"avg": 0, "max": 0, "min": 0},
                "window_start_frame": self.frame_count,
                "window_end_frame": self.frame_count
            }
        
        # Recopilar datos de todos los frames en la ventana
        window_frames = list(self.frame_window)
        num_frames = len(window_frames)
        
        # Estadísticas de detecciones totales
        total_detections = [f["total_detections"] for f in window_frames]
        
        # Agregación por clase
        class_stats = defaultdict(lambda: {"counts": []})
        for frame_data in window_frames:
            for class_name, count in frame_data["class_counts"].items():
                class_stats[class_name]["counts"].append(count)
        
        # Calcular estadísticas por clase
        class_statistics = {}
        for class_name, data in class_stats.items():
            counts = data["counts"]
            class_statistics[class_name] = {
                "min": min(counts),
                "max": max(counts),
                "avg": sum(counts) / len(counts),
                "total": sum(counts),
                "frames_present": len(counts)
            }
        
        # Frame inicial y final de la ventana
        window_start_frame = window_frames[0]["frame_number"]
        window_end_frame = window_frames[-1]["frame_number"]
        
        return {
            "window_frames": num_frames,
            "window_size": self.window_size,
            "class_statistics": class_statistics,
            "total_detections": {
                "avg": sum(total_detections) / len(total_detections) if total_detections else 0,
                "max": max(total_detections) if total_detections else 0,
                "min": min(total_detections) if total_detections else 0,
                "total": sum(total_detections)
            },
            "window_start_frame": window_start_frame,
            "window_end_frame": window_end_frame
        }
    
    def get_window_events(self) -> List[Dict[str, Any]]:
        """Obtiene todos los eventos de la ventana actual"""
        events = []
        for frame_data in self.frame_window:
            events.extend(frame_data.get("events", []))
        return events
    
    def reset(self):
        """Reinicia el analizador"""
        self.frame_history.clear()
        self.frame_count = 0


if __name__ == "__main__":
    analyzer = EventAnalyzer()
    
    # Test con detecciones simuladas
    test_detections = [
        {"class_name": "person", "class_id": 0, "confidence": 0.95, "bbox": {}},
        {"class_name": "motorcycle", "class_id": 1, "confidence": 0.90, "bbox": {}},
        {"class_name": "person", "class_id": 0, "confidence": 0.88, "bbox": {}}
    ]
    
    result = analyzer.analyze(test_detections)
    print(f"Análisis de frame: {result}")
