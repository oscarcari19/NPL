import logging
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, pipeline
from typing import Dict, Any, List
from datetime import datetime
from pathlib import Path
import os

# Importar reportlab para PDF
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generador de reportes en PDF con estadísticas agregadas de sliding window"""
    
    def __init__(self, model_name: str = "t5-small"):
        """
        Inicializa el generador de reportes
        
        Args:
            model_name: modelo a usar ("t5-small", "t5-base", "facebook/bart-large-cnn")
            
        NOTA: CUDA es OBLIGATORIO
        """
        # VERIFICAR CUDA
        if not torch.cuda.is_available():
            logger.error("ERROR: CUDA no disponible")
            raise RuntimeError("CUDA es obligatorio para NLP")
        
        self.model_name = model_name
        self.device = "cuda"  # SIEMPRE CUDA
        self.tokenizer = None
        self.model = None
        self.summarizer = None
        
        # Crear carpeta de reportes si no existe
        self.reports_dir = Path("reportes")
        self.reports_dir.mkdir(exist_ok=True)
        
    def load_model(self) -> bool:
        """Carga el modelo T5 o BART"""
        try:
            logger.info(f"Cargando modelo NLP: {self.model_name} en {self.device}")
            
            if "t5" in self.model_name:
                self.tokenizer = T5Tokenizer.from_pretrained(self.model_name)
                self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
                self.model.to(self.device)
            else:
                # Para BART u otros modelos
                self.summarizer = pipeline(
                    "summarization",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1
                )
            
            logger.info("Modelo NLP cargado exitosamente")
            return True
            
        except Exception as e:
            logger.error(f"Error al cargar modelo NLP: {e}")
            return False
    
    def generate_report(self, 
                       event_summary: Dict[str, Any],
                       statistics: Dict[str, Any] = None,
                       max_length: int = 150) -> str:
        """
        Genera un reporte en lenguaje natural
        
        Args:
            event_summary: resumen del evento y detecciones del frame actual
            statistics: estadísticas agregadas de sliding window (30 frames)
            max_length: longitud máxima del reporte
            
        Returns:
            texto del reporte en lenguaje natural
        """
        try:
            class_counts = event_summary.get("class_counts", {})
            events = event_summary.get("events", [])
            
            # Usar plantillas basadas en estadísticas si están disponibles
            if statistics and statistics.get("class_statistics"):
                report = self._generate_with_statistics(statistics, events)
            else:
                # Usar plantillas simples para frame actual
                report = self._generate_from_template(class_counts, events)
            
            return report.strip()
            
        except Exception as e:
            logger.error(f"Error al generar reporte: {e}")
            return "Error en generación de reporte"
    
    def _generate_with_statistics(self, 
                                  statistics: Dict[str, Any], 
                                  events: List[Dict]) -> str:
        """Genera reporte usando estadísticas agregadas de 30 frames"""
        stats = statistics.get("class_statistics", {})
        total_stats = statistics.get("total_detections", {})
        
        if not stats:
            return "No hay datos estadísticos disponibles."
        
        report_parts = []
        
        # Información del período
        window_start = statistics.get("window_start_frame", 0)
        window_end = statistics.get("window_end_frame", 0)
        report_parts.append(f"Análisis de frames {window_start}-{window_end} (ventana de 30 frames)")
        
        # Detecciones promedio
        avg_detections = total_stats.get("avg", 0)
        max_detections = total_stats.get("max", 0)
        report_parts.append(f"Detecciones promedio: {avg_detections:.1f}, Máximo: {max_detections}")
        
        # Información por clase
        class_info = []
        for class_name, stats_dict in sorted(stats.items()):
            avg = stats_dict.get("avg", 0)
            max_count = stats_dict.get("max", 0)
            frames_present = stats_dict.get("frames_present", 0)
            presence_pct = (frames_present / 30) * 100 if frames_present > 0 else 0
            
            class_info.append(
                f"{class_name}: promedio {avg:.1f} (máx {max_count}), "
                f"presente en {presence_pct:.0f}% de frames"
            )
        
        if class_info:
            report_parts.append("Por clase: " + "; ".join(class_info))
        
        # Alertas/Eventos
        if events:
            high_severity = [e for e in events if e.get("severity") == "high"]
            medium_severity = [e for e in events if e.get("severity") == "medium"]
            
            if high_severity:
                alerts = " ".join([e.get("description", "") for e in high_severity])
                report_parts.append(f"⚠️ ALERTAS DETECTADAS: {alerts}")
            
            if medium_severity:
                warnings = " ".join([e.get("description", "") for e in medium_severity])
                report_parts.append(f"Advertencia: {warnings}")
        else:
            report_parts.append("Estado: Normal - Sin alertas detectadas")
        
        return "\n".join(report_parts)
    
    def _generate_from_template(self, class_counts: Dict[str, int], events: List[Dict]) -> str:
        """Genera reporte usando plantillas - para frame actual"""
        if not class_counts:
            return "No hay objetos detectados en la escena."
        
        # Contar objetos por tipo
        report_parts = []
        
        # Objetos principales
        objects_desc = []
        for obj_type, count in sorted(class_counts.items()):
            if count == 1:
                objects_desc.append(f"una {obj_type}")
            elif count == 2:
                objects_desc.append(f"dos {obj_type}s")
            elif count <= 5:
                num_word = {3: "tres", 4: "cuatro", 5: "cinco"}.get(count, str(count))
                objects_desc.append(f"{num_word} {obj_type}s")
            else:
                objects_desc.append(f"{count} {obj_type}s")
        
        if objects_desc:
            objects_str = ", ".join(objects_desc)
            report_parts.append(f"Se detectaron: {objects_str}.")
        
        # Eventos/Alertas
        if events:
            high_severity = [e for e in events if e.get("severity") == "high"]
            medium_severity = [e for e in events if e.get("severity") == "medium"]
            
            if high_severity:
                alert_desc = " ".join([e.get("description", "") for e in high_severity])
                report_parts.append(f"⚠️ ALERTA: {alert_desc}")
            
            if medium_severity:
                warning_desc = " ".join([e.get("description", "") for e in medium_severity])
                report_parts.append(f"Advertencia: {warning_desc}")
        
        return " ".join(report_parts) if report_parts else "Escena detectada sin alertas."
    
    def generate_pdf_report(self, 
                           frame_number: int,
                           event_summary: Dict[str, Any],
                           statistics: Dict[str, Any] = None,
                           frame_image_path: str = None) -> str:
        """
        Genera un reporte en PDF con formato profesional
        
        Args:
            frame_number: número del frame
            event_summary: resumen del evento
            statistics: estadísticas de sliding window
            frame_image_path: ruta a imagen del frame (opcional)
            
        Returns:
            ruta del archivo PDF generado
        """
        try:
            # Nombre del archivo PDF
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pdf_filename = f"reporte_frame_{frame_number}_{timestamp}.pdf"
            pdf_path = self.reports_dir / pdf_filename
            
            # Crear PDF
            doc = SimpleDocTemplate(
                str(pdf_path),
                pagesize=letter,
                rightMargin=0.75*inch,
                leftMargin=0.75*inch,
                topMargin=0.75*inch,
                bottomMargin=0.75*inch
            )
            
            # Elementos del PDF
            elements = []
            styles = getSampleStyleSheet()
            
            # Estilo personalizado para títulos
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#1a1a1a'),
                spaceAfter=30,
                alignment=1  # Centro
            )
            
            heading_style = ParagraphStyle(
                'CustomHeading',
                parent=styles['Heading2'],
                fontSize=14,
                textColor=colors.HexColor('#0066cc'),
                spaceAfter=12,
                spaceBefore=12
            )
            
            # Título
            elements.append(Paragraph("REPORTE DE DETECCIÓN EN TIEMPO REAL", title_style))
            elements.append(Spacer(1, 12))
            
            # Información general
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            info_text = f"<b>Fecha y Hora:</b> {timestamp_str}<br/><b>Frame:</b> {frame_number}"
            elements.append(Paragraph(info_text, styles['Normal']))
            elements.append(Spacer(1, 20))
            
            # Imagen del frame si está disponible
            if frame_image_path and os.path.exists(frame_image_path):
                try:
                    img = Image(frame_image_path, width=6*inch, height=4*inch)
                    elements.append(img)
                    elements.append(Spacer(1, 12))
                except Exception as e:
                    logger.warning(f"No se pudo insertar imagen: {e}")
            
            # Sección de Detecciones
            elements.append(Paragraph("Detecciones Actuales", heading_style))
            
            class_counts = event_summary.get("class_counts", {})
            if class_counts:
                # Tabla de detecciones
                detection_data = [["Objeto", "Cantidad"]]
                for obj_type, count in sorted(class_counts.items()):
                    detection_data.append([obj_type.capitalize(), str(count)])
                
                table = Table(detection_data, colWidths=[3*inch, 1*inch])
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0066cc')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 12),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                
                elements.append(table)
                elements.append(Spacer(1, 20))
            else:
                elements.append(Paragraph("No hay detecciones en este frame.", styles['Normal']))
                elements.append(Spacer(1, 20))
            
            # Sección de Estadísticas (si hay datos)
            if statistics and statistics.get("class_statistics"):
                elements.append(Paragraph("Estadísticas de Ventana (30 frames)", heading_style))
                
                stats = statistics.get("class_statistics", {})
                window_start = statistics.get("window_start_frame", 0)
                window_end = statistics.get("window_end_frame", 0)
                
                info = f"Frames {window_start} - {window_end}<br/>"
                elements.append(Paragraph(info, styles['Normal']))
                
                # Tabla de estadísticas
                stat_data = [["Objeto", "Promedio", "Máximo", "Mínimo", "Frames (%)"]]
                for class_name, stat_dict in sorted(stats.items()):
                    avg = stat_dict.get("avg", 0)
                    max_val = stat_dict.get("max", 0)
                    min_val = stat_dict.get("min", 0)
                    frames_pct = (stat_dict.get("frames_present", 0) / 30) * 100
                    
                    stat_data.append([
                        class_name.capitalize(),
                        f"{avg:.1f}",
                        f"{max_val}",
                        f"{min_val}",
                        f"{frames_pct:.0f}%"
                    ])
                
                stat_table = Table(stat_data, colWidths=[1.2*inch, 0.8*inch, 0.8*inch, 0.8*inch, 1*inch])
                stat_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0066cc')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 11),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black),
                    ('FONTSIZE', (0, 1), (-1, -1), 9)
                ]))
                
                elements.append(stat_table)
                elements.append(Spacer(1, 20))
            
            # Sección de Eventos/Alertas
            events = event_summary.get("events", [])
            if events:
                elements.append(Paragraph("Eventos y Alertas", heading_style))
                
                # Separar por severidad
                high_severity = [e for e in events if e.get("severity") == "high"]
                medium_severity = [e for e in events if e.get("severity") == "medium"]
                low_severity = [e for e in events if e.get("severity") == "low"]
                
                if high_severity:
                    elements.append(Paragraph("🔴 <b>Alertas Críticas (Alta Severidad)</b>", styles['Normal']))
                    for event in high_severity:
                        desc = event.get("description", "")
                        elements.append(Paragraph(f"• {desc}", styles['Normal']))
                    elements.append(Spacer(1, 12))
                
                if medium_severity:
                    elements.append(Paragraph("🟡 <b>Advertencias (Severidad Media)</b>", styles['Normal']))
                    for event in medium_severity:
                        desc = event.get("description", "")
                        elements.append(Paragraph(f"• {desc}", styles['Normal']))
                    elements.append(Spacer(1, 12))
                
                if low_severity and len(low_severity) <= 5:  # Mostrar solo si no hay muchas
                    elements.append(Paragraph("🟢 <b>Información General</b>", styles['Normal']))
                    for event in low_severity[:3]:  # Limitar a 3 eventos bajos
                        desc = event.get("description", "")
                        elements.append(Paragraph(f"• {desc}", styles['Normal']))
            else:
                elements.append(Paragraph("Estado: Normal - Sin eventos detectados", styles['Normal']))
            
            elements.append(Spacer(1, 20))
            
            # Pie de página
            footer_text = "Este reporte fue generado automáticamente por el Sistema Inteligente de Detección"
            elements.append(Paragraph(footer_text, styles['Normal']))
            
            # Construir PDF
            doc.build(elements)
            
            logger.info(f"PDF generado: {pdf_path}")
            return str(pdf_path)
            
        except Exception as e:
            logger.error(f"Error al generar PDF: {e}", exc_info=True)
            return None
