# report_utils.py
from fpdf import FPDF
import json
from datetime import datetime

class PDF(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 16)
        self.cell(0, 10, 'DermAI Pro - Analysis Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-20)
        self.set_font('Helvetica', 'I', 8)
        self.cell(0, 5, '© 2025 Team Tech Titans. This is an AI-powered analysis and not a substitute for professional medical diagnosis.', 0, 1, 'C')
        self.cell(0, 5, f'Page {self.page_no()}', 0, 0, 'C')

def create_pdf_report(data, paths):
    pdf = PDF()
    pdf.add_page()
    
    # Report Metadata
    pdf.set_font('Helvetica', '', 11)
    pdf.cell(0, 7, f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1, 'L')
    pdf.ln(10)

    # Prediction Summary
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, 'AI Prediction Summary', 0, 1, 'L')
    
    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(40, 8, 'Top Prediction:', 0, 0)
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(0, 8, data['predicted_class'], 0, 1)

    pdf.set_font('Helvetica', 'B', 12)
    pdf.cell(40, 8, 'Confidence:', 0, 0)
    pdf.set_font('Helvetica', '', 12)
    pdf.cell(0, 8, f"{float(data['confidence']):.2%}", 0, 1)
    pdf.ln(5)

    # --- **NEW**: Dermoscopic Feature Analysis Section ---
    if 'dermoscopic_features' in data:
        pdf.set_font('Helvetica', 'B', 14)
        pdf.cell(0, 10, 'Dermoscopic Feature Analysis', 0, 1, 'L')
        
        features = data['dermoscopic_features']
        
        pdf.set_font('Helvetica', 'B', 10)
        pdf.cell(60, 8, "Feature", 1, 0, 'C')
        pdf.cell(60, 8, "Assessment", 1, 0, 'C')
        pdf.cell(60, 8, "Score", 1, 1, 'C')
        
        pdf.set_font('Helvetica', '', 10)
        pdf.cell(60, 8, "Asymmetry", 1, 0)
        pdf.cell(60, 8, features['asymmetry']['assessment'], 1, 0, 'C')
        pdf.cell(60, 8, features['asymmetry']['score'], 1, 1, 'R')
        
        pdf.cell(60, 8, "Border Irregularity", 1, 0)
        pdf.cell(60, 8, features['border']['assessment'], 1, 0, 'C')
        pdf.cell(60, 8, features['border']['score'], 1, 1, 'R')

        pdf.cell(60, 8, "Color Variation", 1, 0)
        pdf.cell(60, 8, features['color']['assessment'], 1, 0, 'C')
        pdf.cell(60, 8, features['color']['score'], 1, 1, 'R')
        pdf.ln(10)
    
    # Images: Original and Heatmap
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, 'Input Images', 0, 1, 'L')
    
    page_width = pdf.w - 2 * pdf.l_margin
    image_width = (page_width - 10) / 2
    
    pdf.image(paths['original'], x=pdf.get_x(), y=pdf.get_y(), w=image_width)
    pdf.image(paths['heatmap'], x=pdf.get_x() + image_width + 10, y=pdf.get_y(), w=image_width)
    pdf.ln(image_width + 10)

    # Prediction Visualizations
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, 'Prediction Visualizations', 0, 1, 'L')
    
    chart_width = page_width * 0.9
    x_centered = (pdf.w - chart_width) / 2
    
    if 'bar_chart' in paths:
        pdf.image(paths['bar_chart'], x=x_centered, w=chart_width)
        pdf.ln(5)
    if 'pie_chart' in paths:
        pdf.image(paths['pie_chart'], x=x_centered, w=chart_width)
        pdf.ln(5)
    if 'treemap' in paths: # Add treemap to PDF
        pdf.image(paths['treemap'], x=x_centered, w=chart_width)
        pdf.ln(5)

    # Raw Probabilities Table
    pdf.add_page()
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(0, 10, 'Full Probability Distribution', 0, 1, 'L')
    
    pdf.set_font('Helvetica', 'B', 10)
    pdf.cell(page_width/2, 8, 'Lesion Type', 1, 0, 'C')
    pdf.cell(page_width/2, 8, 'Probability', 1, 1, 'C')

    pdf.set_font('Helvetica', '', 10)
    pie_chart_data = json.loads(data['pie_chart_json'])['data'][0]
    probabilities = sorted(zip(pie_chart_data['labels'], pie_chart_data['values']), key=lambda item: float(item[1]), reverse=True)
    
    for label, prob in probabilities:
        pdf.cell(page_width/2, 8, label, 1, 0)
        pdf.cell(page_width/2, 8, f"{float(prob) * 100:.2f}%", 1, 1, 'R')
    
    return pdf.output(dest='S').encode('latin-1')