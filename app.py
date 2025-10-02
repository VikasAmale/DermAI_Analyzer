# app.py
from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image
import numpy as np
import io
import base64
import os
import tempfile
import plotly.graph_objects as go
import pandas as pd
import json
import sqlite3
from datetime import datetime
import uuid

# Make sure ml_utils.py and report_utils.py are in the same directory
from ml_utils import load_models_and_class_names, perform_prediction, analyze_dermoscopic_features
from report_utils import create_pdf_report

app = Flask(__name__)
DB_FILE = "analysis_history.db"

# --- Database Setup ---
def init_db():
    """Initializes the SQLite database and creates the history table if it doesn't exist."""
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id TEXT PRIMARY KEY,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            thumbnail_b64 TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

with app.app_context():
    load_models_and_class_names()
    init_db()

# --- Utility Functions ---
def encode_image_to_base64(image_array, format="PNG"):
    """Converts a NumPy image array to a Base64 string."""
    img = Image.fromarray(image_array.astype('uint8'))
    buffer = io.BytesIO()
    img.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

def save_plotly_fig_from_json(fig_json):
    """Saves a Plotly figure from its JSON representation to a temporary PNG file."""
    fig = go.Figure(json.loads(fig_json))
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_file:
        fig.write_image(temp_file.name)
        return temp_file.name

# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    """Renders the main page."""
    return render_template('index.html')

@app.route('/history', methods=['GET'])
def get_history():
    """Fetches all analysis history records from the database."""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT id, strftime('%Y-%m-%d %H:%M', timestamp) as timestamp, thumbnail_b64, prediction, confidence FROM history ORDER BY timestamp DESC")
    records = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return jsonify(records)

@app.route('/analyze', methods=['POST'])
def analyze():
    """Handles the image analysis request, performs dermoscopic analysis, and saves to history."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    try:
        image = Image.open(file.stream).convert("RGB")
        
        # Perform AI classification
        results = perform_prediction(image)
        if "error" in results:
            return jsonify(results), 400

        # **NEW FEATURE**: Perform Dermoscopic (ABCDE) feature analysis
        derm_features = analyze_dermoscopic_features(image)

        # Encode images for response
        original_img_b64 = encode_image_to_base64(np.array(image))
        heatmap_b64 = encode_image_to_base64(results['heatmap'])

        # --- Save to History Database ---
        thumbnail = image.copy()
        thumbnail.thumbnail((100, 100))
        thumb_b64 = encode_image_to_base64(np.array(thumbnail), format="JPEG")

        conn = sqlite3.connect(DB_FILE)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO history (id, thumbnail_b64, prediction, confidence) VALUES (?, ?, ?, ?)",
            (str(uuid.uuid4()), f"data:image/jpeg;base64,{thumb_b64}", results['predicted_class'], results['confidence'])
        )
        conn.commit()
        conn.close()
        # --- End of History Save ---

        df = pd.DataFrame({
            "Lesion Type": results['class_names'], 
            "Probability": results['probabilities']
        }).sort_values("Probability", ascending=False)

        lesion_types_list = df['Lesion Type'].tolist()
        probabilities_list = df['Probability'].tolist()
        probabilities_percent_list = (df['Probability'] * 100).tolist()

        # --- Create Charts ---
        # 1. Bar Chart
        fig_bar = go.Figure(go.Bar(
            x=probabilities_percent_list, y=lesion_types_list, orientation='h',
            text=[f'{p:.2%}' for p in probabilities_list], textposition='outside', marker_color='#4f46e5'
        ))
        fig_bar.update_layout(
            title_text="Probability Distribution", title_font_color="white", title_x=0.5,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", 
            font={'color': '#94a3b8'}, yaxis=dict(autorange="reversed"),
            xaxis=dict(showgrid=False), margin=dict(t=60, b=20, l=20, r=20)
        )
        bar_chart_json = fig_bar.to_json()

        # 2. Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=results['confidence'] * 100,
            title={'text': f"<b>{results['predicted_class']}</b><br><span style='font-size:0.8em;color:lightgray'>Top Prediction Confidence</span>"},
            gauge={'axis': {'range': [None, 100]}, 'bar': {'color': "#4f46e5"}, 'bgcolor': "rgba(255, 255, 255, 0.1)"}
        ))
        fig_gauge.update_layout(height=300, paper_bgcolor="rgba(0,0,0,0)", font={'color': 'white'})
        gauge_chart_json = fig_gauge.to_json()

        # 3. Pie Chart
        fig_pie = go.Figure(go.Pie(
            labels=lesion_types_list, values=probabilities_list, hole=.4, textinfo='percent+label',
            marker={'colors': ['#4f46e5', '#6366f1', '#818cf8', '#a5b4fc', '#c7d2fe', '#e0e7ff', '#eef2ff'], 'line': {'color': '#0f172a', 'width': 2}}
        ))
        fig_pie.update_traces(hoverinfo='label+percent', textfont_size=14, insidetextorientation='radial')
        fig_pie.update_layout(
            title_text="Prediction Breakdown", title_font_color="white", title_x=0.5,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={'color': 'white'},
            showlegend=False, margin=dict(t=60, b=20, l=20, r=20)
        )
        pie_chart_json = fig_pie.to_json()
        
        # 4. **NEW FEATURE**: Treemap Chart
        fig_treemap = go.Figure(go.Treemap(
            labels=lesion_types_list, parents=[""] * len(df), values=probabilities_list,
            textinfo="label+percent root", marker_colors=probabilities_list, marker_colorscale='Blues'
        ))
        fig_treemap.update_layout(
            title_text="Probability Treemap", title_font_color="white", title_x=0.5,
            paper_bgcolor="rgba(0,0,0,0)", font={'color': 'white'}, margin=dict(t=60, b=20, l=20, r=20)
        )
        treemap_chart_json = fig_treemap.to_json()

        # Final JSON payload
        response_data = {
            "predicted_class": results['predicted_class'],
            "confidence": results['confidence'],
            "original_image": f"data:image/png;base64,{original_img_b64}",
            "heatmap_image": f"data:image/png;base64,{heatmap_b64}",
            "bar_chart_json": bar_chart_json,
            "gauge_chart_json": gauge_chart_json,
            "pie_chart_json": pie_chart_json,
            "treemap_chart_json": treemap_chart_json,
            "dermoscopic_features": derm_features # Add new feature data to response
        }
        
        return jsonify(response_data)

    except Exception as e:
        app.logger.error(f"Error during analysis: {e}")
        return jsonify({"error": "An internal error occurred during analysis."}), 500

@app.route('/download_report', methods=['POST'])
def download_report():
    """Generates and serves the PDF report."""
    data = request.json
    temp_files = {}
    
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_original, \
             tempfile.NamedTemporaryFile(delete=False, suffix=".png") as temp_heatmap:
            
            temp_original.write(base64.b64decode(data['original_image'].split(',')[1]))
            temp_heatmap.write(base64.b64decode(data['heatmap_image'].split(',')[1]))
            
            temp_files['original'] = temp_original.name
            temp_files['heatmap'] = temp_heatmap.name

        temp_files['bar_chart'] = save_plotly_fig_from_json(data['bar_chart_json'])
        temp_files['pie_chart'] = save_plotly_fig_from_json(data['pie_chart_json'])
        # Also save the new treemap for the report
        if 'treemap_chart_json' in data:
            temp_files['treemap'] = save_plotly_fig_from_json(data['treemap_chart_json'])
        
        pdf_bytes = create_pdf_report(data, temp_files)
        
        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f"DermAI_Report_{data['predicted_class'].replace(' ', '_')}.pdf"
        )
        
    except Exception as e:
        app.logger.error(f"Error generating PDF: {e}")
        return jsonify({"error": "Failed to generate PDF report."}), 500
        
    finally:
        for path in temp_files.values():
            if os.path.exists(path):
                os.unlink(path)

if __name__ == '__main__':
    app.run(debug=True)