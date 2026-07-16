import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
from datetime import datetime
import time
import os

# Page config
st.set_page_config(
    page_title="Worker Safety Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #0b0e14;
        color: #ffffff;
    }
    .stTabs [data-baseweb="tab-list"] button {
        color: #ffffff;
        background-color: #161c2b;
    }
    .metric-card {
        background-color: #161c2b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid rgba(59, 130, 246, 0.3);
        margin: 10px 0;
    }
    h1 {
        color: #3b82f6;
    }
    .violation {
        color: #ef4444;
        font-weight: bold;
    }
    .safe {
        color: #10b981;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# SETUP
# ═══════════════════════════════════════════════════════════════

@st.cache_resource
def load_model():
    """Load your trained best.pt model"""
    try:
        # Change this path to your best.pt location
        model_path = r'C:\Users\waqas\Desktop\worker_safety_project\best.pt'
        
        # Check if file exists
        if not os.path.exists(model_path):
            st.error(f"❌ Model not found at: {model_path}")
            st.info("Please copy best.pt to the project folder and update the path")
            return None
        
        # Load YOLO model
        model = YOLO(model_path)
        st.success(f"✅ Model loaded: {model_path}")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load labels
LABELS = [
    'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
    'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'
]

VIOLATION_CLASSES = ['NO-Hardhat', 'NO-Safety Vest', 'NO-Mask']

# ═══════════════════════════════════════════════════════════════
# DETECTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def run_detection(image, model, conf_threshold=0.5):
    """Run YOLO detection on image"""
    try:
        results = model.predict(image, conf=conf_threshold, verbose=False)
        
        detections = []
        for r in results:
            if r.boxes is not None:
                for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                    x1, y1, x2, y2 = map(int, box)
                    class_id = int(cls)
                    confidence = float(conf)
                    class_name = LABELS[class_id] if class_id < len(LABELS) else str(class_id)
                    
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'class': class_name,
                        'confidence': confidence,
                        'class_id': class_id
                    })
        
        return detections
    except Exception as e:
        st.error(f"Detection error: {e}")
        return []

def draw_detections(image, detections):
    """Draw bounding boxes on image"""
    img_copy = image.copy()
    
    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        class_name = det['class']
        conf = det['confidence']
        
        # Color: green for safe, red for violations
        is_violation = class_name in VIOLATION_CLASSES
        color = (0, 0, 255) if is_violation else (0, 255, 0)  # BGR format
        
        # Draw rectangle
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
        
        # Draw label
        label = f"{class_name} {conf:.2f}"
        cv2.putText(img_copy, label, (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return img_copy

def calculate_metrics(detections):
    """Calculate detection metrics"""
    total = len(detections)
    violations = sum(1 for d in detections if d['class'] in VIOLATION_CLASSES)
    safe = total - violations
    
    safe_classes = [d['class'] for d in detections if d['class'] not in VIOLATION_CLASSES]
    violation_list = [d['class'] for d in detections if d['class'] in VIOLATION_CLASSES]
    
    avg_confidence = np.mean([d['confidence'] for d in detections]) if detections else 0
    
    metrics = {
        'total_objects': total,
        'violations': violations,
        'safe_objects': safe,
        'compliance': (safe / total * 100) if total > 0 else 0,
        'avg_confidence': avg_confidence,
        'violation_classes': list(set(violation_list)),
        'safe_classes': list(set(safe_classes))
    }
    
    return metrics

# ═══════════════════════════════════════════════════════════════
# MAIN UI
# ═══════════════════════════════════════════════════════════════

st.title("🛡️ Worker Safety PPE Detection System")
st.markdown("AI-Powered Real-Time Monitoring | YOLOv8m + Custom Training")

# Load model first
st.info("Loading your trained model...")
model = load_model()

if model is None:
    st.error("Failed to load model! Please check the path.")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    conf_threshold = st.slider("Confidence Threshold", 0.1, 0.9, 0.5, 0.05)
    st.divider()
    st.info("""
    **PPE Classes Detected:**
    ✅ Hardhat, Mask, Safety Vest, Person, Safety Cone
    ❌ NO-Hardhat, NO-Mask, NO-Safety Vest
    🔧 machinery, vehicle
    """)

# Main tabs
tab1, tab2, tab3 = st.tabs(["📹 Live Camera", "📷 Upload Image", "📊 Model Metrics"])

# ═══════════════════════════════════════════════════════════════
# TAB 1 — LIVE CAMERA
# ═══════════════════════════════════════════════════════════════

with tab1:
    st.header("📹 Live Camera Detection")
    st.markdown("Start your camera to detect PPE in real-time")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        run_camera = st.checkbox("🎥 Start Camera Detection", value=False)
        camera_frame = st.empty()
        metrics_placeholder = st.empty()
    
    with col2:
        st.subheader("Status")
        status_placeholder = st.empty()
        fps_placeholder = st.empty()
    
    if run_camera:
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("❌ Cannot access camera! Check if camera is connected.")
            status_placeholder.error("Camera Error")
        else:
            status_placeholder.success("✅ Camera Active")
            stop_btn = st.button("🛑 Stop Camera")
            
            frame_count = 0
            start_time = time.time()
            detections_list = []
            
            while run_camera and not stop_btn:
                ret, frame = cap.read()
                
                if not ret:
                    st.error("Cannot read frame")
                    break
                
                frame_count += 1
                
                # Process every 5th frame for speed
                if frame_count % 5 == 0:
                    # Resize for faster processing
                    small_frame = cv2.resize(frame, (640, 480))
                    
                    # Run detection
                    detection_start = time.time()
                    detections = run_detection(small_frame, model, conf_threshold)
                    detection_time = time.time() - detection_start
                    detections_list = detections
                    
                    # Draw boxes
                    result_frame = draw_detections(small_frame, detections)
                    
                    # Add status banner
                    violations = [d for d in detections if d['class'] in VIOLATION_CLASSES]
                    
                    if violations:
                        cv2.rectangle(result_frame, (0, 0), (640, 50), (0, 0, 255), -1)
                        violation_text = ', '.join(set(d['class'] for d in violations))
                        text = f"⚠️ VIOLATION: {violation_text}"
                        cv2.putText(result_frame, text, (10, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    else:
                        cv2.rectangle(result_frame, (0, 0), (640, 50), (0, 255, 0), -1)
                        cv2.putText(result_frame, "✓ ALL SAFE", (10, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Add FPS
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    cv2.putText(result_frame, f"FPS: {fps:.1f}", (520, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    # Display
                    result_frame_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
                    camera_frame.image(result_frame_rgb, use_column_width=True)
                    
                    # FPS display
                    fps_placeholder.metric("FPS", f"{fps:.1f}")
                    
                    # Metrics
                    if detections_list:
                        metrics = calculate_metrics(detections_list)
                        with metrics_placeholder.container():
                            st.subheader("📊 Live Metrics")
                            m1, m2, m3 = st.columns(3)
                            with m1:
                                st.metric("Total Objects", metrics['total_objects'])
                            with m2:
                                st.metric("⚠️ Violations", metrics['violations'], 
                                         delta_color="inverse")
                            with m3:
                                st.metric("Compliance %", f"{metrics['compliance']:.1f}%")
                
                time.sleep(0.01)
            
            cap.release()
            status_placeholder.info("⏹️ Camera Stopped")

# ═══════════════════════════════════════════════════════════════
# TAB 2 — UPLOAD IMAGE
# ═══════════════════════════════════════════════════════════════

with tab2:
    st.header("📷 Upload Image for Analysis")
    st.markdown("Select an image to run detection and see detailed results")
    
    uploaded_file = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        # Run detection with spinner
        with st.spinner("🔍 Running detection on your image..."):
            detections = run_detection(image_array, model, conf_threshold)
        
        # Display results
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Detection Result")
            result_image = draw_detections(image_array, detections)
            st.image(result_image, caption="Annotated Image with Bounding Boxes", 
                    use_column_width=True)
        
        with col2:
            st.subheader("🎯 Analysis Results")
            
            metrics = calculate_metrics(detections)
            
            # Status badge
            st.divider()
            if metrics['violations'] == 0:
                st.success("✅ **WORKER IS SAFE**")
                st.write("All PPE requirements met!")
            else:
                st.error("⚠️ **VIOLATION DETECTED**")
                st.write(f"**Missing:** {', '.join(metrics['violation_classes'])}")
            
            st.divider()
            
            # Key Metrics
            st.write("### Key Metrics")
            st.metric("Total Objects Detected", metrics['total_objects'])
            st.metric("Violations Found", metrics['violations'])
            st.metric("Safe Objects", metrics['safe_objects'])
            st.metric("Compliance Rate", f"{metrics['compliance']:.1f}%")
            st.metric("Avg Confidence", f"{metrics['avg_confidence']:.2%}")
        
        # Detailed detections
        st.divider()
        st.subheader("📋 Detected Items Details")
        
        if detections:
            detection_df_data = []
            for i, det in enumerate(detections, 1):
                status = "⚠️ Violation" if det['class'] in VIOLATION_CLASSES else "✅ Safe"
                detection_df_data.append({
                    '#': i,
                    'Class': det['class'],
                    'Confidence': f"{det['confidence']:.2%}",
                    'Status': status,
                    'Position': f"({det['bbox'][0]}, {det['bbox'][1]})"
                })
            
            import pandas as pd
            detection_df = pd.DataFrame(detection_df_data)
            st.dataframe(detection_df, use_container_width=True, hide_index=True)
        else:
            st.info("No objects detected in this image")

# ═══════════════════════════════════════════════════════════════
# TAB 3 — MODEL METRICS
# ═══════════════════════════════════════════════════════════════

with tab3:
    st.header("📊 Model Information & Performance Metrics")
    
    col1, col2 = st.columns(2)
    
    # Column 1: Model Details
    with col1:
        st.subheader("🔧 Model Details")
        model_info = {
            "Model Name": "YOLOv8m (Medium)",
            "Model Type": "Object Detection",
            "Framework": "PyTorch (best.pt)",
            "Input Size": "640×640×3",
            "Training Classes": "10",
            "Training Dataset": "Roboflow - Construction Site Safety",
            "Training Epochs": "60",
            "Batch Size": "32",
            "Image Resolution": "640 pixels",
        }
        for key, value in model_info.items():
            st.write(f"**{key}:** `{value}`")
    
    # Column 2: Classes
    with col2:
        st.subheader("🏷️ Detectable Classes (10)")
        
        st.write("**✅ Safe PPE Items:**")
        safe_items = ['Hardhat', 'Mask', 'Safety Vest', 'Person', 'Safety Cone']
        for cls in safe_items:
            st.write(f"  • {cls}")
        
        st.write("**❌ Violation Classes:**")
        for cls in VIOLATION_CLASSES:
            st.write(f"  • {cls}")
        
        st.write("**🔧 Other Objects:**")
        st.write(f"  • machinery")
        st.write(f"  • vehicle")
    
    st.divider()
    
    # Test Metrics
    st.subheader("📈 Test Dataset Metrics")
    st.markdown("Performance on 164 test images from Roboflow Construction Site Safety Dataset")
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("mAP@50", "80.78%", "Overall Accuracy")
    with m2:
        st.metric("Precision", "93.30%", "False Positives")
    with m3:
        st.metric("Recall", "63.69%", "Detection Rate")
    with m4:
        st.metric("F1 Score", "0.757", "Balance Score")
    
    st.divider()
    
    # Class-wise Performance Table
    st.subheader("📊 Class-wise Performance (mAP@50)")
    
    class_metrics = {
        'Class': ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest',
                  'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'],
        'mAP@50 (%)': [45.8, 54.0, 53.6, 21.1, 41.1, 41.0, 12.7, 45.7, 59.1, 29.1]
    }
    
    import pandas as pd
    df = pd.DataFrame(class_metrics)
    df_sorted = df.sort_values('mAP@50 (%)', ascending=False)
    
    # Color code the dataframe
    st.dataframe(
        df_sorted.style.background_gradient(
            cmap='RdYlGn',
            subset=['mAP@50 (%)'],
            vmin=0,
            vmax=100
        ),
        use_container_width=True,
        hide_index=True
    )
    
    st.divider()
    
    # Performance Chart
    st.subheader("📉 Performance Chart")
    
    import plotly.express as px
    import plotly.graph_objects as go
    
    fig = go.Figure(data=[
        go.Bar(
            x=df_sorted['Class'],
            y=df_sorted['mAP@50 (%)'],
            marker=dict(
                color=df_sorted['mAP@50 (%)'],
                colorscale='RdYlGn',
                cmin=0,
                cmax=100,
                showscale=True,
                colorbar=dict(title="mAP@50 (%)")
            ),
            text=df_sorted['mAP@50 (%)'].round(1),
            textposition='outside',
        )
    ])
    
    fig.update_layout(
        title="Class-wise Detection Performance",
        xaxis_title="Class",
        yaxis_title="mAP@50 (%)",
        height=500,
        plot_bgcolor='#0b0e14',
        paper_bgcolor='#0b0e14',
        font=dict(color='#ffffff', size=12),
        xaxis=dict(tickangle=-45),
        margin=dict(b=100)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Dataset Info
    st.subheader("📦 Training Dataset Information")
    
    dataset_info = {
        "Total Images": "5,208",
        "Training Images": "5,208 (93%)",
        "Validation Images": "228 (4%)",
        "Test Images": "164 (3%)",
        "Classes": "10",
        "Bounding Boxes": "~30,000",
        "Dataset Source": "Roboflow Universe",
        "Dataset Name": "Construction Site Safety",
        "Image Format": "YOLO format (.txt labels)",
    }
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Dataset Statistics:**")
        for key, value in list(dataset_info.items())[:5]:
            st.write(f"• {key}: `{value}`")
    
    with col2:
        st.write("**Training Configuration:**")
        for key, value in list(dataset_info.items())[5:]:
            st.write(f"• {key}: `{value}`")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #64748b; padding: 20px;'>
    <h4>Worker Safety Detection System</h4>
    <p>YOLOv8m + Custom Training | Roboflow Dataset | Real-time PPE Detection</p>
    <p><small>AI Semester Project | Muhammad Waqas</small></p>
</div>
""", unsafe_allow_html=True)
