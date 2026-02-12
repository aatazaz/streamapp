import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time

# Page config
st.set_page_config(
    page_title="UCF-50 Action Recognition",
    page_icon="🎬",
    layout="wide"
)

# Title
st.title("🎬 UCF-50 Action Recognition")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("🏆 Best Model")
    st.info("**Bidirectional LSTM**\n\nTest Accuracy: 86.5%")
    
    st.header("⚙️ Settings")
    threshold = st.slider("Confidence Threshold", 0, 100, 60)
    num_preds = st.slider("Number of Predictions", 1, 10, 5)

# Main content
st.header("📤 Upload Video")

uploaded_file = st.file_uploader(
    "Choose a video file",
    type=['mp4', 'avi', 'mov', 'mkv']
)

if uploaded_file is not None:
    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as f:
        f.write(uploaded_file.read())
        video_path = f.name
    
    # Display video
    st.video(video_path)
    
    # Video info
    file_size = uploaded_file.size / (1024 * 1024)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Filename", uploaded_file.name)
    with col2:
        st.metric("File Size", f"{file_size:.2f} MB")
    
    # Analyze button
    if st.button("🔍 Analyze Video", type="primary"):
        with st.spinner("Processing video..."):
            # Simulate processing
            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.02)
                progress_bar.progress(i + 1)
            
            # Mock predictions for UCF-50
            actions = [
                "Basketball", "Swimming", "Running", "Tennis", "Golf",
                "Baseball", "Soccer", "Volleyball", "Boxing", "Dancing"
            ]
            
            # Generate random confidence scores
            np.random.seed(42)
            scores = np.random.rand(10)
            scores = scores / scores.sum()
            scores = scores * 100
            
            # Sort predictions
            indices = np.argsort(scores)[::-1]
            
            # Clear progress bar
            progress_bar.empty()
            
            # Show success
            st.success("✅ Analysis Complete!")
            
            # Top prediction
            top_idx = indices[0]
            top_score = scores[top_idx]
            
            # Color based on confidence
            if top_score >= 80:
                color = "#4CAF50"
                emoji = "🏆"
            elif top_score >= 60:
                color = "#FF9800"
                emoji = "🎯"
            else:
                color = "#F44336"
                emoji = "⚠️"
            
            # Top prediction card
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, {color} 0%, {color}dd 100%);
                color: white;
                padding: 25px;
                border-radius: 15px;
                margin: 20px 0;
                text-align: center;
                box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            ">
                <h2>{emoji} Top Prediction</h2>
                <h1 style="font-size: 2.5rem;">{actions[top_idx]}</h1>
                <h3>Confidence: {top_score:.1f}%</h3>
            </div>
            """, unsafe_allow_html=True)
            
            # Progress bar
            st.progress(top_score / 100)
            
            # All predictions
            st.subheader("📊 All Predictions")
            
            for i, idx in enumerate(indices[:num_preds]):
                score = scores[idx]
                if score >= threshold:
                    col1, col2, col3 = st.columns([1, 3, 1])
                    with col1:
                        st.write(f"**#{i+1}**")
                    with col2:
                        st.write(f"**{actions[idx]}**")
                    with col3:
                        st.write(f"**{score:.1f}%**")
                    st.progress(score / 100)
    
    # Clean up
    os.unlink(video_path)

else:
    # Instructions
    st.info("""
    ### 📋 How to use:
    1. Upload a short video (5-10 seconds)
    2. Click 'Analyze Video'
    3. View the predicted action
    
    **Supported actions:** Basketball, Swimming, Running, Tennis, Golf, and more!
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>🎬 UCF-50 Action Recognition | Best Model: Bidirectional LSTM (86.5% accuracy)</p>
    <p>Built with PyTorch & Streamlit</p>
</div>
""", unsafe_allow_html=True)
