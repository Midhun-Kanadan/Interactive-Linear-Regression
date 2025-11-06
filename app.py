import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from streamlit_drawable_canvas import st_canvas
import io
import base64

st.set_page_config(
    page_title="Interactive Linear Regression", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .stButton > button {
        width: 100%;
        border-radius: 20px;
        border: none;
        background: linear-gradient(45deg, #667eea, #764ba2);
        color: white;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar for instructions and settings
with st.sidebar:
    st.markdown("## 📖 **Instructions**")
    st.markdown("""
    **How to use:**
    - 🖱️ Click anywhere on the canvas to add data points
    - 📊 Add at least 2 points to see the regression line
    - 🎨 Customize the appearance below
    - 🗑️ Clear canvas to start over
    """)
    
    st.markdown("---")
    st.markdown("## ⚙️ **Canvas Settings**")
    
    point_size = st.slider("Point size", 5, 25, 10, help="Size of the drawn points")
    point_color = st.color_picker("Point color", "#FF6B6B", help="Color of the data points")
    theme = st.selectbox("Canvas theme", ["Professional", "Dark Mode", "Grid View"], help="Visual theme for the canvas")
    show_coordinates = st.checkbox("Show coordinates", value=False, help="Display point coordinates")
    
    st.markdown("---")
    st.markdown("## 📊 **About Linear Regression**")
    st.markdown("""
    **Key Metrics:**
    - **Slope**: Rate of change of Y with respect to X
    - **Y-Intercept**: Value of Y when X = 0
    - **R² Score**: Goodness of fit (0-1, higher is better)
    """)

# Header
st.markdown("""
<div class="main-header">
    <h1>🎯 Interactive Linear Regression Demo</h1>
</div>
""", unsafe_allow_html=True)

# Create two columns with equal spacing
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 🎨 **Drawing Canvas**")
    
    # Set canvas appearance based on theme
    if theme == "Dark Mode":
        bg_color = "#1e1e1e"
        stroke_color = point_color
    elif theme == "Grid View":
        bg_color = "#f8f9fa"
        stroke_color = point_color
    else:  # Professional
        bg_color = "#ffffff"
        stroke_color = point_color
    
    # Add coordinate system info
    st.markdown("""
    <div style='text-align: center; margin-bottom: 10px; font-size: 12px; color: #666;'>
    📐 Coordinate System: Center (0,0) | Range: X[-10,10], Y[-9,9]
    </div>
    """, unsafe_allow_html=True)
    
    # Create canvas without background image
    canvas_result = st_canvas(
        fill_color=f"rgba({int(stroke_color[1:3], 16)}, {int(stroke_color[3:5], 16)}, {int(stroke_color[5:7], 16)}, 0.8)",
        stroke_width=2,
        stroke_color=stroke_color,
        background_color=bg_color,
        update_streamlit=True,
        height=450,
        width=500,
        drawing_mode="point",
        point_display_radius=point_size,
        key="canvas",
    )
    
    # Action buttons
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        clear_btn = st.button("🗑️ Clear Canvas", help="Remove all points")
    with col_btn2:
        if canvas_result.json_data is not None:
            objects = pd.json_normalize(canvas_result.json_data["objects"])
            if not objects.empty:
                st.metric("📍 Points", len(objects))
            else:
                st.metric("📍 Points", 0)
        else:
            st.metric("📍 Points", 0)
    
    # Show coordinates if enabled
    if show_coordinates and canvas_result.json_data is not None:
        objects = pd.json_normalize(canvas_result.json_data["objects"])
        if not objects.empty:
            with st.expander("📋 Coordinates"):
                points_df = objects[['left', 'top']].copy()
                points_df.columns = ['Canvas X', 'Canvas Y']
                st.dataframe(points_df, use_container_width=True)

with col2:
    st.markdown("### 📈 **Regression Analysis**")
    
    # Always create a plot - either with data or blank
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Extract points and fit line
    if canvas_result.json_data is not None:
        objects = pd.json_normalize(canvas_result.json_data["objects"])
        
        if not objects.empty and len(objects) >= 2:
            # Extract and convert coordinates
            points_df = objects[['left', 'top']].copy()
            points_df.columns = ['x', 'y']
            
            # Convert canvas coordinates to mathematical coordinates
            points_df['x'] = (points_df['x'] - 250) / 25
            points_df['y'] = (225 - points_df['y']) / 25
            
            # Fit linear regression
            X = points_df[['x']].values
            y = points_df['y'].values
            
            model = LinearRegression()
            model.fit(X, y)
            slope = model.coef_[0]
            intercept = model.intercept_
            r2 = model.score(X, y)
            
            # Create regression plot
            x_fit = np.linspace(X.min() - 1, X.max() + 1, 100)
            y_fit = model.predict(x_fit.reshape(-1, 1))
            
            # Set style based on theme
            if theme == "Dark Mode":
                plt.style.use('dark_background')
                point_plot_color = '#FF6B6B'
                line_color = '#4ECDC4'
            else:
                plt.style.use('default')
                point_plot_color = point_color
                line_color = '#FF4757'
            
            ax.scatter(points_df['x'], points_df['y'], 
                      color=point_plot_color, s=80, alpha=0.8, 
                      edgecolors='white', linewidth=2, label='Data points')
            ax.plot(x_fit, y_fit, color=line_color, linewidth=3, 
                   label=f'y = {slope:.2f}x + {intercept:.2f}')
            
            ax.set_title('Linear Regression Analysis', fontsize=14, fontweight='bold', pad=20)
            
        elif not objects.empty:
            # Show points but no regression line
            points_df = objects[['left', 'top']].copy()
            points_df.columns = ['x', 'y']
            points_df['x'] = (points_df['x'] - 250) / 25
            points_df['y'] = (225 - points_df['y']) / 25
            
            if theme == "Dark Mode":
                plt.style.use('dark_background')
                point_plot_color = '#FF6B6B'
            else:
                plt.style.use('default')
                point_plot_color = point_color
                
            ax.scatter(points_df['x'], points_df['y'], 
                      color=point_plot_color, s=80, alpha=0.8, 
                      edgecolors='white', linewidth=2, label='Data points')
            ax.set_title('Add More Points for Regression', fontsize=14, fontweight='bold', pad=20)
        else:
            # Blank plot
            if theme == "Dark Mode":
                plt.style.use('dark_background')
            else:
                plt.style.use('default')
            ax.set_title('Draw Points to See Regression', fontsize=14, fontweight='bold', pad=20)
    else:
        # Initial blank plot
        if theme == "Dark Mode":
            plt.style.use('dark_background')
        else:
            plt.style.use('default')
        ax.set_title('Draw Points to See Regression', fontsize=14, fontweight='bold', pad=20)
    
    # Common plot formatting
    ax.set_xlabel('X', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    if 'objects' in locals() and not objects.empty and len(objects) >= 2:
        ax.legend(fontsize=11, framealpha=0.9)
    
    st.pyplot(fig)
    
    # Display metrics
    if canvas_result.json_data is not None:
        objects = pd.json_normalize(canvas_result.json_data["objects"])
        
        if not objects.empty and len(objects) >= 2:
            # Show regression results
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.metric("📐 Slope", f"{slope:.3f}")
            with col_res2:
                st.metric("📍 Y-Intercept", f"{intercept:.3f}")
            with col_res3:
                st.metric("🎯 R² Score", f"{r2:.3f}")
            
            # Equation and quality assessment
            st.markdown("---")
            st.markdown(f"**📝 Equation:** `y = {slope:.3f}x + {intercept:.3f}`")
            
            if r2 > 0.8:
                st.success("🎉 Excellent fit!")
            elif r2 > 0.6:
                st.info("👍 Good fit!")
            elif r2 > 0.3:
                st.warning("⚠️ Moderate fit.")
            else:
                st.error("❌ Poor fit.")
        else:
            # Show placeholder metrics
            col_res1, col_res2, col_res3 = st.columns(3)
            with col_res1:
                st.metric("📐 Slope", "---")
            with col_res2:
                st.metric("📍 Y-Intercept", "---")
            with col_res3:
                st.metric("🎯 R² Score", "---")
            
            st.markdown("---")
            if not objects.empty:
                st.info("📝 Add 1 more point to perform regression analysis.")
            else:
                st.info("🎯 Start by drawing points on the canvas!")

if clear_btn:
    st.rerun()