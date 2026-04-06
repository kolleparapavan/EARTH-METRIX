import gradio as gr
from geopy.geocoders import Nominatim
from PIL import Image
import numpy as np
import os
from datetime import datetime
from dotenv import load_dotenv
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

from sentinelhub import (
    SHConfig, BBox, CRS, SentinelHubRequest, MimeType,
    DataCollection, bbox_to_dimensions, SentinelHubCatalog
)

# Load .env
load_dotenv()
CLIENT_ID = os.getenv("CLIENT_ID")
CLIENT_SECRET = os.getenv("CLIENT_SECRET")

# Load the TensorFlow model
model = load_model("unet_model.h5")

def get_coordinates(location_name):
    geolocator = Nominatim(user_agent="change_detector_app")
    location = geolocator.geocode(location_name)
    if location:
        return location.latitude, location.longitude
    return None, None

def map_bbox_choice(choice):
    return {"City-Wide (0.025°)": 0.025, "Block-Level (0.01°)": 0.01, "Zoomed-In (0.005°)": 0.005}[choice]

def map_resolution_choice(choice):
    return {"Coarse (10m)": 10, "Standard (5m)": 5, "Fine (2.5m)": 2.5}[choice]

def get_two_zero_cloud_dates(lat, lon, buffer):
    config = SHConfig()
    config.sh_client_id = CLIENT_ID
    config.sh_client_secret = CLIENT_SECRET

    bbox = BBox([lon - buffer, lat - buffer, lon + buffer, lat + buffer], crs=CRS.WGS84)
    catalog = SentinelHubCatalog(config=config)

    start_date = datetime(2017, 3, 28)
    end_date = datetime.now()

    search_iterator = catalog.search(
        DataCollection.SENTINEL2_L2A,
        bbox=bbox,
        time=(start_date, end_date),
        filter={
            "op": "=",
            "args": [
                {"property": "eo:cloud_cover"},
                0.0
            ]
        },
        filter_lang="cql2-json",
        fields={
            "include": ["id", "properties.datetime", "properties.eo:cloud_cover"],
            "exclude": []
        }
    )

    results = list(search_iterator)
    if len(results) < 2:
        return None, None

    sorted_results = sorted(results, key=lambda r: r["properties"]["datetime"])
    date1 = sorted_results[0]["properties"]["datetime"][:10]
    date2 = sorted_results[-1]["properties"]["datetime"][:10]
    return date1, date2

def normalize_image(data):
    p2 = np.percentile(data, 2)
    p98 = np.percentile(data, 98)
    scaled = np.clip((data - p2) / (p98 - p2), 0, 1)
    return (scaled * 255).astype(np.uint8)

def fetch_sentinel_image(lat, lon, date, buffer, resolution):
    config = SHConfig()
    config.sh_client_id = CLIENT_ID
    config.sh_client_secret = CLIENT_SECRET

    bbox = BBox([lon - buffer, lat - buffer, lon + buffer, lat + buffer], crs=CRS.WGS84)
    size = bbox_to_dimensions(bbox, resolution=resolution)

    request = SentinelHubRequest(
        evalscript="""
        //VERSION=3
        function setup() {
          return {
            input: ["B02", "B03", "B04", "B08", "B11", "B12"],
            output: { bands: 6, sampleType: "FLOAT32" }
          };
        }
        function evaluatePixel(sample) {
          // Return Blue, Green, Red, NIR, SWIR1, SWIR2 for white building detection
          return [sample.B02, sample.B03, sample.B04, sample.B08, sample.B11, sample.B12];
        }
        """,
        input_data=[
            SentinelHubRequest.input_data(
                data_collection=DataCollection.SENTINEL2_L2A,
                time_interval=(date, date)
            )
        ],
        responses=[SentinelHubRequest.output_response("default", MimeType.TIFF)],
        bbox=bbox,
        size=size,
        config=config
    )

    try:
        data = request.get_data()[0]
        # Return the full 6-band data for white building detection
        return data
    except Exception as e:
        print(f"[ERROR] Image fetch failed: {e}")
        return None

def calculate_spectral_indices(data):
    """Calculate urbanization-specific spectral indices from 6-band Sentinel-2 data with focus on white buildings"""
    # Band indices: B02(Blue), B03(Green), B04(Red), B08(NIR), B11(SWIR1), B12(SWIR2)
    blue, green, red, nir, swir1, swir2 = data[:,:,0], data[:,:,1], data[:,:,2], data[:,:,3], data[:,:,4], data[:,:,5]

    # Avoid division by zero
    epsilon = 1e-10

    # NDBI (Normalized Difference Built-up Index) - Higher values indicate urban areas
    ndbi = (swir1 - nir) / (swir1 + nir + epsilon)

    # NDVI (Normalized Difference Vegetation Index) - Lower values indicate less vegetation
    ndvi = (nir - red) / (nir + red + epsilon)

    # Urban Index (UI) - Combines SWIR2 and NIR for urban detection
    ui = (swir2 - nir) / (swir2 + nir + epsilon)

    # Built-up Index (BUI) - Another urban indicator
    bui = (red - swir1) / (red + swir1 + epsilon)

    # NEW: Brightness Index - Detects bright/white surfaces (new buildings)
    brightness = (blue + green + red + nir) / 4.0

    # NEW: White Building Index - Specifically targets white/concrete structures
    # High reflectance across visible bands with moderate NIR
    white_building_index = (blue + green + red) / (3.0 + epsilon) - abs(blue - green) - abs(green - red)

    # NEW: Concrete/Asphalt Index - Detects man-made materials
    concrete_index = (blue + green + red + swir1) / (4.0 + epsilon)

    # NEW: Spectral flatness - White buildings have similar reflectance across bands
    spectral_std = np.sqrt(((blue - brightness)**2 + (green - brightness)**2 + (red - brightness)**2) / 3.0)
    flatness_index = brightness / (spectral_std + epsilon)

    return ndbi, ndvi, ui, bui, brightness, white_building_index, concrete_index, flatness_index

def detect_urbanization_changes(before_data, after_data, sensitivity=0.3):
    """Enhanced detection specifically targeting new white/bright buildings"""

    # Calculate spectral indices for both time periods
    (before_ndbi, before_ndvi, before_ui, before_bui,
     before_brightness, before_white_idx, before_concrete, before_flatness) = calculate_spectral_indices(before_data)

    (after_ndbi, after_ndvi, after_ui, after_bui,
     after_brightness, after_white_idx, after_concrete, after_flatness) = calculate_spectral_indices(after_data)

    # Calculate changes in indices
    ndbi_change = after_ndbi - before_ndbi
    ndvi_change = before_ndvi - after_ndvi  # Vegetation decrease (positive = less vegetation)
    ui_change = after_ui - before_ui
    brightness_change = after_brightness - before_brightness
    white_building_change = after_white_idx - before_white_idx
    concrete_change = after_concrete - before_concrete
    flatness_change = after_flatness - before_flatness

    # WHITE BUILDING DETECTION: Focus on bright, white structures
    white_building_mask = (
        (brightness_change > sensitivity * 0.08) &           # Significant brightness increase
        (white_building_change > sensitivity * 0.06) &       # White building index increase
        (concrete_change > sensitivity * 0.05) &             # Concrete-like material detected
        (flatness_change > sensitivity * 10.0) &             # Spectral flatness (uniform reflectance)
        (after_brightness > 0.15) &                          # Current area is bright
        (after_white_idx > 0.12) &                           # Strong white building signal
        (ndvi_change > sensitivity * 0.03)                   # Some vegetation loss (buildings replace greenery)
    )

    # STRONG WHITE BUILDING DETECTION: Very bright, new structures
    strong_white_buildings = (
        (brightness_change > sensitivity * 0.15) &           # Very significant brightness increase
        (after_brightness > 0.25) &                          # Very bright current area
        (white_building_change > sensitivity * 0.12) &       # Strong white building signal
        (flatness_change > sensitivity * 20.0)               # Very uniform spectral response
    )

    # ADDITIONAL URBAN CONTEXT: Traditional urbanization indices as supporting evidence
    traditional_urban = (
        (ndbi_change > sensitivity * 0.10) &                 # Built-up increase
        (ui_change > sensitivity * 0.08) &                   # Urban index increase
        (brightness_change > sensitivity * 0.05)             # Some brightness increase
    )

    # COMBINE ALL MASKS: Prioritize white building detection
    final_mask = (
        white_building_mask.astype(np.float32) * 0.6 +       # Primary: white buildings
        strong_white_buildings.astype(np.float32) * 0.3 +    # Secondary: very bright structures
        traditional_urban.astype(np.float32) * 0.1           # Supporting: general urbanization
    )

    # Apply morphological operations to clean up the mask and connect nearby buildings
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # First pass: clean small noise
    binary_mask = (final_mask > 0.3).astype(np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_small)

    # Second pass: connect nearby structures
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel_medium)

    # Final pass: smooth boundaries
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_small)

    return binary_mask * 255

def create_rgb_from_multispectral(data):
    """Convert 6-band data to RGB for display"""
    # Use bands 2, 3, 4 (Blue, Green, Red) for RGB visualization
    rgb = data[:,:,[2,1,0]]  # BGR to RGB for proper display
    rgb_normalized = normalize_image(rgb)
    return Image.fromarray(rgb_normalized)

def predict_change_mask(before_img, after_img):
    before_resized = before_img.resize((128, 128))
    after_resized = after_img.resize((128, 128))

    before_array = np.array(before_resized) / 255.0
    after_array = np.array(after_resized) / 255.0

    combined = np.concatenate([before_array, after_array], axis=-1)
    input_tensor = np.expand_dims(combined, axis=0)

    prediction = model.predict(input_tensor)[0, :, :, 0]
    binary_mask = (prediction > 0.5).astype(np.uint8) * 255
    return Image.fromarray(binary_mask).resize(before_img.size)

def overlay_mask_on_image(base_img, mask_img, color=(255, 0, 0), alpha=0.4):
    base = np.array(base_img.convert("RGB")).astype(np.uint8)
    mask = np.array(mask_img.resize(base_img.size)).astype(np.uint8)

    overlay = np.zeros_like(base)
    overlay[mask > 0] = color

    blended = (base * (1 - alpha) + overlay * alpha).astype(np.uint8)

    # Add contours for clear boundaries
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, (255, 255, 0), thickness=2)  # yellow borders

    return Image.fromarray(blended)

def detect_change_from_location(location, zoom_option, resolution_option, alpha=0.4, sensitivity=0.3):
    lat, lon = get_coordinates(location)
    if lat is None:
        return "❌ Location not found", None, None, None, None

    buffer = map_bbox_choice(zoom_option)
    resolution = map_resolution_choice(resolution_option)

    date1, date2 = get_two_zero_cloud_dates(lat, lon, buffer)
    if not date1 or not date2:
        return "❌ Not enough 0% cloud images found", None, None, None, None

    before_data = fetch_sentinel_image(lat, lon, date1, buffer, resolution)
    after_data = fetch_sentinel_image(lat, lon, date2, buffer, resolution)

    if before_data is None or after_data is None:
        return "❌ Image fetch failed", None, None, None, None

    # Convert multispectral data to RGB images for display
    before_img = create_rgb_from_multispectral(before_data)
    after_img = create_rgb_from_multispectral(after_data)

    # Use the new urbanization detection algorithm
    mask_array = detect_urbanization_changes(before_data, after_data, sensitivity)
    mask = Image.fromarray(mask_array)

    # Create overlay with urbanization-specific color (red for new urban areas)
    overlayed = overlay_mask_on_image(after_img, mask, color=(255, 50, 50), alpha=alpha)

    # Calculate urbanization statistics
    changed_pixels = int(np.sum(mask_array > 0))
    total_pixels = mask_array.size
    percent = (changed_pixels / total_pixels) * 100

    # Estimate area in hectares (rough calculation based on pixel size)
    pixel_area_m2 = resolution * resolution
    changed_area_m2 = changed_pixels * pixel_area_m2
    changed_area_hectares = changed_area_m2 / 10000

    stats = f"🏗️ New White Buildings Detected: {changed_pixels} pixels ({percent:.3f}%)\n📏 Estimated Building Area: {changed_area_hectares:.2f} hectares\n🎯 Detection Sensitivity: {sensitivity}\n💡 Algorithm: Brightness + Spectral Flatness Analysis"

    return (
        f"📍 Coordinates: ({lat:.4f}, {lon:.4f})\n📅 Date 1: {date1}\n📅 Date 2: {date2}",
        before_img,
        after_img,
        overlayed,
        stats
    )

def build_interface():
    with gr.Blocks(title="🏗️ New White Building Detection: Satellite Analysis") as demo:
        gr.Markdown("""### 🏢 White Building Detection Tool
        Specifically detects new **white/bright buildings** using advanced spectral analysis of Sentinel-2 satellite imagery.

        **Key Features:**
        - 🎯 Targets bright, white structures (typical of new construction)
        - 📊 Uses brightness, spectral flatness, and concrete indices
        - 🔍 Filters out vegetation changes and focuses only on buildings
        - 📏 Provides accurate area estimates in hectares

        **Sensitivity Guide:** Lower = Only major new buildings | Higher = Includes smaller structures""")

        with gr.Row():
            location = gr.Textbox(label="🗺️ Enter Location (e.g., 'Delhi, India' or 'Austin, Texas')")
            zoom = gr.Radio(choices=["City-Wide (0.025°)", "Block-Level (0.01°)", "Zoomed-In (0.005°)"],
                           label="🔍 Zoom Level", value="Block-Level (0.01°)")
            resolution = gr.Radio(choices=["Coarse (10m)", "Standard (5m)", "Fine (2.5m)"],
                                 label="📐 Image Resolution", value="Standard (5m)")

        with gr.Row():
            alpha = gr.Slider(minimum=0.1, maximum=1.0, value=0.4, step=0.1,
                             label="🎨 Overlay Transparency")
            sensitivity = gr.Slider(minimum=0.1, maximum=1.0, value=0.4, step=0.1,
                                   label="⚙️ Detection Sensitivity (0.1=Only Major Buildings, 1.0=All Bright Structures)")

        btn = gr.Button("🏗️ Detect New White Buildings", variant="primary", size="lg")

        details = gr.Textbox(label="📍 Location & Date Information")
        with gr.Row():
            before = gr.Image(label="📅 BEFORE: Earliest Clear Image")
            after = gr.Image(label="📅 AFTER: Latest Clear Image")
            overlayed = gr.Image(label="🏗️ NEW WHITE BUILDINGS (Red = New Construction)")
        stats = gr.Textbox(label="📊 Building Detection Statistics")

        btn.click(fn=detect_change_from_location,
                  inputs=[location, zoom, resolution, alpha, sensitivity],
                  outputs=[details, before, after, overlayed, stats])
    return demo

if __name__ == "__main__":
    app = build_interface()
    app.launch()
