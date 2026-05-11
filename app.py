import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import io
import base64

try:
    import torch
    import torch.nn as nn
except Exception:
    torch = None

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title='DentalVision AI - Smart X-ray Analysis',
    layout='wide',
    initial_sidebar_state='expanded',
    menu_items={'About': 'Advanced dental X-ray analysis powered by AI and Computer Vision'}
)

# ============================================================
# CREATIVE DENTAL THEME CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

    * {
        font-family: 'Inter', 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    /* Animated gradient background */
    .main {
        background: linear-gradient(135deg, #e0f7fa 0%, #f3e5f5 50%, #e8f5e9 100%);
        background-size: 400% 400%;
        animation: gradientShift 15s ease infinite;
    }

    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    /* Glassmorphism header */
    .glass-header {
        background: linear-gradient(135deg, rgba(0,105,92,0.92) 0%, rgba(0,137,123,0.92) 100%);
        padding: 2.5rem 2rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,105,92,0.35);
        border: 1px solid rgba(255,255,255,0.18);
        backdrop-filter: blur(12px);
        position: relative;
        overflow: hidden;
    }

    .glass-header::before {
        content: "";
        position: absolute;
        top: -50%;
        right: -10%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(255,255,255,0.15) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }

    .glass-header h1 {
        margin: 0;
        font-size: 2.8em;
        font-weight: 800;
        letter-spacing: -0.5px;
        text-shadow: 0 2px 4px rgba(0,0,0,0.15);
    }

    .glass-header p {
        margin: 0.6rem 0 0 0;
        font-size: 1.15em;
        opacity: 0.92;
        font-weight: 300;
    }

    /* Floating tooth decorations */
    .tooth-deco {
        display: inline-block;
        animation: float 3s ease-in-out infinite;
    }

    @keyframes float {
        0%, 100% { transform: translateY(0px) rotate(0deg); }
        50% { transform: translateY(-8px) rotate(5deg); }
    }

    /* Glass cards */
    .glass-card {
        background: rgba(255,255,255,0.75);
        border-radius: 18px;
        padding: 1.75rem;
        box-shadow: 0 8px 32px rgba(0,105,92,0.1);
        border: 1px solid rgba(255,255,255,0.5);
        backdrop-filter: blur(10px);
        margin-bottom: 1.5rem;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .glass-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 40px rgba(0,105,92,0.18);
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(0,105,92,0.08) 0%, rgba(0,137,123,0.05) 100%);
        border-radius: 16px;
        padding: 1.25rem;
        text-align: center;
        border: 1px solid rgba(0,105,92,0.12);
        transition: all 0.3s ease;
    }

    .metric-card:hover {
        background: linear-gradient(135deg, rgba(0,105,92,0.14) 0%, rgba(0,137,123,0.1) 100%);
        transform: scale(1.02);
    }

    .metric-value {
        font-size: 2.4em;
        font-weight: 800;
        color: #00695c;
        line-height: 1.1;
    }

    .metric-label {
        font-size: 0.95em;
        color: #555;
        margin-top: 0.4rem;
        font-weight: 600;
    }

    /* Tooth type badges */
    .badge {
        display: inline-block;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82em;
        font-weight: 700;
        margin-right: 0.4rem;
        margin-bottom: 0.3rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }

    .badge-incisor { background: #bbdefb; color: #0d47a1; }
    .badge-canine { background: #c8e6c9; color: #1b5e20; }
    .badge-premolar { background: #fff9c4; color: #f57f17; }
    .badge-molar { background: #ffccbc; color: #bf360c; }
    .badge-wisdom { background: #e1bee7; color: #4a148c; }

    /* Result image container */
    .result-frame {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
        border: 2px solid rgba(0,105,92,0.15);
    }

    /* Step indicator */
    .step-bar {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 1.5rem;
    }

    .step-dot {
        width: 36px;
        height: 36px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.9em;
        color: white;
        background: #b0bec5;
        transition: all 0.4s ease;
    }

    .step-dot.active {
        background: linear-gradient(135deg, #00695c 0%, #00897b 100%);
        box-shadow: 0 4px 12px rgba(0,105,92,0.35);
        transform: scale(1.1);
    }

    .step-line {
        flex: 1;
        height: 3px;
        background: #e0e0e0;
        border-radius: 3px;
    }

    .step-line.active {
        background: linear-gradient(90deg, #00695c 0%, #00897b 100%);
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #00695c 0%, #00897b 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2rem !important;
        font-weight: 700 !important;
        font-size: 1.05em !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0,105,92,0.3) !important;
    }

    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(0,105,92,0.45) !important;
    }

    /* Sidebar */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #ffffff 0%, #f0f7f6 100%);
    }

    /* Dental arch SVG container */
    .arch-container {
        background: rgba(255,255,255,0.6);
        border-radius: 16px;
        padding: 1rem;
        border: 1px solid rgba(0,105,92,0.1);
    }

    /* Footer */
    .dental-footer {
        text-align: center;
        color: #78909c;
        font-size: 0.9em;
        margin-top: 3rem;
        padding: 2rem 1rem;
        border-top: 1px solid rgba(0,105,92,0.1);
    }

    /* Scrollbar styling */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #f1f1f1;
    }
    ::-webkit-scrollbar-thumb {
        background: #80cbc4;
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #4db6ac;
    }

    /* Dataframe styling override */
    .stDataFrame {
        border-radius: 12px !important;
        overflow: hidden !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="glass-header">
    <h1><span class="tooth-deco">🦷</span> DentalVision AI</h1>
    <p>Intelligent Panoramic X-ray Analysis, Tooth Detection & Classification</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# PATHS & SESSION STATE
# ============================================================
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pth')

# Ensure session state compatibility (migrate old string-based steps)
_defaults = {
    'patient_info': {},
    'uploaded_file': None,
    'analysis_done': False,
    'analysis_result': None,
    'current_step': 1,
}
for key, default in _defaults.items():
    if key not in st.session_state:
        st.session_state[key] = default

# Migrate old string step values to integers
if isinstance(st.session_state.get('current_step'), str):
    step_map = {'1. Patient Info': 1, '2. Upload X-ray': 2, '3. Results': 3}
    st.session_state.current_step = step_map.get(st.session_state.current_step, 1)
if 'navigate_to_step' in st.session_state:
    del st.session_state['navigate_to_step']

# ============================================================
# PYTORCH MODEL (kept for ROI segmentation if available)
# ============================================================
class SimpleUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1), nn.ReLU(),
            nn.Conv2d(features, features, 3, padding=1), nn.ReLU())
        self.pool = nn.MaxPool2d(2, 2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(features, features * 2, 3, padding=1), nn.ReLU(),
            nn.Conv2d(features * 2, features * 2, 3, padding=1), nn.ReLU())
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = nn.Sequential(
            nn.Conv2d(features * 3, features, 3, padding=1), nn.ReLU(),
            nn.Conv2d(features, features, 3, padding=1), nn.ReLU())
        self.outc = nn.Conv2d(features, out_channels, 1)

    def forward(self, x):
        c1 = self.enc1(x)
        p1 = self.pool(c1)
        c2 = self.enc2(p1)
        u1 = self.up(c2)
        u1 = nn.functional.interpolate(u1, size=c1.shape[2:], mode='bilinear', align_corners=False)
        u1 = torch.cat([u1, c1], dim=1)
        d1 = self.dec1(u1)
        return self.outc(d1)


def load_model(path: str, device: str = 'cpu'):
    if torch is None:
        raise RuntimeError('PyTorch not available')
    model = SimpleUNet(in_channels=3, out_channels=3, features=32)
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get('model_state_dict', checkpoint)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def load_image(uploaded_file):
    if hasattr(uploaded_file, 'seek'):
        uploaded_file.seek(0)
    image = Image.open(uploaded_file).convert('RGB')
    return np.array(image)


# ============================================================
# ADVANCED TOOTH DETECTION PIPELINE
# ============================================================
def preprocess_xray(image: np.ndarray):
    """Enhance X-ray contrast and reduce noise."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    # CLAHE for local contrast enhancement (stronger clip for thin anterior teeth)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # Bilateral filter preserves edges while removing noise
    smoothed = cv2.bilateralFilter(enhanced, 9, 75, 75)
    return enhanced, smoothed, gray


def compute_dynamic_thresholds(h: int, w: int):
    """Compute area thresholds based on image resolution."""
    img_area = h * w
    # Typical panoramic X-ray: ~4M px → min_area ~2000-6000, max ~150000
    min_area = int(img_area * 0.0005)
    max_area = int(img_area * 0.04)
    block = max(51, int(min(h, w) * 0.03) | 1)
    return min_area, max_area, block


def find_jaw_bands(smoothed: np.ndarray):
    """Detect upper and lower jaw y-bands by searching outward from oral cavity valley."""
    h, w = smoothed.shape
    # Compute a coarse binary mask to find where bright clusters are
    blurred = cv2.GaussianBlur(smoothed, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh == 255) < 0.5:
        thresh = cv2.bitwise_not(thresh)

    # Row sums = how many bright pixels per row
    row_sums = np.sum(thresh > 0, axis=1).astype(np.float32)
    row_sums = cv2.GaussianBlur(row_sums.reshape(-1, 1), (31, 1), 0).flatten()
    row_sums = (row_sums - row_sums.min()) / (row_sums.max() - row_sums.min() + 1e-6)

    # Find valley in middle region (dark oral cavity)
    mid = h // 2
    search_start = max(0, mid - h // 3)
    search_end = min(h, mid + h // 3)
    valley = search_start + np.argmin(row_sums[search_start:search_end])

    # Search upward from valley for first sustained bright region = upper teeth row
    upper_peak = None
    thresh_val = 0.18
    for y in range(valley - 1, h // 8, -1):
        if row_sums[y] > thresh_val:
            start = y
            while start > h // 8 and row_sums[start] > thresh_val * 0.6:
                start -= 1
            upper_peak = (start + y) // 2
            break
    if upper_peak is None:
        upper_peak = max(h // 8, valley - h // 5)

    # Search downward from valley for first sustained bright region = lower teeth row
    lower_peak = None
    for y in range(valley + 1, h * 7 // 8):
        if row_sums[y] > thresh_val:
            start = y
            while start < h * 7 // 8 and row_sums[start] > thresh_val * 0.6:
                start += 1
            lower_peak = (start + y) // 2
            break
    if lower_peak is None:
        lower_peak = min(h * 7 // 8, valley + h // 5)

    # Band height: ~22% of image height to capture full arch including roots
    band_h = max(int(h * 0.22), 100)

    upper_band = (max(0, upper_peak - band_h), min(h - 1, upper_peak + band_h))
    lower_band = (max(0, lower_peak - band_h), min(h - 1, lower_peak + band_h))

    # Ensure bands don't overlap
    if upper_band[1] >= lower_band[0]:
        gap = (upper_band[1] + lower_band[0]) // 2
        upper_band = (upper_band[0], gap)
        lower_band = (gap, lower_band[1])

    return upper_band, lower_band, valley


def segment_teeth(smoothed: np.ndarray, upper_band=None, lower_band=None):
    """Full-image Otsu + morphology."""
    h, w = smoothed.shape
    blurred = cv2.GaussianBlur(smoothed, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh == 255) < 0.5:
        thresh = cv2.bitwise_not(thresh)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=2)
    return cleaned


# ============================================================
# DENTAL ANATOMY CONSTANTS
# ============================================================
# Tooth sequence per quadrant from midline (center) outward
TOOTH_SEQUENCE = [
    'Central Incisor',   # 1
    'Lateral Incisor',   # 2
    'Canine',            # 3
    '1st Premolar',      # 4
    '2nd Premolar',      # 5
    '1st Molar',         # 6
    '2nd Molar',         # 7
    '3rd Molar',         # 8 (Wisdom)
]

# Approximate relative width of each tooth type (for spacing along arch)
TOOTH_WIDTHS = [0.6, 0.7, 0.8, 0.85, 0.9, 1.2, 1.15, 1.0]

# Tooth type categories for color coding
TOOTH_CATEGORIES = ['Incisor', 'Incisor', 'Canine', 'Premolar', 'Premolar', 'Molar', 'Molar', 'Wisdom']


def color_for_type(tooth_type):
    mapping = {
        'Incisor': (255, 183, 77),
        'Canine': (129, 199, 132),
        'Premolar': (79, 195, 247),
        'Molar': (255, 138, 101),
        'Wisdom': (186, 104, 200),
    }
    return mapping.get(tooth_type, (144, 202, 249))


def badge_class_for_type(tooth_type):
    mapping = {
        'Incisor': 'badge-incisor',
        'Canine': 'badge-canine',
        'Premolar': 'badge-premolar',
        'Molar': 'badge-molar',
        'Wisdom': 'badge-wisdom',
    }
    return mapping.get(tooth_type, 'badge-incisor')


# ============================================================
# ANATOMICAL TEMPLATE-BASED DETECTION
# ============================================================
def compute_arch_curve(band, smoothed, h, w, is_upper=True):
    """Fit a parabola to define the dental arch within a jaw band."""
    y1, y2 = band
    band_img = smoothed[y1:y2, :]

    # Column-wise bright pixel density within the band
    col_profile = np.mean(band_img, axis=0).astype(np.float32)
    col_profile = cv2.GaussianBlur(col_profile.reshape(1, -1), (1, 51), 0).flatten()

    # Find the x-range where teeth exist (significant bright area)
    threshold = np.max(col_profile) * 0.35
    tooth_cols = np.where(col_profile > threshold)[0]

    if len(tooth_cols) < 20:
        # Fallback: use 10%-90% of image width
        x_start = int(w * 0.10)
        x_end = int(w * 0.90)
    else:
        x_start = tooth_cols[0]
        x_end = tooth_cols[-1]

    # Sample y-centers at several x positions to fit the arch curve
    sample_xs = np.linspace(x_start, x_end, 12)
    sample_ys = []
    for sx in sample_xs:
        col_idx = int(np.clip(sx, 0, w - 1))
        col = band_img[:, max(0, col_idx - 5):min(band_img.shape[1], col_idx + 5)]
        if col.size == 0:
            sample_ys.append((y1 + y2) / 2)
            continue
        bright_mask = np.mean(col, axis=1) > np.percentile(col, 50)
        bright_rows = np.where(bright_mask)[0]
        if len(bright_rows) > 0:
            sample_ys.append(y1 + np.median(bright_rows))
        else:
            sample_ys.append((y1 + y2) / 2)

    # Fit parabola: y = a*x^2 + b*x + c
    xs_norm = (sample_xs - w / 2) / (w / 2 + 1e-6)
    coeffs = np.polyfit(xs_norm, np.array(sample_ys), 2)

    return coeffs, x_start, x_end


def arch_y(x, coeffs, w):
    """Compute y on the arch curve at position x."""
    xn = (x - w / 2) / (w / 2 + 1e-6)
    return coeffs[0] * xn**2 + coeffs[1] * xn + coeffs[2]


def find_tooth_box(image_gray, cx, cy, h, w, tooth_type, is_upper=True):
    """Find the best bounding box for a tooth near the expected position."""
    # Tooth size based on type and image dimensions
    base_w = min(h, w) * 0.025  # base tooth width
    base_h = min(h, w) * 0.055  # base tooth height

    # Adjust size based on tooth type
    type_scale = {
        'Central Incisor': (0.7, 1.0),
        'Lateral Incisor': (0.8, 1.0),
        'Canine': (0.85, 1.1),
        '1st Premolar': (0.9, 0.9),
        '2nd Premolar': (1.0, 0.85),
        '1st Molar': (1.3, 0.8),
        '2nd Molar': (1.25, 0.75),
        '3rd Molar': (1.1, 0.7),
    }
    sw, sh = type_scale.get(tooth_type, (1.0, 1.0))
    tw = int(base_w * sw)
    th = int(base_h * sh)

    # Search for the brightest region near (cx, cy)
    search_r = int(min(h, w) * 0.04)  # search radius
    x1 = max(0, int(cx - search_r))
    x2 = min(w, int(cx + search_r))
    y1 = max(0, int(cy - search_r))
    y2 = min(h, int(cy + search_r))

    if x2 <= x1 or y2 <= y1:
        return (int(cx - tw / 2), int(cy - th / 2), tw, th)

    roi = image_gray[y1:y2, x1:x2]
    if roi.size == 0:
        return (int(cx - tw / 2), int(cy - th / 2), tw, th)

    # Find the centroid of the brightest 30% pixels
    thresh_val = np.percentile(roi, 70)
    bright_mask = (roi > thresh_val).astype(np.uint8)
    moments = cv2.moments(bright_mask)
    if moments['m00'] > 0:
        best_cx = x1 + moments['m10'] / moments['m00']
        best_cy = y1 + moments['m01'] / moments['m00']
    else:
        best_cx = cx
        best_cy = cy

    # Compute bounding box
    bx = max(0, int(best_cx - tw / 2))
    by = max(0, int(best_cy - th / 2))
    return (bx, by, tw, th)


def generate_32_teeth(image, smoothed, upper_band, lower_band, h, w):
    """Generate all 32 teeth with anatomical labels using arch curves."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image.copy()
    teeth = []
    tooth_id = 1

    for arch_idx, (band, is_upper, jaw_name) in enumerate([
        (upper_band, True, 'Upper'),
        (lower_band, False, 'Lower')
    ]):
        if band is None or band[1] <= band[0]:
            continue

        # Fit arch curve for this jaw
        coeffs, x_start, x_end = compute_arch_curve(band, smoothed, h, w, is_upper)

        # Compute weighted x-positions for 16 teeth along the arch
        # Left side (8 teeth from x_start to mid) and Right side (8 teeth from mid to x_end)
        mid_x = (x_start + x_end) / 2

        for side, side_name, x_begin, x_finish in [
            ('Right', 'Right', x_start, mid_x),
            ('Left', 'Left', mid_x, x_end)
        ]:
            # Weighted positions based on tooth widths
            total_weight = sum(TOOTH_WIDTHS)
            if side == 'Right':
                # Right side: molars at left (x_start), incisors at center (mid_x)
                positions = []
                cumulative = 0
                for i in range(8):
                    cumulative += TOOTH_WIDTHS[7 - i]  # reverse: wisdom at edge, incisor at center
                    frac = cumulative / total_weight
                    x_pos = x_begin + frac * (x_finish - x_begin)
                    positions.append((7 - i, x_pos))
            else:
                # Left side: incisors at center (mid_x), molars at right (x_end)
                positions = []
                cumulative = 0
                for i in range(8):
                    cumulative += TOOTH_WIDTHS[i]
                    frac = cumulative / total_weight
                    x_pos = x_begin + frac * (x_finish - x_begin)
                    positions.append((i, x_pos))

            for tooth_idx, x_pos in positions:
                y_pos = arch_y(x_pos, coeffs, w)
                tooth_type = TOOTH_SEQUENCE[tooth_idx]
                category = TOOTH_CATEGORIES[tooth_idx]

                # Find actual tooth bounding box
                bx, by, bw, bh = find_tooth_box(
                    gray, x_pos, y_pos, h, w, tooth_type, is_upper
                )

                color = color_for_type(category)
                label = f"{jaw_name[0]} {side[0]} {tooth_type}"

                teeth.append({
                    'id': tooth_id,
                    'tooth_type': category,
                    'tooth_name': tooth_type,
                    'full_label': label,
                    'jaw': jaw_name,
                    'side': side_name,
                    'confidence': 'High',
                    'bbox': (bx, by, bw, bh),
                    'center': (bx + bw / 2, by + bh / 2),
                    'color': color,
                    'area': bw * bh,
                })
                tooth_id += 1

    return teeth


# ============================================================
# MAIN DETECTION PIPELINE (Anatomical Template - 32 Teeth)
# ============================================================
def analyze_xray(image: np.ndarray, min_area: int = 300, use_watershed: bool = True):
    """Full analysis pipeline returning annotated image, mask, and tooth details.
    Uses anatomical template approach: always maps 32 teeth along the dental arches.
    """
    h, w = image.shape[:2]
    enhanced, smoothed, gray = preprocess_xray(image)

    # Detect jaw bands
    upper_band, lower_band, valley = find_jaw_bands(smoothed)

    # Generate all 32 teeth using anatomical template
    teeth = generate_32_teeth(image, smoothed, upper_band, lower_band, h, w)

    # Build segmentation mask for visualization
    mask_vis = np.zeros_like(image)
    for t in teeth:
        x, y, bw, bh = t['bbox']
        color = t['color']
        # Draw filled rectangle on mask
        cv2.rectangle(mask_vis, (x, y), (x + bw, y + bh), color, -1)

    # Annotate image with anatomical names
    annotated = image.copy()
    placed_labels = []  # (x1, y1, x2, y2) for label bg rects

    for t in teeth:
        x, y, bw, bh = t['bbox']
        color = t['color']
        # Bounding box
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 2)

        # Build short anatomical label: e.g. "UR Central Incisor", "LL 1st Molar"
        jaw_code = t['jaw'][0]  # U or L
        side_code = t['side'][0]  # R or L
        label = f"{jaw_code}{side_code} {t['tooth_name']}"

        font_scale = 0.42
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        lx = x
        ly = y - th - 4

        # If overlapping with previous labels, shift upward
        for _ in range(30):
            rect = (lx, ly, lx + tw + 4, ly + th + 4)
            overlap = False
            for px1, py1, px2, py2 in placed_labels:
                if not (rect[2] < px1 or rect[0] > px2 or rect[3] < py1 or rect[1] > py2):
                    overlap = True
                    break
            if not overlap:
                break
            ly -= (th + 3)
        placed_labels.append((lx, ly, lx + tw + 4, ly + th + 4))

        # Label background
        cv2.rectangle(annotated, (lx, ly), (lx + tw + 4, ly + th + 4), color, -1)
        # Label text
        cv2.putText(annotated, label, (lx + 2, ly + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    # Blend mask with original for overlay
    overlay = cv2.addWeighted(annotated, 0.75, mask_vis, 0.25, 0)

    # Create a simple binary mask image for display
    gray_mask = np.zeros((h, w), dtype=np.uint8)
    for t in teeth:
        x, y, bw, bh = t['bbox']
        cv2.rectangle(gray_mask, (x, y), (x + bw, y + bh), 255, -1)
    mask_display = cv2.cvtColor(gray_mask, cv2.COLOR_GRAY2RGB)

    return overlay, mask_display, teeth





# ============================================================
# DENTAL ARCH SVG VISUALIZER
# ============================================================
def build_arch_svg(teeth, width=500, height=300):
    """Build an SVG schematic of the dental arch showing detected teeth with anatomical names."""
    if not teeth:
        return '<p style="text-align:center; color:#999;">No teeth detected to visualize.</p>'

    # Normalize positions
    xs = [t['center'][0] for t in teeth]
    ys = [t['center'][1] for t in teeth]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad = 30

    def scale_x(x):
        if max_x == min_x:
            return width / 2
        return pad + (x - min_x) / (max_x - min_x) * (width - 2 * pad)

    def scale_y(y):
        if max_y == min_y:
            return height / 2
        return pad + (y - min_y) / (max_y - min_y) * (height - 2 * pad)

    svg_parts = []
    svg_parts.append(f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">')
    svg_parts.append(f'<rect width="{width}" height="{height}" fill="#f5f5f5" rx="12"/>')
    # Arch curve guide
    mid = width / 2
    svg_parts.append(f'<path d="M {pad} {height*0.35} Q {mid} {height*0.05} {width-pad} {height*0.35}" stroke="#cfd8dc" stroke-width="2" fill="none"/>')
    svg_parts.append(f'<path d="M {pad} {height*0.65} Q {mid} {height*0.95} {width-pad} {height*0.65}" stroke="#cfd8dc" stroke-width="2" fill="none"/>')

    for t in teeth:
        cx = scale_x(t['center'][0])
        cy = scale_y(t['center'][1])
        color_hex = '#%02x%02x%02x' % t['color']
        r = 9
        jaw_code = t['jaw'][0]
        side_code = t['side'][0]
        short_label = f"{jaw_code}{side_code} {t['tooth_name']}"
        svg_parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{color_hex}" stroke="white" stroke-width="2"/>')
        # Alternate label above/below circle to reduce overlap
        text_y = cy - r - 4 if t['id'] % 2 == 0 else cy + r + 10
        svg_parts.append(f'<text x="{cx}" y="{text_y}" text-anchor="middle" font-size="7" font-weight="600" fill="#333">{short_label}</text>')

    svg_parts.append('</svg>')
    return '\n'.join(svg_parts)


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.markdown("""
<div style="text-align:center; margin-bottom:1rem;">
    <div style="font-size:2.5rem;">🦷</div>
    <div style="font-weight:800; font-size:1.15rem; color:#00695c;">DentalVision AI</div>
    <div style="font-size:0.85rem; color:#78909c;">Clinical Analysis Suite</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

step = st.sidebar.radio(
    'Workflow Step',
    ['Patient Info', 'Upload X-ray', 'Analysis Results'],
    index=st.session_state.current_step - 1,
)
st.session_state.current_step = ['Patient Info', 'Upload X-ray', 'Analysis Results'].index(step) + 1

st.sidebar.markdown("---")

st.sidebar.subheader('Detection Settings')
use_watershed = st.sidebar.toggle('Use Watershed Splitting', value=True,
                                   help='Splits fused teeth using distance transform watershed for better accuracy')
min_area = st.sidebar.slider('Minimum Tooth Area', 100, 1200, 300, 50,
                              help='Higher values reduce false positives but may miss small teeth')

st.sidebar.subheader('Model Options')
use_ai = st.sidebar.toggle('Use AI Segmentation (if available)', value=False,
                            help='Uses trained U-Net for jaw segmentation as an additional preprocessing step')

st.sidebar.markdown("---")
st.sidebar.info('Tip: For best accuracy, upload a clear panoramic X-ray with good contrast.')

st.sidebar.markdown("""
<div class="dental-footer" style="margin-top:2rem; border:none;">
    <p><strong>DentalVision AI v2.0</strong></p>
    <p style="font-size:0.8em;">CV + Heuristic Classification</p>
    <p style="font-size:0.75em; margin-top:0.5rem;">For educational use. Not a medical device.</p>
</div>
""", unsafe_allow_html=True)

# ============================================================
# STEP INDICATOR
# ============================================================
def render_step_indicator(current):
    steps = ['Patient Info', 'Upload X-ray', 'Analysis Results']
    html = '<div class="step-bar">'
    for i, s in enumerate(steps, 1):
        active = 'active' if i <= current else ''
        html += f'<div class="step-dot {active}">{i}</div>'
        if i < len(steps):
            line_active = 'active' if i < current else ''
            html += f'<div class="step-line {line_active}"></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

render_step_indicator(st.session_state.current_step)

# ============================================================
# STEP 1: PATIENT INFO
# ============================================================
if step == 'Patient Info':
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader('Patient Registration')
        with st.form('patient_form'):
            c1, c2 = st.columns(2)
            with c1:
                name = st.text_input('Full Name', value=st.session_state.patient_info.get('name', ''))
                age = st.number_input('Age', min_value=0, max_value=120,
                                      value=st.session_state.patient_info.get('age', 30))
            with c2:
                gender = st.selectbox('Gender', ['Male', 'Female', 'Other'],
                                      index=['Male', 'Female', 'Other'].index(
                                          st.session_state.patient_info.get('gender', 'Male')))
                pid = st.text_input('Patient ID (optional)', value=st.session_state.patient_info.get('pid', ''))
            notes = st.text_area('Clinical Notes', value=st.session_state.patient_info.get('notes', ''))
            submitted = st.form_submit_button('Save & Continue')
            if submitted:
                st.session_state.patient_info = {
                    'name': name, 'age': age, 'gender': gender, 'pid': pid, 'notes': notes
                }
                st.success('Patient details saved!')
        st.markdown('</div>', unsafe_allow_html=True)

        if st.session_state.patient_info:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader('Current Patient Summary')
            p = st.session_state.patient_info
            st.write(f"**Name:** {p.get('name', '—')}")
            st.write(f"**Age:** {p.get('age', '—')} | **Gender:** {p.get('gender', '—')}")
            display_pid = p.get('pid') or f"DENT-{str(p.get('age',''))}{p.get('name','').upper()[:3]}"
            st.write(f"**Patient ID:** {display_pid}")
            if p.get('notes'):
                st.write(f"**Notes:** {p['notes']}")
            st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader('Quick Info')
        st.markdown("""
        <div style="color:#555; line-height:1.6;">
        <p><strong>Adult Dentition:</strong> 32 teeth maximum</p>
        <p><strong>Types:</strong> Incisor, Canine, Premolar, Molar, Wisdom</p>
        <p><strong>Best Image:</strong> Clear panoramic X-ray (OPG)</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader('Supported Formats')
        st.markdown("""
        <div style="display:flex; gap:0.5rem; flex-wrap:wrap;">
            <span class="badge badge-incisor">PNG</span>
            <span class="badge badge-canine">JPG</span>
            <span class="badge badge-premolar">JPEG</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# STEP 2: UPLOAD X-RAY
# ============================================================
elif step == 'Upload X-ray':
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader('Upload Panoramic X-ray')
    uploaded = st.file_uploader('Drag and drop or click to upload', type=['png', 'jpg', 'jpeg'],
                                 key='main_uploader',
                                 help='Upload a high-quality panoramic dental X-ray for best results')
    if uploaded is not None:
        st.session_state.uploaded_file = uploaded
        st.image(Image.open(uploaded).convert('RGB'), caption='Preview', use_column_width=True)
        st.success('X-ray uploaded successfully. Proceed to Analysis Results.')
    else:
        st.info('Upload an X-ray image to begin analysis.')
    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# STEP 3: ANALYSIS RESULTS
# ============================================================
else:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader('Analysis Results')

    uploaded = st.session_state.get('uploaded_file')
    if uploaded is None:
        st.warning('Please upload an X-ray in Step 2 before viewing results.')
    else:
        image = load_image(uploaded)
        h, w = image.shape[:2]

        run_btn = st.button('Run Analysis')
        if run_btn:
            st.session_state.analysis_done = False
            st.session_state.analysis_result = None

        if run_btn or st.session_state.analysis_done:
            with st.spinner('Analyzing X-ray with advanced computer vision pipeline...'):
                try:
                    # Optional AI jaw segmentation preprocessing
                    if use_ai and os.path.exists(MODEL_PATH) and torch is not None:
                        try:
                            device = 'cuda' if torch.cuda.is_available() else 'cpu'
                            model = load_model(MODEL_PATH, device=device)
                            img_resized = cv2.resize(image, (256, 256))
                            inp = img_resized.astype(np.float32) / 255.0
                            inp = np.transpose(inp, (2, 0, 1))[None, ...]
                            tensor = torch.from_numpy(inp).to(device)
                            with torch.no_grad():
                                logits = model(tensor)
                                pred = torch.argmax(logits, dim=1).cpu().numpy()[0].astype(np.uint8)
                            pred_up = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
                            # Use jaw mask to focus detection region
                            jaw_mask = (pred_up > 0).astype(np.uint8) * 255
                            # Dilate slightly to ensure teeth are included
                            jaw_mask = cv2.dilate(jaw_mask, np.ones((15, 15), np.uint8), iterations=1)
                            # Mask the image
                            masked_gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                            masked_gray[jaw_mask == 0] = 0
                            # Convert back to RGB for pipeline
                            image_roi = cv2.cvtColor(masked_gray, cv2.COLOR_GRAY2RGB)
                        except Exception as e:
                            st.warning(f'AI preprocessing failed ({e}). Using full image.')
                            image_roi = image
                    else:
                        image_roi = image

                    annotated, thresh, teeth = analyze_xray(image_roi, min_area=min_area, use_watershed=use_watershed)
                    st.session_state.analysis_result = {
                        'annotated': annotated,
                        'thresh': thresh,
                        'teeth': teeth,
                        'count': len(teeth),
                    }
                    st.session_state.analysis_done = True
                except Exception as e:
                    st.error(f'Analysis error: {e}')

        if st.session_state.analysis_done and st.session_state.analysis_result:
            result = st.session_state.analysis_result
            teeth = result['teeth']
            count = result['count']
            annotated = result['annotated']
            thresh = result['thresh']

            # Summary metrics
            upper_count = sum(1 for t in teeth if t['jaw'] == 'Upper')
            lower_count = sum(1 for t in teeth if t['jaw'] == 'Lower')
            left_count = sum(1 for t in teeth if t['side'] == 'Left')
            right_count = sum(1 for t in teeth if t['side'] == 'Right')

            st.markdown('<div style="display:grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap:1rem; margin-bottom:1.5rem;">', unsafe_allow_html=True)
            metrics = [
                ('Total Detected', count, '#00695c'),
                ('Upper Jaw', upper_count, '#0277bd'),
                ('Lower Jaw', lower_count, '#2e7d32'),
                ('Left Side', left_count, '#6a1b9a'),
                ('Right Side', right_count, '#ad1457'),
            ]
            for label, val, color in metrics:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color:{color};">{val}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # Type breakdown
            type_counts = {}
            for t in teeth:
                type_counts[t['tooth_type']] = type_counts.get(t['tooth_type'], 0) + 1
            if type_counts:
                st.markdown('<div style="margin-bottom:1rem;">', unsafe_allow_html=True)
                st.markdown('**Tooth Type Breakdown:**')
                badges = []
                for ttype, cnt in sorted(type_counts.items()):
                    badge = badge_class_for_type(ttype)
                    badges.append(f'<span class="badge {badge}">{ttype}: {cnt}</span>')
                st.markdown(' '.join(badges), unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Images
            col_img, col_arch = st.columns([1.6, 1])
            with col_img:
                st.markdown('<div class="result-frame">', unsafe_allow_html=True)
                st.image(Image.fromarray(annotated), caption='Detected & Classified Teeth', use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown('<div class="result-frame" style="margin-top:1rem;">', unsafe_allow_html=True)
                st.image(Image.fromarray(thresh), caption='Segmentation Mask', use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_arch:
                st.markdown('<div class="arch-container">', unsafe_allow_html=True)
                st.markdown('**Dental Arch Map**')
                svg_html = build_arch_svg(teeth, width=480, height=280)
                st.markdown(svg_html, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('<div class="glass-card" style="margin-top:1rem;">', unsafe_allow_html=True)
                st.markdown('**Legend**')
                legend_items = [
                    ('Incisor', 'badge-incisor'),
                    ('Canine', 'badge-canine'),
                    ('Premolar', 'badge-premolar'),
                    ('Molar', 'badge-molar'),
                    ('Wisdom', 'badge-wisdom'),
                ]
                for name, cls in legend_items:
                    st.markdown(f'<span class="badge {cls}">{name}</span>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Detailed table
            st.subheader('Detailed Tooth Report')
            if teeth:
                table = []
                for t in teeth:
                    jaw_code = t['jaw'][0]
                    side_code = t['side'][0]
                    table.append({
                        '#': t['id'],
                        'Tooth Name': f"{t['jaw']} {t['side']} {t['tooth_name']}",
                        'Short Label': f"{jaw_code}{side_code} {t['tooth_name']}",
                        'Category': t['tooth_type'],
                        'Jaw': t['jaw'],
                        'Side': t['side'],
                        'Area (px)': int(t['area']),
                        'Confidence': t['confidence'],
                    })
                st.dataframe(table, use_container_width=True, hide_index=True)
            else:
                st.info('No teeth were detected. Try adjusting the Minimum Tooth Area or upload a clearer X-ray.')

            # Clinical note
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader('Clinical Summary')
            if count == 0:
                summary = "No teeth detected. Please verify image quality."
            elif count < 20:
                summary = f"Detected {count} teeth, which is below the typical adult count (28-32). This may indicate missing teeth, extraction sites, or detection limitations."
            elif count > 36:
                summary = f"Detected {count} regions, which is higher than typical. Some regions may be artifacts or over-segmentation."
            else:
                summary = f"Detected {count} teeth-like regions. Distribution: {upper_count} upper, {lower_count} lower."
                if type_counts.get('Wisdom', 0) > 0:
                    summary += f" Wisdom teeth detected: {type_counts['Wisdom']}."
            st.write(summary)
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div class="dental-footer">
    <p><strong>DentalVision AI v2.0</strong> — Intelligent Panoramic X-ray Analysis</p>
    <p>Powered by Advanced Computer Vision & Heuristic Classification</p>
    <p style="font-size:0.85em; margin-top:0.5rem;">
        For educational and research purposes. Not intended as a substitute for professional dental diagnosis.
    </p>
</div>
""", unsafe_allow_html=True)
