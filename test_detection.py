import cv2
import numpy as np
from PIL import Image
import os

# Copy relevant functions from app.py for testing

def preprocess_xray(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    smoothed = cv2.bilateralFilter(enhanced, 9, 75, 75)
    return enhanced, smoothed, gray

def compute_dynamic_thresholds(h, w):
    img_area = h * w
    min_area = int(img_area * 0.0005)
    max_area = int(img_area * 0.04)
    block = max(51, int(min(h, w) * 0.03) | 1)
    return min_area, max_area, block


def find_jaw_bands(smoothed):
    h, w = smoothed.shape
    blurred = cv2.GaussianBlur(smoothed, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh == 255) < 0.5:
        thresh = cv2.bitwise_not(thresh)

    row_sums = np.sum(thresh > 0, axis=1).astype(np.float32)
    row_sums = cv2.GaussianBlur(row_sums.reshape(-1, 1), (31, 1), 0).flatten()
    row_sums = (row_sums - row_sums.min()) / (row_sums.max() - row_sums.min() + 1e-6)

    mid = h // 2
    search_start = max(0, mid - h // 3)
    search_end = min(h, mid + h // 3)
    valley = search_start + np.argmin(row_sums[search_start:search_end])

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

    band_h = max(int(h * 0.22), 100)

    upper_band = (max(0, upper_peak - band_h), min(h - 1, upper_peak + band_h))
    lower_band = (max(0, lower_peak - band_h), min(h - 1, lower_peak + band_h))

    if upper_band[1] >= lower_band[0]:
        gap = (upper_band[1] + lower_band[0]) // 2
        upper_band = (upper_band[0], gap)
        lower_band = (gap, lower_band[1])

    return upper_band, lower_band, valley


def segment_teeth(smoothed, upper_band=None, lower_band=None):
    h, w = smoothed.shape
    blurred = cv2.GaussianBlur(smoothed, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(thresh == 255) < 0.5:
        thresh = cv2.bitwise_not(thresh)

    inverted = cv2.bitwise_not(thresh)

    if upper_band is not None or lower_band is not None:
        band_mask = np.zeros((h, w), dtype=np.uint8)
        if upper_band is not None:
            y1, y2 = upper_band
            band_mask[y1:y2, :] = 255
        if lower_band is not None:
            y1, y2 = lower_band
            band_mask[y1:y2, :] = 255
        inverted = cv2.bitwise_and(inverted, band_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(inverted, cv2.MORPH_CLOSE, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=2)
    return cleaned


def split_large_candidate_local(smoothed, mask, cand, min_area, max_area, split_factor=0.3):
    """Apply watershed locally inside a large candidate bbox to split fused teeth."""
    x, y, bw, bh = cand['bbox']
    pad = 20
    x1 = max(0, x - pad); y1 = max(0, y - pad)
    x2 = min(mask.shape[1], x + bw + pad); y2 = min(mask.shape[0], y + bh + pad)
    local_mask = mask[y1:y2, x1:x2]
    local_smooth = smoothed[y1:y2, x1:x2]
    if local_mask.size == 0:
        return [cand]

    dist = cv2.distanceTransform(local_mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, split_factor * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    sure_bg = cv2.dilate(local_mask, np.ones((5, 5), np.uint8), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)
    num_markers, markers = cv2.connectedComponents(sure_fg)
    if num_markers <= 2:  # no meaningful split
        return [cand]
    markers = markers + 1
    markers[unknown == 255] = 0
    local_smooth_color = cv2.cvtColor(local_smooth, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(local_smooth_color, markers)

    regions = []
    for label_id in range(2, num_markers + 1):
        region_mask = np.uint8(markers == label_id) * 255
        cnts, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            perimeter = cv2.arcLength(c, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
            cx, cy, cw, ch = cv2.boundingRect(c)
            aspect = float(cw) / ch if ch > 0 else 0
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / hull_area if hull_area > 0 else 0
            score = 0.0
            if 0.15 <= circularity <= 0.95:
                score += 1.0
            if 0.2 <= aspect <= 3.5:
                score += 1.0
            if solidity > 0.55:
                score += 1.0
            # Offset coordinates back to global
            regions.append({
                'contour': c + np.array([[x1, y1]]),
                'area': area, 'circularity': circularity,
                'aspect_ratio': aspect, 'solidity': solidity,
                'bbox': (cx + x1, cy + y1, cw, ch),
                'center': (cx + x1 + cw/2, cy + y1 + ch/2),
                'score': score,
            })
    return regions if regions else [cand]

def detect_tooth_candidates(cleaned, min_area=300, max_area=50000, img_h=1000, img_w=1000):
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    max_dim = min(img_h, img_w) * 0.35
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        bbox_area = bw * bh
        if bbox_area == 0:
            continue

        compactness = area / bbox_area
        if compactness < 0.15:
            continue

        edges_touched = sum([x <= 5, y <= 5, x + bw >= img_w - 5, y + bh >= img_h - 5])
        if edges_touched >= 2:
            continue
        if max(bw, bh) > max_dim:
            continue

        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter ** 2)
        aspect_ratio = float(bw) / bh if bh > 0 else 0
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0

        if area > 35000 and circularity < 0.35:
            continue
        if circularity < 0.08:
            continue
        if aspect_ratio < 0.2 or aspect_ratio > 3.0:
            continue

        score = 0.0
        if 0.15 <= circularity <= 0.92:
            score += 1.2
        if 0.3 <= aspect_ratio <= 2.0:
            score += 1.0
        if solidity > 0.50:
            score += 1.0
        if compactness > 0.40:
            score += 0.8
        if min_area <= area <= max_area * 0.3:
            score += 0.5
        candidates.append({
            'contour': c, 'area': area, 'circularity': circularity,
            'aspect_ratio': aspect_ratio, 'solidity': solidity, 'compactness': compactness,
            'bbox': (x, y, bw, bh), 'center': (x + bw/2, y + bh/2), 'score': score,
        })
    return candidates

def nms_teeth(teeth, overlap_thresh=0.4):
    if not teeth:
        return []
    teeth = sorted(teeth, key=lambda x: x['score'], reverse=True)
    keep = []
    while teeth:
        best = teeth.pop(0)
        keep.append(best)
        bx, by, bw, bh = best['bbox']
        best_area = bw * bh
        filtered = []
        for t in teeth:
            tx, ty, tw, th = t['bbox']
            inter_x1 = max(bx, tx); inter_y1 = max(by, ty)
            inter_x2 = min(bx+bw, tx+tw); inter_y2 = min(by+bh, ty+th)
            inter_area = max(0, inter_x2-inter_x1) * max(0, inter_y2-inter_y1)
            union = best_area + tw*th - inter_area
            iou = inter_area / union if union > 0 else 0
            if iou < overlap_thresh:
                filtered.append(t)
        teeth = filtered
    return keep

def filter_by_arch_curves(candidates, w, h):
    if len(candidates) < 6:
        return candidates
    mid_y = h / 2
    upper = [c for c in candidates if c['center'][1] < mid_y]
    lower = [c for c in candidates if c['center'][1] >= mid_y]

    def get_arch_median_points(group, nbins=5):
        if len(group) < 3:
            return []
        points = []
        for i in range(nbins):
            x1 = int(w * i / nbins)
            x2 = int(w * (i + 1) / nbins)
            subset = [p for p in group if x1 <= p['center'][0] < x2]
            if len(subset) >= 1:
                mx = np.median([p['center'][0] for p in subset])
                my = np.median([p['center'][1] for p in subset])
                points.append((mx, my))
        return points

    def fit_parabola(points):
        if len(points) < 3:
            return None
        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])
        xs_norm = (xs - w / 2) / (w / 2 + 1e-6)
        coeffs = np.polyfit(xs_norm, ys, 2)
        return coeffs

    def expected_y(x, coeffs):
        xn = (x - w / 2) / (w / 2 + 1e-6)
        return coeffs[0] * xn**2 + coeffs[1] * xn + coeffs[2]

    upper_pts = get_arch_median_points(upper)
    lower_pts = get_arch_median_points(lower)
    upper_coeffs = fit_parabola(upper_pts)
    lower_coeffs = fit_parabola(lower_pts)

    max_dist = max(25, h * 0.08)

    filtered = []
    for c in candidates:
        cx, cy = c['center']
        if cy < mid_y and upper_coeffs is not None:
            ey = expected_y(cx, upper_coeffs)
            if abs(cy - ey) <= max_dist:
                filtered.append(c)
        elif cy >= mid_y and lower_coeffs is not None:
            ey = expected_y(cx, lower_coeffs)
            if abs(cy - ey) <= max_dist:
                filtered.append(c)
        else:
            filtered.append(c)
    return filtered


def classify_all_teeth(teeth, image_w, image_h):
    if not teeth:
        return
    mid_y = image_h / 2
    avg_y = np.mean([t['center'][1] for t in teeth])
    mid_x = image_w / 2

    for t in teeth:
        cx, cy = t['center']
        if cy < avg_y - image_h * 0.015:
            t['jaw'] = 'Upper'
        elif cy > avg_y + image_h * 0.015:
            t['jaw'] = 'Lower'
        else:
            t['jaw'] = 'Upper' if cy < mid_y else 'Lower'

    upper_teeth = [t for t in teeth if t['jaw'] == 'Upper']
    lower_teeth = [t for t in teeth if t['jaw'] == 'Lower']

    for group in (upper_teeth, lower_teeth):
        if not group:
            continue
        group.sort(key=lambda t: t['center'][0])
        group_median_x = np.median([t['center'][0] for t in group])
        margin = image_w * 0.04
        for t in group:
            if t['center'][0] < group_median_x - margin:
                t['side'] = 'Left'
            elif t['center'][0] > group_median_x + margin:
                t['side'] = 'Right'
            else:
                t['side'] = 'Midline'

    groups = {}
    for t in teeth:
        key = (t['jaw'], t['side'])
        groups.setdefault(key, []).append(t)
    for key, group in groups.items():
        group.sort(key=lambda t: abs(t['center'][0] - mid_x))
        for idx, t in enumerate(group, 1):
            if idx <= 2:
                t['tooth_type'] = 'Incisor'
                t['confidence'] = 'High'
            elif idx == 3:
                t['tooth_type'] = 'Canine'
                t['confidence'] = 'High'
            elif idx <= 5:
                t['tooth_type'] = 'Premolar'
                t['confidence'] = 'Medium'
            elif idx <= 7:
                t['tooth_type'] = 'Molar'
                t['confidence'] = 'Medium'
            else:
                t['tooth_type'] = 'Wisdom'
                t['confidence'] = 'Low'

def color_for_type(tooth_type):
    mapping = {
        'Incisor': (255, 183, 77),
        'Canine': (129, 199, 132),
        'Premolar': (79, 195, 247),
        'Molar': (255, 138, 101),
        'Wisdom': (186, 104, 200),
    }
    return mapping.get(tooth_type, (144, 202, 249))


def analyze_xray(image, min_area=300, use_watershed=True):
    h, w = image.shape[:2]
    dyn_min, dyn_max, _ = compute_dynamic_thresholds(h, w)
    scale = min_area / 500.0
    effective_min = max(200, int(dyn_min * scale))
    effective_max = int(dyn_max * scale)
    print(f"Image size: {w}x{h}, dyn_min={dyn_min}, dyn_max={dyn_max}, effective_min={effective_min}, effective_max={effective_max}")

    enhanced, smoothed, gray = preprocess_xray(image)

    upper_band, lower_band, valley = find_jaw_bands(smoothed)
    cleaned = segment_teeth(smoothed, upper_band=upper_band, lower_band=lower_band)
    print(f"After segmentation: {np.sum(cleaned > 0) / 255} foreground pixels")

    candidates = detect_tooth_candidates(cleaned, min_area=effective_min, max_area=effective_max,
                                          img_h=h, img_w=w)
    print(f"Initial candidates (before watershed): {len(candidates)}")

    teeth = []
    split_thresh = effective_min * 2.5
    for cand in candidates:
        if use_watershed and cand['area'] > split_thresh:
            factor = 0.2 if cand['area'] > split_thresh * 3 else 0.25
            split = split_large_candidate_local(smoothed, cleaned, cand, effective_min, effective_max, split_factor=factor)
            teeth.extend(split)
        else:
            teeth.append(cand)
    print(f"After local splitting: {len(teeth)}")

    def in_jaw_bands(t):
        cy = t['center'][1]
        return (upper_band[0] <= cy <= upper_band[1]) or (lower_band[0] <= cy <= lower_band[1])
    teeth = [t for t in teeth if in_jaw_bands(t)]
    print(f"After jaw-band filter: {len(teeth)}")

    teeth = filter_by_arch_curves(teeth, w, h)
    print(f"After arch filtering: {len(teeth)}")

    max_single_area = h * w * 0.006
    teeth = [t for t in teeth if t['area'] <= max_single_area]
    print(f"After max-area filter: {len(teeth)}")

    teeth = nms_teeth(teeth, overlap_thresh=0.25)
    teeth.sort(key=lambda t: (t['center'][1], t['center'][0]))

    classify_all_teeth(teeth, w, h)
    for i, t in enumerate(teeth):
        t['id'] = i + 1
        t['color'] = color_for_type(t['tooth_type'])

    return teeth, cleaned

if __name__ == '__main__':
    img_path = 'Panoramic Dental X-rays With Segmented Mandibles/Panoramic Dental X-rays With Segmented Mandibles/DentalPanoramicXrays/Images/1.png'
    image = np.array(Image.open(img_path).convert('RGB'))
    teeth, mask = analyze_xray(image, min_area=300, use_watershed=True)
    print(f"Final detected teeth: {len(teeth)}")
    for t in teeth:
        print(f"  T{t['id']}: type={t['tooth_type']}, jaw={t['jaw']}, side={t['side']}, area={t['area']:.0f}, circ={t['circularity']:.3f}, conf={t['confidence']}")
    
    # Save annotated image for visual inspection
    from PIL import ImageDraw, ImageFont
    annotated = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(annotated)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
    for t in teeth:
        x, y, bw, bh = t['bbox']
        color = t['color']
        draw.rectangle([x, y, x+bw, y+bh], outline=color, width=3)
        label = f"T{t['id']}"
        draw.text((x+3, y-22), label, fill=color, font=font)
    annotated.save('debug_annotated.png')
    print("Annotated image saved to debug_annotated.png")
    
    # Save debug mask
    cv2.imwrite('debug_mask.png', mask)
    print("Debug mask saved to debug_mask.png")
