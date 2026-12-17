import os
import json
import numpy as np
import cv2
from PIL import Image
import layer_utils as lu

ROOT = lu.ROOT
RAW = os.path.join(ROOT, "assets", "raw")
LAYERS = os.path.join(ROOT, "assets", "layers")
PREVIEW = os.path.join(ROOT, "assets", "preview")
os.makedirs(LAYERS, exist_ok=True)
os.makedirs(PREVIEW, exist_ok=True)


def load_rgba(path):
    return np.array(Image.open(path).convert("RGBA"))


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def save_rgba(arr, name):
    p = os.path.join(LAYERS, name)
    Image.fromarray(arr.astype(np.uint8), "RGBA").save(p)
    return p


def build_ears_and_star_clip():
    """Split gf_06b_ears_rgba into 11_ear_L, 12_ear_R, 13_ahoge, and 27_star_clip."""
    ears = load_rgba(os.path.join(RAW, "gf_06b_ears_rgba.png"))
    h, w, _ = ears.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # 13_ahoge: top center curl — keep ONLY the single largest connected component (no stray ear corners!)
    ahoge = np.zeros_like(ears)
    ah_mask = (xx >= 535) & (xx <= 615) & (yy >= 40) & (yy <= 125) & (ears[:, :, 3] > 0)
    n_c, lbls_c, stats_c, _ = cv2.connectedComponentsWithStats(ah_mask.astype(np.uint8), connectivity=8)
    if n_c > 1:
        best_lbl = 1 + int(np.argmax(stats_c[1:, cv2.CC_STAT_AREA]))
        ah_mask = (lbls_c == best_lbl)
    ahoge[ah_mask] = ears[ah_mask]
    # Extend ahoge root downward by ~12px tucked behind hair crown
    for x in range(558, 586):
        ys = np.where(ahoge[:, x, 3] > 180)[0]
        if len(ys) > 0:
            yb = ys[-1]
            if yb > 90:
                px = ahoge[max(yb - 2, 0), x].copy()
                for dy in range(1, 14):
                    fade = 1.0 if dy < 9 else (14 - dy) / 5.0
                    ahoge[yb + dy, x, :3] = px[:3]
                    ahoge[yb + dy, x, 3] = int(px[3] * fade)
    save_rgba(ahoge, "13_ahoge.png")

    # 11_ear_L: left ear + left small bun (x < 548, not ahoge)
    ear_l = np.zeros_like(ears)
    el_mask = (xx < 548) & (~ah_mask) & (ears[:, :, 3] > 0)
    ear_l[el_mask] = ears[el_mask]
    # Extend inner arch downward-right (~18px toward head center (576, 195)) so ear rotation never gaps
    ear_l = extend_toward_point(ear_l, cx=576, cy=200, steps=18)
    save_rgba(ear_l, "11_ear_L.png")

    # Right group (x > 602): split foreground star hairclip + companion stars + hanging charm -> 27_star_clip
    # Look at grid_ears.png:
    # - Main big 4-point star vertices: top (675,137), right (707,183), bottom (677,235), left (641,182)
    # - Small left star: x 642..665, y 193..227
    # - Small right star: x 682..698, y 196..220
    # - Dangling bottom star charm: x 648..674, y 268..318
    star_poly = np.array([
        [675, 134], [685, 166], [710, 183], [687, 197],
        [698, 210], [687, 222], [677, 238], [665, 209],
        [654, 230], [641, 210], [652, 194], [639, 182],
        [664, 169]
    ], dtype=np.int32)
    star_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(star_mask, [star_poly], 255)
    # Add dangling star charm box
    star_mask[265:322, 645:678] = 255
    star_bool = (star_mask > 0) & (ears[:, :, 3] > 0)

    star_clip = np.zeros_like(ears)
    star_clip[star_bool] = ears[star_bool]
    save_rgba(star_clip, "27_star_clip.png")

    # 12_ear_R: right ear + right bun (keep full right group behind bangs, with inner arch extended!)
    # Keeping the star clip pixels underneath too (or gently intact) ensures zero hole if star clip moves slightly
    ear_r = np.zeros_like(ears)
    er_mask = (xx > 602) & (yy < 260) & (~ah_mask) & (ears[:, :, 3] > 0)
    ear_r[er_mask] = ears[er_mask]
    ear_r = extend_toward_point(ear_r, cx=576, cy=200, steps=18)
    save_rgba(ear_r, "12_ear_R.png")
    print("Saved 11_ear_L, 12_ear_R, 13_ahoge, 27_star_clip")


def extend_toward_point(rgba, cx, cy, steps=18):
    """Smoothly extend the inner ear-base boundary toward (cx, cy) with zero moire/gaps."""
    h, w, _ = rgba.shape
    yy, xx = np.mgrid[0:h, 0:w]
    orig_a = rgba[:, :, 3] > 180
    # Distance to head center (cx, cy)
    dist_c = np.hypot(xx - cx, yy - cy)

    # Iteratively dilate ONLY inward (pixels closer to (cx, cy)) so extension is 100% solid & smooth!
    cur = rgba.copy()
    # First erode 2px along inner boundary to sample clean interior fur color (not dark outline)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    work_rgb = cur[:, :, :3].copy()
    work_a = (cur[:, :, 3] > 180).astype(np.uint8)
    # Build an interior color seed by eroding 1px then dilating RGB cleanly
    eroded_mask = cv2.erode(work_a, k3, iterations=1) > 0
    # Nearest-neighbor fill of interior RGB using distanceTransformWithLabels
    _, indices = cv2.distanceTransformWithLabels((~eroded_mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    # Actually simple iterative 3x3 mean dilation inward is super fast and butter-smooth!
    cur_mask = work_a.astype(bool)
    ext_rgb = work_rgb.astype(np.float32)
    ext_alpha = cur[:, :, 3].astype(np.float32)

    # Identify inner-facing zone: pixels within bounding box of ear that are closer to (cx, cy) than the outer tips
    ys, xs = np.where(cur_mask)
    if len(xs) == 0:
        return rgba
    y0, y1 = max(0, ys.min() - 2), min(h, ys.max() + steps + 2)
    x0, x1 = max(0, xs.min() - steps - 2), min(w, xs.max() + steps + 2)

    sub_m = cur_mask[y0:y1, x0:x1].copy()
    sub_rgb = ext_rgb[y0:y1, x0:x1].copy()
    sub_a = ext_alpha[y0:y1, x0:x1].copy()
    sub_dc = dist_c[y0:y1, x0:x1]

    # Restrict dilation ONLY inside the head/bangs silhouette ellipse (rx=102, ry=108 around (576, 205))
    # so the outer exposed top slopes of both cat ears NEVER get smeared!
    head_zone = (((xx - 576.0) / 102.0) ** 2 + ((yy - 205.0) / 108.0) ** 2) <= 1.0
    sub_head = head_zone[y0:y1, x0:x1]

    for s in range(steps):
        dil = cv2.dilate(sub_m.astype(np.uint8), k3, iterations=1).astype(bool)
        dc_in = np.where(sub_m, sub_dc, -1.0).astype(np.float32)
        max_nb_dc = cv2.dilate(dc_in, k3, iterations=1)
        new_px = dil & (~sub_m) & sub_head & (sub_dc < max_nb_dc - 0.3)
        if not np.any(new_px):
            break
        # Smoothly sample average RGB of existing masked 5x5 neighbors
        m_f = sub_m.astype(np.float32)
        denom = cv2.GaussianBlur(m_f, (5, 5), 1.2) + 1e-6
        for ch in range(3):
            num = cv2.GaussianBlur(sub_rgb[:, :, ch] * m_f, (5, 5), 1.2)
            sub_rgb[:, :, ch] = np.where(new_px, num / denom, sub_rgb[:, :, ch])
        fade = 1.0 if s < steps - 5 else (steps - s) / 6.0
        sub_a[new_px] = 255.0 * fade
        sub_m |= new_px

    out = rgba.copy()
    # Keep original pixels 100% untouched; only fill newly extended pixels where original alpha < 220
    orig_sub_a = out[y0:y1, x0:x1, 3]
    fill = orig_sub_a < 220
    out[y0:y1, x0:x1, :3] = np.where(fill[:, :, None], np.clip(sub_rgb, 0, 255).astype(np.uint8), out[y0:y1, x0:x1, :3])
    out[y0:y1, x0:x1, 3] = np.where(fill, np.maximum(orig_sub_a, np.clip(sub_a, 0, 255).astype(np.uint8)), orig_sub_a)
    return out


def build_front_hair_layers():
    """Split gf_06a_front_hair_rgba into 24_hair_side_L, 25_hair_side_R, and 26_hair_bangs."""
    fh = load_rgba(os.path.join(RAW, "gf_06a_front_hair_rgba.png"))
    h, w, _ = fh.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # Look at grid_front_hair.png:
    # Cheek framing locks curve cleanly around y=288..300; long chest strands drop below y=290!
    # Cut long side locks cleanly at y=292, and extend their top roots upward by 24px behind cheek hair!
    cut_y = 292
    bangs = fh.copy()
    bangs[yy > cut_y] = 0
    # Smooth 4px feather at the cut bottom of cheek locks ONLY where x is in the long-strand column
    # Wait: cheek tips end right around y=295..302, while long strands run down to y=545.
    # So keep bangs down to y=300 where it's the inner cheek tips (x in [505..545] or [605..645]),
    # and cut the hanging strand columns (x < 515 or x > 635) at y=290!
    bangs = fh.copy()
    strand_zone = (yy > 290) & ((xx < 525) | (xx > 625))
    bangs[strand_zone] = 0
    bangs[yy > 304] = 0
    save_rgba(bangs, "26_hair_bangs.png")

    for name, x_cond, x_lo, x_hi in [
        ("24_hair_side_L.png", xx < 576, 440, 520),
        ("25_hair_side_R.png", xx >= 576, 632, 712),
    ]:
        side = np.zeros_like(fh)
        mask = (yy >= 288) & x_cond & (fh[:, :, 3] > 0)
        side[mask] = fh[mask]
        # Extend root smoothly upward by 24px tucked ONLY behind cheek bangs/face (strictly within strand columns!)
        for x in range(x_lo, x_hi):
            ys = np.where((side[:, x, 3] > 180) & (yy[:, x] < 320))[0]
            if len(ys) > 3:
                yt = ys[0]
                if yt <= 298:
                    px = side[min(yt + 3, h - 1), x].copy()
                    for dy in range(1, 24):
                        fade = 1.0 if dy < 16 else (24 - dy) / 8.0
                        side[yt - dy, x, :3] = px[:3]
                        side[yt - dy, x, 3] = int(px[3] * fade)
        save_rgba(side, name)

    # Also softly feather the top inner shoulder attachment edge of 09_arm_L and 10_arm_R
    # so the upper arm seamlessly blends onto 07_torso's bare shoulder during arm swing!
    for arm_name, is_left in [("09_arm_L.png", True), ("10_arm_R.png", False)]:
        ap = os.path.join(LAYERS, arm_name)
        arm = load_rgba(ap)
        # Soft feather along the straight top-inner cut above y=420 where shoulder overlaps torso
        a_ch = arm[:, :, 3].astype(np.float32)
        if is_left:
            # inner shoulder line slopes from (485, 355) to (525, 345) — keep opaque below y=418
            ramp = np.clip((498 - xx) / 14.0, 0.0, 1.0)
        else:
            ramp = np.clip((xx - 654) / 14.0, 0.0, 1.0)
        top_zone = np.clip((420 - yy) / 20.0, 0.0, 1.0)
        blend_factor = 1.0 - top_zone * (1.0 - ramp)
        arm[:, :, 3] = np.clip(a_ch * blend_factor, 0, 255).astype(np.uint8)
        save_rgba(arm, arm_name)
    print("Saved 24_hair_side_L, 25_hair_side_R, 26_hair_bangs (and feathered arm shoulder seams)")


def extract_diff_sprite(src_rgb, base_rgb, box, thresh_lo=12.0, thresh_hi=36.0, fill_interior=False, mask_extra=None):
    """Extract a facial feature sprite by differencing src_rgb against clean face_base_rgb inside box."""
    h, w, _ = src_rgb.shape
    x0, y0, x1, y1 = box
    out = np.zeros((h, w, 4), dtype=np.uint8)

    s = src_rgb[y0:y1, x0:x1].astype(np.float32)
    b = base_rgb[y0:y1, x0:x1].astype(np.float32)
    diff = np.linalg.norm(s - b, axis=2)

    alpha = np.clip((diff - thresh_lo) / max(thresh_hi - thresh_lo, 1.0), 0.0, 1.0)
    if mask_extra is not None:
        alpha *= mask_extra[y0:y1, x0:x1]

    if fill_interior:
        # Close and fill enclosed interior (e.g. open mouth pink interior & white fangs)
        bin_m = (alpha > 0.35).astype(np.uint8)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        closed = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, k3, iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(closed)
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
        alpha = np.maximum(alpha, filled.astype(np.float32))

    # Decontaminate skin color on semi-transparent edges
    fg = s.copy()
    semi = (alpha > 0.03) & (alpha < 0.99)
    a_s = alpha[semi][:, None]
    fg[semi] = np.clip((s[semi] - (1.0 - a_s) * b[semi]) / np.maximum(a_s, 0.15), 0.0, 255.0)
    fg[alpha <= 0.03] = 0.0
    alpha[alpha <= 0.03] = 0.0

    # Zero out tiny isolated noise specks (<4 px)
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.1).astype(np.uint8), connectivity=8)
    for l in range(1, n_lbl):
        if stats[l, cv2.CC_STAT_AREA] < 4:
            alpha[lbls == l] = 0.0
            fg[lbls == l] = 0.0

    out[y0:y1, x0:x1, :3] = fg.astype(np.uint8)
    out[y0:y1, x0:x1, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return out


def build_facial_layers():
    """Extract all open/closed eye sublayers, eyebrows, neutral & open mouths, and nose dot on face_base."""
    master = load_rgb(os.path.join(RAW, "master.png"))
    expr = load_rgb(os.path.join(RAW, "gf_07_expr.png"))
    face_rgba = load_rgba(os.path.join(LAYERS, "14_face_base.png"))
    bangs_rgba = load_rgba(os.path.join(LAYERS, "26_hair_bangs.png"))
    h, w, _ = master.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # Build a flat RGB reference of face_base (for clean differencing)
    face_rgb = face_rgba[:, :, :3].copy()
    # Add cute tiny anime nose dot from master onto 14_face_base (x: 572..580, y: 262..270)
    nose_sprite = extract_diff_sprite(master, face_rgb, (571, 262, 581, 271), thresh_lo=10.0, thresh_hi=26.0)
    na = nose_sprite[:, :, 3:4].astype(np.float32) / 255.0
    face_with_nose = face_rgba.copy()
    face_with_nose[:, :, :3] = np.clip(
        face_rgba[:, :, :3] * (1.0 - na) + nose_sprite[:, :, :3] * na, 0, 255
    ).astype(np.uint8)
    save_rgba(face_with_nose, "14_face_base.png")

    # Keep bangs mask so eye/brow extraction never accidentally pulls in hair tips!
    not_bangs = (bangs_rgba[:, :, 3] < 90).astype(np.float32)
    # Soft feather exclusion around bangs
    not_bangs_soft = np.clip(1.0 - bangs_rgba[:, :, 3].astype(np.float32) / 200.0, 0.0, 1.0)

    # --- 1. Neutral Mouth (master) & Open Double-Fang Mouth (Pass 7) ---
    mouth_neutral = extract_diff_sprite(master, face_rgb, (558, 278, 594, 294), thresh_lo=10.0, thresh_hi=28.0)
    save_rgba(mouth_neutral, "23_mouth_neutral.png")

    mouth_open = extract_diff_sprite(expr, face_rgb, (558, 274, 595, 302), thresh_lo=14.0, thresh_hi=34.0, fill_interior=True)
    save_rgba(mouth_open, "23b_mouth_open.png")

    # --- 2. Closed Smiling Eyes (Pass 7) ---
    # Tighten threshold + dark lash focus so closed lashes have zero faint skin smudge underneath
    expr_lum = 0.299 * expr[:, :, 0] + 0.587 * expr[:, :, 1] + 0.114 * expr[:, :, 2]
    dark_closed_mask = np.clip((205.0 - expr_lum) / 55.0, 0.0, 1.0) * not_bangs_soft
    eye_l_closed = extract_diff_sprite(expr, face_rgb, (505, 232, 560, 256), thresh_lo=18.0, thresh_hi=42.0, mask_extra=dark_closed_mask)
    eye_r_closed = extract_diff_sprite(expr, face_rgb, (592, 232, 647, 256), thresh_lo=18.0, thresh_hi=42.0, mask_extra=dark_closed_mask)
    save_rgba(eye_l_closed, "17b_eye_L_closed.png")
    save_rgba(eye_r_closed, "20b_eye_R_closed.png")

    # --- 3. Eyebrows: clean, smooth anti-aliased anime eyebrow curves matching master.png ---
    # Exact positions from grid_face_2x.png: Left brow (524..552, y~209), Right brow (599..627, y~209)
    for bname, pts in [
        ("21_eyebrow_L.png", np.array([[524, 211], [532, 208], [542, 208], [552, 210]], dtype=np.float32)),
        ("22_eyebrow_R.png", np.array([[599, 210], [609, 208], [619, 208], [627, 211]], dtype=np.float32)),
    ]:
        # Supersample 4x for razor-smooth anti-aliased thin anime eyebrows (plum-brown matching her lineart)
        ss = 4
        canvas_a = np.zeros((120 * ss, 160 * ss), dtype=np.uint8)
        ox, oy = 500, 180
        # Smooth cubic interpolation along brow points
        ts = np.linspace(0, 1, 60)
        xs_s = np.interp(ts, np.linspace(0, 1, len(pts)), pts[:, 0])
        ys_s = np.interp(ts, np.linspace(0, 1, len(pts)), pts[:, 1])
        # Slight smooth quadratic arch
        arch = -1.6 * 4.0 * ts * (1.0 - ts)
        for i in range(len(ts) - 1):
            p1 = (int(round((xs_s[i] - ox) * ss)), int(round((ys_s[i] + arch[i] - oy) * ss)))
            p2 = (int(round((xs_s[i + 1] - ox) * ss)), int(round((ys_s[i + 1] + arch[i + 1] - oy) * ss)))
            # Slightly tapered thickness at ends
            t_mid = 0.5 * (ts[i] + ts[i + 1])
            thick = max(2, int(round((1.5 + 1.0 * np.sin(np.pi * t_mid)) * ss * 0.75)))
            cv2.line(canvas_a, p1, p2, 220, thickness=thick, lineType=cv2.LINE_AA)
        down_a = cv2.resize(canvas_a, (160, 120), interpolation=cv2.INTER_AREA)
        out_b = np.zeros((h, w, 4), dtype=np.uint8)
        out_b[oy:oy + 120, ox:ox + 160, 0] = 104
        out_b[oy:oy + 120, ox:ox + 160, 1] = 74
        out_b[oy:oy + 120, ox:ox + 160, 2] = 108
        out_b[oy:oy + 120, ox:ox + 160, 3] = down_a
        save_rgba(out_b, bname)

    # --- 4. Open Eyes: Sclera (white) + Iris (pink / gold) + Eyelashes (dark upper/lower) ---
    # Based directly on grid_face_2x.png exact coordinates:
    eye_specs = [
        # Left eye (magenta-pink)
        dict(
            side="L",
            box=(504, 221, 560, 263),
            sclera_poly=np.array([
                [516, 240], [523, 232], [536, 230], [548, 233],
                [554, 241], [552, 253], [540, 259], [524, 258], [517, 250]
            ], dtype=np.int32),
            iris_cx=538.5, iris_cy=245.0, iris_rx=12.8, iris_ry=13.5,
            white_name="15_eye_L_white.png",
            iris_name="16_eye_L_iris.png",
            lash_name="17_eye_L_lash.png",
        ),
        # Right eye (golden-yellow)
        dict(
            side="R",
            box=(592, 221, 648, 263),
            sclera_poly=np.array([
                [598, 241], [605, 233], [617, 230], [630, 232],
                [636, 240], [635, 250], [628, 258], [612, 259], [600, 253]
            ], dtype=np.int32),
            iris_cx=614.0, iris_cy=245.0, iris_rx=12.8, iris_ry=13.5,
            white_name="18_eye_R_white.png",
            iris_name="19_eye_R_iris.png",
            lash_name="20_eye_R_lash.png",
        ),
    ]

    for spec in eye_specs:
        x0, y0, x1, y1 = spec["box"]

        # 4a. Clean full white sclera with soft anime top eyelid shadow
        sclera = np.zeros((h, w, 4), dtype=np.uint8)
        sm = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(sm, [spec["sclera_poly"]], 255)
        sm_blur = cv2.GaussianBlur(sm.astype(np.float32), (3, 3), 0.7)
        # Subtle anime cool lavender-gray shadow along top 5px of sclera
        y_top_s = spec["sclera_poly"][:, 1].min()
        shadow_t = np.clip((yy - y_top_s) / 9.0, 0.0, 1.0)
        sr = (224 + 29 * shadow_t).astype(np.uint8)
        sg = (218 + 33 * shadow_t).astype(np.uint8)
        sb = (232 + 21 * shadow_t).astype(np.uint8)
        sclera[:, :, 0] = sr
        sclera[:, :, 1] = sg
        sclera[:, :, 2] = sb
        sclera[:, :, 3] = np.clip(sm_blur, 0, 255).astype(np.uint8)
        save_rgba(sclera, spec["white_name"])

        # 4b. Crisp Iris (exact pixels from master inside the iris ellipse, clipped below upper lash arch)
        iris = np.zeros((h, w, 4), dtype=np.uint8)
        dx = (xx - spec["iris_cx"]) / spec["iris_rx"]
        dy = (yy - spec["iris_cy"]) / spec["iris_ry"]
        ell = np.sqrt(dx * dx + dy * dy)
        # Soft anti-aliased circular-oval mask for the iris
        iris_a = np.clip((1.03 - ell) / 0.14, 0.0, 1.0)
        # Exclude pixels above y=232 (upper lash) and exclude outer pure white sclera outside iris color
        patch_m = master.astype(np.float32)
        sat_m = patch_m.max(axis=2) - patch_m.min(axis=2)
        lum_m = 0.299 * patch_m[:, :, 0] + 0.587 * patch_m[:, :, 1] + 0.114 * patch_m[:, :, 2]
        # Keep iris pixels (either colored OR dark pupil OR specular highlight inside ell < 0.85)
        is_iris_px = (ell < 0.86) | (sat_m > 22.0) | (lum_m < 170.0)
        iris_a *= is_iris_px.astype(np.float32)
        iris_a[yy < 232] = 0.0
        iris_a[yy > 259] = 0.0
        iris[:, :, :3] = master
        iris[:, :, 3] = np.clip(iris_a * 255.0, 0, 255).astype(np.uint8)
        save_rgba(iris, spec["iris_name"])

        # 4c. Crisp Eyelashes (preserve FULL thick dark upper eyelash + winged outer corners + crease + lower lash!)
        # Do NOT mask dark winged lash tips by bangs — instead exclude bluish-purple hair by color (B - R > 18)!
        m_lum = 0.299 * master[:, :, 0] + 0.587 * master[:, :, 1] + 0.114 * master[:, :, 2]
        m_sat = master.max(axis=2).astype(np.float32) - master.min(axis=2).astype(np.float32)
        not_purple_hair = ((master[:, :, 2].astype(np.float32) - master[:, :, 0].astype(np.float32)) < 16.0).astype(np.float32)
        lash_allow = np.maximum(not_bangs_soft, ((m_lum < 115.0) & (not_purple_hair > 0.5)).astype(np.float32))
        full_eye = extract_diff_sprite(master, face_rgb, spec["box"], thresh_lo=12.0, thresh_hi=32.0, mask_extra=lash_allow)
        lash = full_eye.copy()
        inside_sclera = (sm > 128)
        # Only erase interior white sclera (bright, low sat) and colored iris below the upper lash arch (y >= 238)!
        is_sclera_white = inside_sclera & (m_lum > 145.0) & (yy >= 237) & (yy <= 257)
        is_iris_body = (ell < 0.96) & (yy >= 238) & (yy <= 257)
        # Always preserve thick dark eyelash pixels (m_lum < 120, not purple hair, outside inner pupil)
        is_dark_lash = (m_lum < 125.0) & (m_sat < 60.0) & (not_purple_hair > 0.5) & ~((ell < 0.78) & (yy >= 239) & (yy <= 254))
        erase_interior = (is_sclera_white | is_iris_body) & (~is_dark_lash)
        lash[erase_interior] = 0
        lash[yy < 221] = 0
        save_rgba(lash, spec["lash_name"])

    print("Saved all facial layers (14..23b)!")


def build_verification_previews():
    """Composite all layers in exact Z-order and compare against master.png."""
    z_order_neutral = [
        "01_tail.png",
        "02_hair_back.png",
        "03_coat_tail_L.png",
        "04_coat_tail_R.png",
        "05_leg_L.png",
        "06_leg_R.png",
        "07_torso.png",
        "08_skirt.png",
        "09_arm_L.png",
        "10_arm_R.png",
        "11_ear_L.png",
        "12_ear_R.png",
        "13_ahoge.png",
        "24_hair_side_L.png",
        "25_hair_side_R.png",
        "14_face_base.png",
        "15_eye_L_white.png",
        "16_eye_L_iris.png",
        "17_eye_L_lash.png",
        "18_eye_R_white.png",
        "19_eye_R_iris.png",
        "20_eye_R_lash.png",
        "23_mouth_neutral.png",
        "26_hair_bangs.png",
        "21_eyebrow_L.png",
        "22_eyebrow_R.png",
        "27_star_clip.png",
    ]

    z_order_happy = [
        "01_tail.png",
        "02_hair_back.png",
        "03_coat_tail_L.png",
        "04_coat_tail_R.png",
        "05_leg_L.png",
        "06_leg_R.png",
        "07_torso.png",
        "08_skirt.png",
        "09_arm_L.png",
        "10_arm_R.png",
        "11_ear_L.png",
        "12_ear_R.png",
        "13_ahoge.png",
        "24_hair_side_L.png",
        "25_hair_side_R.png",
        "14_face_base.png",
        "17b_eye_L_closed.png",
        "20b_eye_R_closed.png",
        "23b_mouth_open.png",
        "26_hair_bangs.png",
        "21_eyebrow_L.png",
        "22_eyebrow_R.png",
        "27_star_clip.png",
    ]

    def composite(names):
        canvas = Image.new("RGBA", (1152, 1536), (185, 185, 185, 255))
        for n in names:
            layer = Image.open(os.path.join(LAYERS, n)).convert("RGBA")
            canvas = Image.alpha_composite(canvas, layer)
        return canvas.convert("RGB")

    comp_neutral = composite(z_order_neutral)
    comp_happy = composite(z_order_happy)
    master = Image.open(os.path.join(RAW, "master.png")).convert("RGB")

    comp_neutral.save(os.path.join(PREVIEW, "composite_neutral.png"))
    comp_happy.save(os.path.join(PREVIEW, "composite_happy.png"))

    # Full-body 3-panel comparison (scaled 50% for fast visual inspection)
    w, h = 576, 768
    panel = Image.new("RGB", (w * 3, h), (40, 40, 40))
    panel.paste(master.resize((w, h), Image.LANCZOS), (0, 0))
    panel.paste(comp_neutral.resize((w, h), Image.LANCZOS), (w, 0))
    panel.paste(comp_happy.resize((w, h), Image.LANCZOS), (w * 2, 0))
    panel.save(os.path.join(PREVIEW, "compare_fullbody.png"))

    # High-res 3-panel Head/Face comparison (x=380..772, y=40..440)
    box = (380, 40, 772, 440)
    bw, bh = box[2] - box[0], box[3] - box[1]
    fpanel = Image.new("RGB", (bw * 3, bh), (40, 40, 40))
    fpanel.paste(master.crop(box), (0, 0))
    fpanel.paste(comp_neutral.crop(box), (bw, 0))
    fpanel.paste(comp_happy.crop(box), (bw * 2, 0))
    fpanel.save(os.path.join(PREVIEW, "compare_head.png"))

    # Compute pixel MAE inside character bbox
    m_arr = np.array(master).astype(np.float32)
    c_arr = np.array(comp_neutral).astype(np.float32)
    mae = float(np.mean(np.abs(m_arr - c_arr)))
    print(f"Composite full-canvas MAE vs master: {mae:.2f} / 255")
    print("Saved compare_fullbody.png and compare_head.png")


if __name__ == "__main__":
    build_ears_and_star_clip()
    build_front_hair_layers()
    build_facial_layers()
    build_verification_previews()
