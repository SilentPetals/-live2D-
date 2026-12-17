"""
Stage 3.6 Precision Asset Pipeline:
  1. Sub-pixel registers and color-line mattes the 3 Nano Banana body/arm upgrades:
       - gf_08_torso_clean_raw.jpg      -> 07_torso.png (armless, outline-free feathered shoulder sockets!)
       - gf_09a_upper_arms_raw.jpg      -> 09a_upper_arm_L.png / 10a_upper_arm_R.png (full smooth deltoid dome + puffed white sleeves)
       - gf_09b_forearm_sleeves_raw.jpg -> 09b_forearm_L.png   / 10b_forearm_R.png   (rounded-top starry bell sleeves, zero hand residue)
  2. Slices, color-line mattes, straightens, and wrist-normalizes the 3x3 Hand Gesture Sprite Sheet:
       - assets/hands/sprites/{open,peace,point,catpaw,fist,thumbsup,ok,three,heart}.png (256x256, unified wrist pivot)
  3. Splits the Dual-Side Open 5-Finger Hand Sheet into Palm-Front & Back-of-Hand articulated rigs:
       - assets/hands/rig5/palm/{base,thumb,index,middle,ring,pinky}.png (384x384)
       - assets/hands/rig5/back/{base,thumb,index,middle,ring,pinky}.png (384x384)
  4. Writes assets/hands/hands_meta.json + updates assets/layers_meta.json + generates visual QC sheets.
"""

import os
import json
import math
import tempfile
import numpy as np
import cv2
from PIL import Image

from layer_utils import ROOT, remove_gray_bg_to_rgba

RAW_DIR = os.path.join(ROOT, "assets", "raw")
LAYERS_DIR = os.path.join(ROOT, "assets", "layers")
HANDS_DIR = os.path.join(ROOT, "assets", "hands")
SPRITES_DIR = os.path.join(HANDS_DIR, "sprites")
RIG5_PALM_DIR = os.path.join(HANDS_DIR, "rig5", "palm")
RIG5_BACK_DIR = os.path.join(HANDS_DIR, "rig5", "back")
SCRATCH_DIR = os.path.join(tempfile.gettempdir(), "hakimi_live2d_scratch")

for d in [SPRITES_DIR, RIG5_PALM_DIR, RIG5_BACK_DIR, SCRATCH_DIR]:
    os.makedirs(d, exist_ok=True)


def save_rgba(arr, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), "RGBA").save(path)


def align_roi_ecc(src_rgb, ref_rgb, roi_box, motion=cv2.MOTION_AFFINE):
    """
    Sub-pixel align src_rgb (H,W,3) to ref_rgb (H,W,3) using ECC inside roi_box=(x0,y0,x1,y1).
    Returns warped src_rgb and warp_matrix.
    """
    x0, y0, x1, y1 = roi_box
    ref_gray = cv2.cvtColor(ref_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    src_gray = cv2.cvtColor(src_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # First estimate coarse integer translation with phaseCorrelate
    shift, resp = cv2.phaseCorrelate(src_gray, ref_gray)
    dx0, dy0 = float(shift[0]), float(shift[1])
    if abs(dx0) > 60 or abs(dy0) > 60:
        dx0, dy0 = 0.0, 0.0

    if motion == cv2.MOTION_TRANSLATION:
        warp = np.array([[1.0, 0.0, -dx0], [0.0, 1.0, -dy0]], dtype=np.float32)
    else:
        warp = np.array([[1.0, 0.0, -dx0], [0.0, 1.0, -dy0]], dtype=np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-5)
    try:
        cc, warp = cv2.findTransformECC(ref_gray, src_gray, warp, motion, criteria, None, 3)
    except cv2.error:
        cc = -1.0
        warp = np.array([[1.0, 0.0, -dx0], [0.0, 1.0, -dy0]], dtype=np.float32)

    # Convert ROI-local warp matrix into full-image warp matrix
    # In ROI coords: p_src_roi = A * p_ref_roi + t
    # Full coords: p_roi = p_full - o, so p_src = A * (p_ref - o) + t + o = A * p_ref + (t + o - A*o)
    A = warp[:, :2]
    t = warp[:, 2]
    o = np.array([float(x0), float(y0)], dtype=np.float32)
    t_full = t + o - A @ o
    M_full = np.hstack([A, t_full[:, None]]).astype(np.float32)

    h, w = ref_rgb.shape[:2]
    bg = tuple(int(v) for v in np.median(src_rgb[:20, :20].reshape(-1, 3), axis=0))
    warped = cv2.warpAffine(
        src_rgb,
        M_full,
        (w, h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg,
    )
    return warped, M_full, cc


# ==============================================================================
# PART 1: Seamless Torso + Upper Arms + Rounded-Top Forearm Bell Sleeves
# ==============================================================================
def rebuild_seamless_torso_and_arms():
    print("\n=== PART 1: Rebuilding Seamless Torso + Upper Arms + Forearm Sleeves ===")
    ref_body = np.array(Image.open(os.path.join(RAW_DIR, "gf_03_body.png")).convert("RGB"))
    ref_arms = np.array(Image.open(os.path.join(RAW_DIR, "gf_04_arms.png")).convert("RGB"))
    h, w = ref_body.shape[:2]  # 1152 x 1536
    yy, xx = np.mgrid[0:h, 0:w]

    # --- 1A. Clean Armless Torso (gf_08_torso_clean_raw.jpg -> 07_torso.png) ---
    raw_torso = np.array(
        Image.open(os.path.join(RAW_DIR, "gf_08_torso_clean_raw.jpg")).convert("RGB").resize((w, h), Image.LANCZOS)
    )
    # Match torso + bodice ROI
    aligned_torso_rgb, M_t, cc_t = align_roi_ecc(raw_torso, ref_body, (440, 310, 712, 650), cv2.MOTION_AFFINE)
    print(f"  [Torso ECC] cc={cc_t:.5f} M={np.round(M_t, 4).tolist()}")
    Image.fromarray(aligned_torso_rgb).save(os.path.join(RAW_DIR, "gf_08_torso_clean.png"))

    torso_full_rgba = np.array(
        remove_gray_bg_to_rgba(
            Image.fromarray(aligned_torso_rgb),
            tol_bg=18.0,
            remove_interior_holes=True,
            white_fabric_safe=True,
            edge_choke=0.14,
        )
    )
    save_rgba(torso_full_rgba, os.path.join(RAW_DIR, "gf_08_torso_clean_rgba.png"))

    # Use existing skirt mask to keep exact V-waistband seam + 28px downward tuck behind skirt
    prev_sk = np.array(Image.open(os.path.join(LAYERS_DIR, "08_skirt.png")).convert("RGBA"))
    prev_sk_m = prev_sk[:, :, 3] > 80
    sk_top = np.full(w, 9999, dtype=np.int32)
    for x in range(w):
        ys = np.where(prev_sk_m[:, x])[0]
        if len(ys) > 0:
            sk_top[x] = ys[0]

    torso = np.zeros_like(torso_full_rgba)
    torso_mask = (yy < 640) & (~prev_sk_m) & (torso_full_rgba[:, :, 3] > 0)
    torso[torso_mask] = torso_full_rgba[torso_mask]

    # Downward midriff tuck behind skirt V-waistband (strictly inside narrow waist x=496..656!)
    for x in range(496, 656):
        if sk_top[x] < 9000:
            ys = np.where((torso[:, x, 3] > 180) & (yy[:, x] <= sk_top[x] + 2))[0]
            if len(ys) > 0:
                yb = ys[-1]
                px = torso[max(yb - 2, 0), x].copy()
                for dy in range(1, 26):
                    if yb + dy < h:
                        fade = 1.0 if dy < 18 else (26 - dy) / 8.0
                        torso[yb + dy, x, :3] = px[:3]
                        torso[yb + dy, x, 3] = int(px[3] * fade)

    # ------------------------------------------------------------------
    # CONTINUOUS HALTER-TUCKED SHOULDER ARCHITECTURE (ZERO BARE-SKIN SEAM!):
    # 1. Measure exact smooth outer edge of the opaque dark-navy halter dress (INCLUDING its outer dark outline).
    # 2. 07_torso stops cleanly right at the outer border of the dark-navy halter strap (no bare shoulder skin!).
    # 3. 09a/10a_upper_arm carries ONE pure, unbroken continuous clavicle + shoulder + arm tube extending
    #    ~30px deep behind the opaque halter strap with crisp C1 anime outlines on BOTH top & bottom edges,
    #    deformed smoothly at 60fps via Cubic Bezier Centerline Tube Skinning in WebGL2!
    # ------------------------------------------------------------------
    tb_rgb = torso_full_rgba[:, :, :3].astype(np.float32)
    tb_a = torso_full_rgba[:, :, 3].astype(np.float32)
    tb_lum = 0.299 * tb_rgb[:, :, 0] + 0.587 * tb_rgb[:, :, 1] + 0.114 * tb_rgb[:, :, 2]

    is_navy_core = (
        (tb_a > 160) & (yy >= 332) & (yy <= 620)
        & (tb_lum < 130.0) & ((tb_rgb[:, :, 2] - tb_rgb[:, :, 0]) > 4.0)
    )
    navy_dil = cv2.dilate(is_navy_core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0

    dress_edge_L = np.full(h, 530.0, dtype=np.float32)
    dress_edge_R = np.full(h, 622.0, dtype=np.float32)
    for y_i in range(340, 460):
        xsL = np.where(navy_dil[y_i, :576])[0]
        xsR = np.where(navy_dil[y_i, 576:])[0] + 576
        if len(xsL) > 0:
            dress_edge_L[y_i] = float(xsL.min())
        if len(xsR) > 0:
            dress_edge_R[y_i] = float(xsR.max())
    dress_edge_L[340:460] = cv2.GaussianBlur(dress_edge_L[340:460].reshape(-1, 1), (1, 11), 2.5).ravel()
    dress_edge_R[340:460] = cv2.GaussianBlur(dress_edge_R[340:460].reshape(-1, 1), (1, 11), 2.5).ravel()
    edgeL_grid = dress_edge_L[yy]
    edgeR_grid = dress_edge_R[yy]

    sh_y = (yy >= 346) & (yy <= 438)
    keep_torso_L = np.clip((xx.astype(np.float32) - (edgeL_grid - 2.0)) / 2.0, 0.0, 1.0)
    keep_torso_R = np.clip(((edgeR_grid + 2.0) - xx.astype(np.float32)) / 2.0, 0.0, 1.0)
    keep_torso = np.where(sh_y, np.where(xx < 576, keep_torso_L, keep_torso_R), 1.0)

    torso[:, :, 3] = np.clip(torso[:, :, 3].astype(np.float32) * keep_torso, 0, 255).astype(np.uint8)
    torso[torso[:, :, 3] < 4] = 0
    save_rgba(torso, os.path.join(LAYERS_DIR, "07_torso.png"))
    print("  Saved upgraded 07_torso.png (smooth halter-border trim, zero bare-skin seam)")

    # --- 1B. Seamless Upper Arms + White Puff Sleeves (gf_09a_upper_arms_raw.jpg) ---
    raw_ua = np.array(
        Image.open(os.path.join(RAW_DIR, "gf_09a_upper_arms_raw.jpg")).convert("RGB").resize((w, h), Image.LANCZOS)
    )
    # Align strictly on the bare shoulder + lavender upper-arm cuff + upper white sleeve (y=356..476, ABOVE navy bell sleeve!)
    ua_L_rgb, M_uaL, cc_uaL = align_roi_ecc(raw_ua, ref_arms, (410, 356, 515, 474), cv2.MOTION_TRANSLATION)
    ua_R_rgb, M_uaR, cc_uaR = align_roi_ecc(raw_ua, ref_arms, (637, 356, 742, 474), cv2.MOTION_TRANSLATION)
    print(f"  [UpperArm L ECC] cc={cc_uaL:.5f} | [UpperArm R ECC] cc={cc_uaR:.5f}")

    ua_combined_rgb = np.zeros_like(ref_arms)
    ua_combined_rgb[:, :576] = ua_L_rgb[:, :576]
    ua_combined_rgb[:, 576:] = ua_R_rgb[:, 576:]
    Image.fromarray(ua_combined_rgb).save(os.path.join(RAW_DIR, "gf_09a_upper_arms.png"))

    ua_rgba_all = np.array(
        remove_gray_bg_to_rgba(
            Image.fromarray(ua_combined_rgb),
            tol_bg=18.0,
            remove_interior_holes=True,
            white_fabric_safe=True,
            edge_choke=0.14,
        )
    )
    save_rgba(ua_rgba_all, os.path.join(RAW_DIR, "gf_09a_upper_arms_rgba.png"))

    # Build SPOTLESS CONTINUOUS Clavicle + Shoulder + Bare Arm + Puff Sleeve on 09a/10a_upper_arm!
    # Built purely in canonical Left-side coordinates (mirrored cleanly for Right) from ua_rgba_all alone:
    #   - Zero halter-strap lineart bleed (never copies pixels from torso!)
    #   - Softly heals rest-pose inward axillary fold stub so raised T-pose/Cheer arms stay sleek & clean
    #   - Continues BOTH top (collarbone) AND bottom (armpit -> inner bicep) as razor-crisp C1 anime outlines
    #     tucked ~30px deep behind the opaque dark-navy halter bodice (zero blurry haze, zero double line!).
    xx_f = xx.astype(np.float32)
    yy_f = yy.astype(np.float32)

    def _sstep(e0, e1, val):
        t = np.clip((val - e0) / (e1 - e0), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    for is_left in [True, False]:
        side = "L" if is_left else "R"
        pref = "09" if is_left else "10"

        if is_left:
            src_ua = ua_rgba_all.copy()
            src_ua[:, 576:] = 0
        else:
            src_ua = ua_rgba_all[:, ::-1, :].copy()
            src_ua[:, 576:] = 0

        rgb = src_ua[:, :, :3].astype(np.float32)
        a = src_ua[:, :, 3].astype(np.float32) / 255.0
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        # Sample exact anime lineart color & clean vertical skin gradient directly from ua
        top_line_px = (xx >= 475) & (xx <= 504) & (yy >= 351) & (yy <= 363) & (a > 0.7) & (lum < 145.0)
        line_col = np.median(rgb[top_line_px], axis=0) if np.any(top_line_px) else np.array([104.0, 74.0, 82.0])

        skin_top = np.median(rgb[(xx >= 480) & (xx <= 503) & (yy >= 359) & (yy <= 372) & (a > 0.9) & (lum > 205)], axis=0)
        skin_bot = np.median(rgb[(xx >= 468) & (xx <= 488) & (yy >= 400) & (yy <= 416) & (a > 0.9) & (lum > 195)], axis=0)
        blush_col = skin_bot * 0.92 + np.array([235.0, 182.0, 178.0]) * 0.08

        col_ref = np.zeros((h, 3), dtype=np.float32)
        for y_i in range(350, 445):
            valid = (a[y_i, 486:504] > 0.92) & (lum[y_i, 486:504] > 212.0)
            if np.sum(valid) >= 3:
                col_ref[y_i] = np.median(rgb[y_i, 486:504][valid], axis=0)
            else:
                valid2 = (a[y_i, 474:504] > 0.90) & (lum[y_i, 474:504] > 202.0)
                if np.any(valid2):
                    col_ref[y_i] = np.median(rgb[y_i, 474:504][valid2], axis=0)
                else:
                    t_v = np.clip((y_i - 362.0) / 48.0, 0.0, 1.0)
                    col_ref[y_i] = (1.0 - t_v) * skin_top + t_v * skin_bot
        col_ref[350:445] = cv2.GaussianBlur(col_ref[350:445].reshape(-1, 1, 3), (1, 13), 3.0).reshape(-1, 3)

        # Measure exact inner bicep x-edge at y=418 so C1 bottom Hermite joins sub-pixel cleanly
        xs_join = np.where(a[418, 470:512] > 0.5)[0] + 470
        x_join = float(xs_join[-1]) if len(xs_join) else 496.0
        x0_b = x_join - 2.0
        x1_b = x_join + 24.0
        y0_b = 423.0
        y1_b = 393.5
        m0_b = -2.35 * (x1_b - x0_b)
        m1_b = -0.04 * (x1_b - x0_b)

        t_b = np.clip((xx_f - x0_b) / (x1_b - x0_b), 0.0, 1.0)
        h00 = 2 * t_b**3 - 3 * t_b**2 + 1
        h10 = t_b**3 - 2 * t_b**2 + t_b
        h01 = -2 * t_b**3 + 3 * t_b**2
        h11 = t_b**3 - t_b**2
        y_bot_curve = np.where(
            xx_f <= x1_b,
            h00 * y0_b + h10 * m0_b + h01 * y1_b + h11 * m1_b,
            y1_b - 0.04 * (xx_f - x1_b),
        )

        ys_top500 = np.where(a[345:375, 500] > 0.5)[0] + 345
        y_top_500 = float(ys_top500[0]) if len(ys_top500) else 353.0
        y_top_curve = y_top_500 - 0.145 * np.maximum(0.0, xx_f - 500.0)

        # Softly heal rest-pose inward axillary fold strictly inside silhouette (leaving crisp lower outline intact)
        rgb_h = rgb.copy()
        ref_y_rgb = col_ref[yy]
        ref_lum = 0.299 * ref_y_rgb[:, :, 0] + 0.587 * ref_y_rgb[:, :, 1] + 0.114 * ref_y_rgb[:, :, 2]
        crease_zone = (xx_f >= 483.0) & (xx_f <= x_join + 8.0) & (yy_f >= 384.0) & (yy_f <= y_bot_curve - 2.6)
        darkness = np.clip((ref_lum - lum - 3.0) / 26.0, 0.0, 1.0)
        heal_mask = crease_zone * darkness * _sstep(483.0, 488.0, xx_f) * _sstep(384.0, 392.0, yy_f)
        healed_col = ref_y_rgb * 0.96 + blush_col[None, None, :] * 0.04
        rgb_h = rgb_h * (1.0 - heal_mask[:, :, None]) + healed_col * heal_mask[:, :, None]

        # Signed perpendicular distances to C1 top & bottom contours for razor-crisp anime lineart
        dy_dx_b = np.where(
            xx_f <= x1_b,
            ((6 * t_b**2 - 6 * t_b) * y0_b + (3 * t_b**2 - 4 * t_b + 1) * m0_b
             + (-6 * t_b**2 + 6 * t_b) * y1_b + (3 * t_b**2 - 2 * t_b) * m1_b) / (x1_b - x0_b),
            -0.04,
        )
        dist_bot = (y_bot_curve - yy_f) / np.sqrt(1.0 + dy_dx_b ** 2)
        dy_dx_t = np.where(xx_f >= 500.0, -0.145, 0.0)
        dist_top = (yy_f - y_top_curve) / np.sqrt(1.0 + dy_dx_t ** 2)

        tube_a = (
            np.clip((dist_top + 1.0) / 1.4, 0.0, 1.0)
            * np.clip((dist_bot + 1.0) / 1.4, 0.0, 1.0)
            * _sstep(x0_b - 1.0, x0_b + 4.0, xx_f)
            * np.clip((546.0 - xx_f) / 3.0, 0.0, 1.0)
        )

        under_shade = np.exp(-np.maximum(0.0, dist_bot - 1.8) / 5.5) * 0.14
        tube_skin = ref_y_rgb * (1.0 - under_shade[:, :, None]) + blush_col[None, None, :] * under_shade[:, :, None]

        top_stroke = np.exp(-((dist_top - 0.85) / 1.05) ** 2) * 0.86 * _sstep(499.0, 504.0, xx_f)
        bot_stroke = np.exp(-((dist_bot - 0.85) / 1.05) ** 2) * 0.86 * _sstep(x0_b + 1.0, x0_b + 5.0, xx_f)
        stroke_w = np.clip(np.maximum(top_stroke, bot_stroke), 0.0, 0.90)
        tube_rgb = tube_skin * (1.0 - stroke_w[:, :, None]) + line_col[None, None, :] * stroke_w[:, :, None]

        ua_trim = np.where(xx_f >= x0_b + 1.0, np.clip((dist_bot + 1.0) / 1.4, 0.0, 1.0), 1.0)
        ua_clean_a = a * ua_trim * (1.0 - tube_a * _sstep(497.0, 507.0, xx_f))
        near_bot_join = _sstep(x0_b + 0.5, x0_b + 4.5, xx_f) * np.clip((3.5 - dist_bot) / 2.5, 0.0, 1.0)
        ua_clean_a = ua_clean_a * (1.0 - 0.88 * near_bot_join * tube_a)

        out_a = ua_clean_a + tube_a * (1.0 - ua_clean_a)
        out_rgb = np.where(
            out_a[:, :, None] > 1e-4,
            (rgb_h * ua_clean_a[:, :, None] + tube_rgb * tube_a[:, :, None] * (1.0 - ua_clean_a[:, :, None]))
            / np.maximum(out_a[:, :, None], 1e-4),
            0.0,
        )

        arm_u = np.zeros_like(ua_rgba_all)
        arm_u[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        arm_u[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        arm_u[arm_u[:, :, 3] < 4] = 0
        if not is_left:
            arm_u = arm_u[:, ::-1, :].copy()

        save_rgba(arm_u, os.path.join(LAYERS_DIR, f"{pref}a_upper_arm_{side}.png"))
        print(f"  Saved upgraded {pref}a_upper_arm_{side}.png (pure C1 continuous top/bottom anime outlines + deep tuck)")

    # --- 1C. Rounded-Top Forearm Starry Bell Sleeves (gf_09b_forearm_sleeves_raw.jpg) ---
    raw_fa = np.array(
        Image.open(os.path.join(RAW_DIR, "gf_09b_forearm_sleeves_raw.jpg")).convert("RGB").resize((w, h), Image.LANCZOS)
    )
    # Align Left and Right forearm sleeves independently against gf_04_arms.png!
    fa_L_rgb, M_faL, cc_faL = align_roi_ecc(raw_fa, ref_arms, (290, 480, 500, 745), cv2.MOTION_AFFINE)
    fa_R_rgb, M_faR, cc_faR = align_roi_ecc(raw_fa, ref_arms, (652, 480, 862, 745), cv2.MOTION_AFFINE)
    print(f"  [Forearm L ECC] cc={cc_faL:.5f} | [Forearm R ECC] cc={cc_faR:.5f}")

    fa_combined_rgb = np.zeros_like(ref_arms)
    fa_combined_rgb[:, :576] = fa_L_rgb[:, :576]
    fa_combined_rgb[:, 576:] = fa_R_rgb[:, 576:]
    Image.fromarray(fa_combined_rgb).save(os.path.join(RAW_DIR, "gf_09b_forearm_sleeves.png"))

    fa_rgba_all = np.array(
        remove_gray_bg_to_rgba(
            Image.fromarray(fa_combined_rgb),
            tol_bg=18.0,
            remove_interior_holes=True,
            white_fabric_safe=True,
            edge_choke=0.14,
        )
    )
    save_rgba(fa_rgba_all, os.path.join(RAW_DIR, "gf_09b_forearm_sleeves_rgba.png"))

    for is_left in [True, False]:
        side = "L" if is_left else "R"
        pref = "09" if is_left else "10"
        fa = np.zeros_like(fa_rgba_all)
        x_side = (xx < 576) if is_left else (xx >= 576)
        fa[x_side] = fa_rgba_all[x_side]
        save_rgba(fa, os.path.join(LAYERS_DIR, f"{pref}b_forearm_{side}.png"))
        print(f"  Saved upgraded {pref}b_forearm_{side}.png (clean rounded elbow top, zero hand residue)")

    # --- Build 4-Pose Shoulder & Elbow Stress-Test QC Sheet! ---
    build_shoulder_qc_sheet()


def _warp_rotate_layer(rgba, pivot, deg):
    h, w = rgba.shape[:2]
    M = cv2.getRotationMatrix2D((float(pivot[0]), float(pivot[1])), float(-deg), 1.0)
    return cv2.warpAffine(rgba, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _alpha_over(dst_rgba, src_rgba):
    sa = src_rgba[:, :, 3:4].astype(np.float32) / 255.0
    da = dst_rgba[:, :, 3:4].astype(np.float32) / 255.0
    oa = sa + da * (1.0 - sa)
    out = np.zeros_like(dst_rgba, dtype=np.float32)
    out[:, :, :3] = (src_rgba[:, :, :3] * sa + dst_rgba[:, :, :3] * da * (1.0 - sa)) / np.maximum(oa, 1e-5)
    out[:, :, 3:4] = oa * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def build_shoulder_qc_sheet():
    torso = np.array(Image.open(os.path.join(LAYERS_DIR, "07_torso.png")).convert("RGBA"))
    uaL = np.array(Image.open(os.path.join(LAYERS_DIR, "09a_upper_arm_L.png")).convert("RGBA"))
    uaR = np.array(Image.open(os.path.join(LAYERS_DIR, "10a_upper_arm_R.png")).convert("RGBA"))
    faL = np.array(Image.open(os.path.join(LAYERS_DIR, "09b_forearm_L.png")).convert("RGBA"))
    faR = np.array(Image.open(os.path.join(LAYERS_DIR, "10b_forearm_R.png")).convert("RGBA"))
    haL = np.array(Image.open(os.path.join(LAYERS_DIR, "09c_hand_L.png")).convert("RGBA"))
    haR = np.array(Image.open(os.path.join(LAYERS_DIR, "10c_hand_R.png")).convert("RGBA"))

    # Test 4 poses: (label, shL, elL, shR, elR) — positive = raise outward/upward
    poses = [
        ("Rest (0 deg)", 0, 0, 0, 0),
        ("Wave (+62/+56)", 12, 20, 62, 56),
        ("Cheer (+95/+25)", 95, 25, 95, 25),
        ("Cheek (+12/+135)", 12, 135, 35, 65),
    ]
    shL_p, elL_p = (482, 373), (444, 520)
    shR_p, elR_p = (670, 373), (708, 520)

    panels = []
    for title, sL, eL, sR, eR in poses:
        bg = np.zeros((1536, 1152, 4), dtype=np.uint8)
        bg[:, :, :3] = [18, 22, 40]
        bg[:, :, 3] = 255

        # Rotate upper arms around shoulder pivots (L: +sL clockwise? wait: in screen coords, raising L outward = +sL CCW?
        # Left arm hangs down-left. Raising outward/upward = CLOCKWISE (+rad in screen Y-down)!
        # Right arm hangs down-right. Raising outward/upward = COUNTER-CLOCKWISE (-rad in screen Y-down)!
        angL1 = sL
        angR1 = -sR
        uaL_r = _warp_rotate_layer(uaL, shL_p, angL1)
        uaR_r = _warp_rotate_layer(uaR, shR_p, angR1)

        # Compute live elbow positions
        radL1 = math.radians(angL1)
        dxL, dyL = elL_p[0] - shL_p[0], elL_p[1] - shL_p[1]
        elL_live = (shL_p[0] + dxL * math.cos(radL1) - dyL * math.sin(radL1),
                    shL_p[1] + dxL * math.sin(radL1) + dyL * math.cos(radL1))

        radR1 = math.radians(angR1)
        dxR, dyR = elR_p[0] - shR_p[0], elR_p[1] - shR_p[1]
        elR_live = (shR_p[0] + dxR * math.cos(radR1) - dyR * math.sin(radR1),
                    shR_p[1] + dxR * math.sin(radR1) + dyR * math.cos(radR1))

        # Translate forearm+hand to live elbow and rotate by ang1 + ang2
        def xform_fa(layer, orig_el, live_el, total_deg):
            h_, w_ = layer.shape[:2]
            rad = math.radians(total_deg)
            c, s = math.cos(rad), math.sin(rad)
            # p' = R*(p - orig_el) + live_el
            tx = live_el[0] - (c * orig_el[0] - s * orig_el[1])
            ty = live_el[1] - (s * orig_el[0] + c * orig_el[1])
            M = np.array([[c, -s, tx], [s, c, ty]], dtype=np.float32)
            return cv2.warpAffine(layer, M, (w_, h_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

        faL_r = xform_fa(faL, elL_p, elL_live, sL + eL)
        haL_r = xform_fa(haL, elL_p, elL_live, sL + eL)
        faR_r = xform_fa(faR, elR_p, elR_live, -(sR + eR))
        haR_r = xform_fa(haR, elR_p, elR_live, -(sR + eR))

        comp = bg
        comp = _alpha_over(comp, uaL_r)
        comp = _alpha_over(comp, uaR_r)
        comp = _alpha_over(comp, torso)
        comp = _alpha_over(comp, haL_r)
        comp = _alpha_over(comp, faL_r)
        comp = _alpha_over(comp, haR_r)
        comp = _alpha_over(comp, faR_r)

        # Crop upper body & arms area (y=230..850, x=140..1012)
        crop = comp[230:850, 140:1012, :3].copy()
        cv2.putText(crop, title, (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 230, 255), 2, cv2.LINE_AA)
        panels.append(crop)

    # 2x2 grid
    top_row = np.hstack([panels[0], panels[1]])
    bot_row = np.hstack([panels[2], panels[3]])
    grid = np.vstack([top_row, bot_row])
    Image.fromarray(grid).save(os.path.join(SCRATCH_DIR, "shoulder_elbow_qc_v3.png"))
    print("  Saved QC sheet: scratch/shoulder_elbow_qc_v3.png")


# ==============================================================================
# PART 2: 3x3 Hand Gesture Sprite Sheet Extraction & Wrist Normalization
# ==============================================================================
def extend_wrist_down(rgba, extra_px=26):
    """Extend bottom bare wrist stub smoothly downward FROM inside the wrist cross-section (zero slit!)."""
    h, w = rgba.shape[:2]
    out = rgba.copy()
    ys, xs = np.where(out[:, :, 3] > 140)
    if len(ys) == 0:
        return out
    y_bot = int(ys.max())
    # Sample clean horizontal cross-section 8px above the bottom curve (guaranteed flat & solid!)
    y_sample = max(0, y_bot - 8)
    row_x = np.where(out[y_sample, :, 3] > 160)[0]
    if len(row_x) < 6:
        return out
    x_min, x_max = int(row_x.min()), int(row_x.max())
    cx = 0.5 * (x_min + x_max)
    half_w = 0.5 * (x_max - x_min)
    sample_row = out[y_sample, x_min:x_max + 1].astype(np.float32)

    total_span = (y_bot - y_sample) + extra_px
    for dy in range(1, total_span + 1):
        ty = y_sample + dy
        if ty >= h:
            break
        # Start tapering & fading only below y_bot
        ext_t = max(0.0, float(ty - y_bot) / float(max(extra_px, 1)))
        taper = 1.0 - 0.12 * ext_t
        fade = 1.0 if ext_t < 0.65 else (1.0 - ext_t) / 0.35
        new_hw = max(3.0, half_w * taper)
        nx0 = int(round(cx - new_hw))
        nx1 = int(round(cx + new_hw))
        if nx1 <= nx0:
            continue
        src_u = np.linspace(0, len(sample_row) - 1, nx1 - nx0 + 1)
        idx0 = np.floor(src_u).astype(np.int32)
        idx1 = np.minimum(idx0 + 1, len(sample_row) - 1)
        frac = (src_u - idx0)[:, None]
        interp = sample_row[idx0] * (1.0 - frac) + sample_row[idx1] * frac
        for k, tx in enumerate(range(nx0, nx1 + 1)):
            if 0 <= tx < w:
                na = int(round(interp[k, 3] * fade))
                # Alpha-under composite: original wrist pixels stay on top, extension fills curved edges & below!
                oa = out[ty, tx, 3]
                if oa < 250 and na > 0:
                    w_orig = oa / 255.0
                    w_ext = (na / 255.0) * (1.0 - w_orig)
                    tot = w_orig + w_ext
                    if tot > 1e-4:
                        out[ty, tx, :3] = np.clip(
                            (out[ty, tx, :3].astype(np.float32) * w_orig + interp[k, :3] * w_ext) / tot,
                            0, 255
                        ).astype(np.uint8)
                        out[ty, tx, 3] = int(round(min(255.0, tot * 255.0)))
    return out


def build_hand_sprites_3x3():
    print("\n=== PART 2: Slicing & Normalizing 3x3 Hand Gesture Sprites ===")
    raw_im = Image.open(os.path.join(RAW_DIR, "gf_10_hand_sprites_3x3_raw.jpg")).convert("RGB")
    rgba_sheet = np.array(
        remove_gray_bg_to_rgba(
            raw_im,
            tol_bg=18.0,
            remove_interior_holes=True,
            hole_min_area=8,
            white_fabric_safe=False,
            edge_choke=0.12,
        )
    )
    H, W = rgba_sheet.shape[:2]  # 1024 x 1024
    cell_h, cell_w = H // 3, W // 3

    grid_specs = [
        # (row, col, id, label, icon, extra_rot_deg, scale_adj)
        # extra_rot_deg: positive = rotate CCW in PIL/CV, negative = rotate CW
        (0, 0, "open",     "张开挥手", "🖐️",   0.0, 1.00),
        (0, 1, "peace",    "剪刀比耶", "✌️",   0.0, 1.00),
        (0, 2, "point",    "食指点脸", "☝️",   0.0, 1.00),
        (1, 0, "catpaw",   "猫爪萌拳", "🐾",   0.0, 0.96),
        (1, 1, "fist",     "可爱握拳", "✊",   0.0, 0.96),
        (1, 2, "thumbsup", "竖指点赞", "👍",  32.0, 1.00),  # straightens angled wrist cleanly!
        (2, 0, "ok",       "OK 手势",  "👌",   0.0, 1.00),
        (2, 1, "three",    "竖起三指", "3️⃣",  0.0, 1.00),
        (2, 2, "heart",    "单手比心", "🫰",   0.0, 0.98),
    ]

    # Measure reference wrist width across the clean straight cells (open, peace, point, three)
    wrist_widths = []
    cell_crops = {}
    for r, c, sid, label, icon, rot_deg, sc_adj in grid_specs:
        y0, y1 = r * cell_h, (r + 1) * cell_h
        x0, x1 = c * cell_w, (c + 1) * cell_w
        cell = rgba_sheet[y0:y1, x0:x1].copy()

        # Keep largest connected component (removes any edge speck)
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats((cell[:, :, 3] > 20).astype(np.uint8), connectivity=8)
        if n_cc > 1:
            best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            cell[lbl != best] = 0

        # If thumbsup has tilted wrist, rotate around its centroid first so wrist faces straight down!
        if abs(rot_deg) > 0.1:
            ch, cw = cell.shape[:2]
            # Pad canvas before rotation so nothing clips
            pad = 80
            padded = np.zeros((ch + 2 * pad, cw + 2 * pad, 4), dtype=np.uint8)
            padded[pad:pad + ch, pad:pad + cw] = cell
            M = cv2.getRotationMatrix2D((padded.shape[1] * 0.5, padded.shape[0] * 0.5), rot_deg, 1.0)
            cell = cv2.warpAffine(padded, M, (padded.shape[1], padded.shape[0]), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            # Trim bottom diagonal slice of thumbsup wrist horizontally cleanly so bottom is flat like others
            ys_t, xs_t = np.where(cell[:, :, 3] > 140)
            # Find narrowest wrist band near bottom 22% of hand
            y_lo = int(ys_t.min() + (ys_t.max() - ys_t.min()) * 0.78)
            best_w = 9999
            best_y = int(ys_t.max()) - 8
            for yy_i in range(y_lo, int(ys_t.max()) - 4):
                rx = np.where(cell[yy_i, :, 3] > 140)[0]
                if len(rx) > 20:
                    span = int(rx.max() - rx.min())
                    if span < best_w:
                        best_w = span
                        best_y = yy_i
            # Cut cleanly horizontally right at the flat wrist band (zero diagonal corner!)
            cell[best_y + 2:, :, :] = 0

        ys, xs = np.where(cell[:, :, 3] > 140)
        y_bot = int(ys.max())
        # Measure wrist span ~8px above bottom edge
        y_w = max(int(ys.min()), y_bot - 8)
        rx = np.where(cell[y_w, :, 3] > 140)[0]
        ww = float(rx.max() - rx.min()) if len(rx) > 4 else 60.0
        wx = float(0.5 * (rx.min() + rx.max())) if len(rx) > 4 else float(xs.mean())
        cell_crops[sid] = (cell, wx, float(y_bot - 4), ww)
        if sid in ("open", "peace", "point", "three"):
            wrist_widths.append(ww)
        print(f"  Cell {sid:9s}: bbox_h={ys.max()-ys.min():3d} wrist_center=({wx:.1f},{y_bot-4:.1f}) wrist_w={ww:.1f}")

    ref_wrist_w = float(np.median(wrist_widths))  # ~64 px in 1024x1024 sheet
    # Canonical 256x256 sprite output: target wrist width = 54 px (renders at 0.50x => 27px wrist in master 1152x1536!)
    OUT_SIZE = 256
    PIVOT_X, PIVOT_Y = 128.0, 212.0
    TARGET_WRIST_W = 54.0

    sprites_meta = {}
    qc_tiles = []

    for r, c, sid, label, icon, rot_deg, sc_adj in grid_specs:
        cell, wx, wy, ww = cell_crops[sid]
        # Scale by unified sheet scale (using ref_wrist_w so finger/palm proportions across gestures stay 100% consistent!)
        scale = (TARGET_WRIST_W / ref_wrist_w) * sc_adj
        # Warp cell so (wx, wy) lands exactly on (PIVOT_X, PIVOT_Y)
        M = np.array([
            [scale, 0.0, PIVOT_X - wx * scale],
            [0.0, scale, PIVOT_Y - wy * scale],
        ], dtype=np.float32)
        norm = cv2.warpAffine(
            cell, M, (OUT_SIZE, OUT_SIZE),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        # Clean stray low-alpha ringing from Lanczos
        norm[:, :, 3] = np.where(norm[:, :, 3] < 8, 0, norm[:, :, 3])
        # Extend bare wrist stub ~26px smoothly downward so wrist stays 100% tucked behind cuff even at +-45 deg!
        norm = extend_wrist_down(norm, extra_px=26)

        out_path = os.path.join(SPRITES_DIR, f"{sid}.png")
        save_rgba(norm, out_path)
        sprites_meta[sid] = {
            "id": sid,
            "label": label,
            "icon": icon,
            "file": f"../assets/hands/sprites/{sid}.png",
            "width": OUT_SIZE,
            "height": OUT_SIZE,
            "pivot": {"x": PIVOT_X, "y": PIVOT_Y},
            "masterScale": 0.54,  # 256 * 0.54 = ~138px span, ~105px wrist-to-tip matching original Hakimi hand!
        }

        # Build dark-bg QC tile with red crosshair at wrist pivot
        tile = np.zeros((OUT_SIZE, OUT_SIZE, 4), dtype=np.uint8)
        tile[:, :, :3] = [20, 24, 44]
        tile[:, :, 3] = 255
        tile = _alpha_over(tile, norm)[:, :, :3].copy()
        cv2.drawMarker(tile, (int(PIVOT_X), int(PIVOT_Y)), (255, 80, 120), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(tile, sid, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 235, 255), 2, cv2.LINE_AA)
        qc_tiles.append(tile)

    qc_grid = np.vstack([
        np.hstack(qc_tiles[0:3]),
        np.hstack(qc_tiles[3:6]),
        np.hstack(qc_tiles[6:9]),
    ])
    Image.fromarray(qc_grid).save(os.path.join(SCRATCH_DIR, "hand_sprites_3x3_qc.png"))
    print("  Saved 9 normalized sprites + scratch/hand_sprites_3x3_qc.png")
    return sprites_meta


# ==============================================================================
# PART 3: Dual-Side Flat Open 5-Finger Hand Splitting (Palm & Back)
# ==============================================================================
def split_single_5finger_hand(hand_rgba, side_name, is_palm):
    """
    Precision-splits a wide-spread orthographic 5-finger hand (palm or back) into 6 overlapping RGBA parts
    on a canonical 384x384 canvas (wrist pivot at (192, 338)):
      - base.png  (wrist + palm/back with smoothly rounded knuckle ridge — ZERO hole when fingers curl!)
      - thumb.png, index.png, middle.png, ring.png, pinky.png (each with smooth rounded MCP overlap cap!)
    Returns metadata dict with exact wrist & 5 MCP pivots + finger vectors + QC image.
    """
    # Normalize onto canonical 384x384 canvas first!
    CANVAS = 384
    WR_X, WR_Y = 192.0, 336.0

    # Keep main connected component
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats((hand_rgba[:, :, 3] > 20).astype(np.uint8), connectivity=8)
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    hand_rgba = hand_rgba.copy()
    hand_rgba[lbl != best] = 0

    ys, xs = np.where(hand_rgba[:, :, 3] > 140)
    y_min, y_max = int(ys.min()), int(ys.max())
    hand_h = float(y_max - y_min)
    # Wrist center near bottom
    y_wr = y_max - 12
    rx = np.where(hand_rgba[y_wr, :, 3] > 140)[0]
    wx_src = float(0.5 * (rx.min() + rx.max()))
    wy_src = float(y_max - 6)

    # Scale so total hand height (wrist to middle fingertip) = 296 px on 384x384 canvas
    # (wrist width ~78px; at masterScale=0.365 -> 296*0.365 = 108px hand length, 78*0.365 = 28.5px wrist width!)
    target_h = 296.0
    sc = target_h / hand_h
    M = np.array([
        [sc, 0.0, WR_X - wx_src * sc],
        [0.0, sc, WR_Y - wy_src * sc],
    ], dtype=np.float32)
    norm = cv2.warpAffine(
        hand_rgba, M, (CANVAS, CANVAS),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    norm[:, :, 3] = np.where(norm[:, :, 3] < 8, 0, norm[:, :, 3])
    norm = extend_wrist_down(norm, extra_px=34)

    mask = norm[:, :, 3] > 80
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]

    # --- Detect the 5 fingertip peaks & 4 inter-finger web valleys automatically! ---
    # Compute upper silhouette y_top(x) for every column x where mask has pixels,
    # AND find the 4 vertical gaps (columns with transparent bg between fingers at y ~ 120..220)
    # Wait: even cleaner — find exact distance-transform palm center (max inscribed circle in lower palm!)
    dist_in = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    # Palm center is max of dist_in in y=[170..295]
    palm_roi = dist_in.copy()
    palm_roi[:165, :] = 0
    palm_roi[295:, :] = 0
    py_c, px_c = np.unravel_index(np.argmax(palm_roi), palm_roi.shape)
    palm_r = float(dist_in[py_c, px_c])
    print(f"  [{side_name}] palm_center=({px_c},{py_c}) palm_r={palm_r:.1f}")

    # Trace radial boundary around palm center or directly scan exterior contour!
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    # Compute distance from palm center (px_c, py_c) along contour (smoothed)
    dx_c = cnt[:, 0] - px_c
    dy_c = cnt[:, 1] - py_c
    rad_c = np.hypot(dx_c, dy_c)
    # Smooth circularly with Gaussian window
    rad_smooth = cv2.GaussianBlur(np.concatenate([rad_c[-25:], rad_c, rad_c[:25]]).reshape(-1, 1), (1, 15), 3.0).ravel()[25:-25]
    # Keep only upper-hand contour points (y < py_c + 35) to ignore wrist bottom
    n_pts = len(cnt)

    # Find local maxima (5 fingertips) and local minima (4 finger webs) on upper contour!
    peaks = []
    valleys = []
    win = 16
    for i in range(n_pts):
        if cnt[i, 1] > py_c + 25:
            continue
        idxs = [(i + k) % n_pts for k in range(-win, win + 1)]
        vals = rad_smooth[idxs]
        if rad_smooth[i] == vals.max() and rad_smooth[i] > palm_r * 1.45:
            if not peaks or min(abs(i - p) for p in peaks) > 25:
                peaks.append(i)
        if rad_smooth[i] == vals.min() and rad_smooth[i] < palm_r * 1.38 and cnt[i, 1] < py_c + 5:
            if not valleys or min(abs(i - v) for v in valleys) > 15:
                valleys.append(i)

    # Sort peaks from LEFT to RIGHT by x coordinate
    peak_pts = sorted([cnt[i] for i in peaks], key=lambda p: p[0])
    # Deduplicate any accidental extra peaks (keep 5 highest-distance or best spaced)
    if len(peak_pts) > 5:
        peak_pts = sorted(peak_pts, key=lambda p: -np.hypot(p[0] - px_c, p[1] - py_c))[:5]
        peak_pts = sorted(peak_pts, key=lambda p: p[0])

    # Find exact 4 inter-finger web valleys by tracing the CONTOUR segment strictly BETWEEN consecutive fingertips!
    # Map each sorted fingertip back to its exact index on the closed contour `cnt`!
    peak_cnt_idx = []
    for p in peak_pts:
        d = np.hypot(cnt[:, 0] - p[0], cnt[:, 1] - p[1])
        peak_cnt_idx.append(int(np.argmin(d)))

    # Walk the shorter arc along `cnt` between consecutive fingertips peak_cnt_idx[k] and peak_cnt_idx[k+1]
    # and find the contour point with MAXIMUM y (the exact bottom of the U-shaped web valley!)
    web_pts = []
    for k in range(4):
        i0, i1 = peak_cnt_idx[k], peak_cnt_idx[k + 1]
        # Forward arc and backward arc indices
        fwd = [(i0 + s) % n_pts for s in range((i1 - i0) % n_pts + 1)]
        bwd = [(i0 - s) % n_pts for s in range((i0 - i1) % n_pts + 1)]
        arc = fwd if len(fwd) < len(bwd) else bwd
        arc_pts = cnt[arc]
        # Exact bottom of the U-valley between finger k and finger k+1 is max y along this contour arc!
        web_pts.append(arc_pts[int(np.argmax(arc_pts[:, 1]))])

    assert len(peak_pts) == 5 and len(web_pts) == 4, f"Expected 5 peaks & 4 webs for {side_name}, got {len(peak_pts)}, {len(web_pts)}"
    print(f"  [{side_name}] tips={[tuple(np.round(p,1)) for p in peak_pts]}")
    print(f"  [{side_name}] webs={[tuple(np.round(w_,1)) for w_ in web_pts]}")

    names_lr = ["thumb", "index", "middle", "ring", "pinky"] if is_palm else ["pinky", "ring", "middle", "index", "thumb"]

    def find_outer_edge(target_y, side_dir):
        row = np.where(mask[int(np.clip(round(target_y), 0, CANVAS - 1)), :])[0]
        if len(row) == 0:
            return np.array([px_c + side_dir * 60.0, target_y], dtype=np.float32)
        return np.array([float(row.min() if side_dir < 0 else row.max()), float(target_y)], dtype=np.float32)

    # Measure canonical middle-finger width from adjacent webs (exact ~32px on 384x384 canvas!)
    mid_finger_w = float(abs(web_pts[2][0] - web_pts[1][0]))

    # Build anatomical MCP knuckle cut segments (pL -> pR) cleanly right at the finger webs!
    base_segments = []
    for i in range(5):
        fname = names_lr[i]
        tip = peak_pts[i]
        if fname == "thumb":
            # Thumb web is web_pts[0] (palm) or web_pts[3] (back)
            w_th = web_pts[0] if is_palm else web_pts[3]
            out_dir = -1 if is_palm else +1
            # Anatomical MCP base of thumb: diagonally from thumb web out to the outer border ~22px lower
            outer_pt = find_outer_edge(w_th[1] + 22.0, out_dir)
            if is_palm:
                pL, pR = outer_pt, w_th + np.array([-2.0, 2.0])
            else:
                pL, pR = w_th + np.array([2.0, 2.0]), outer_pt
        elif fname == "pinky":
            w_pk = web_pts[3] if is_palm else web_pts[0]
            out_dir = +1 if is_palm else -1
            outer_pt = find_outer_edge(w_pk[1] + 10.0, out_dir)
            if is_palm:
                pL, pR = w_pk + np.array([0.0, 5.0]), outer_pt
            else:
                pL, pR = outer_pt, w_pk + np.array([0.0, 5.0])
        elif fname == "index":
            # Step 1.05 * mid_finger_w outward from the middle-index web so we NEVER jump across to the thumb tip!
            w_mid = web_pts[1] if is_palm else web_pts[2]
            out_dir = -1 if is_palm else +1
            outer_pt = np.array([w_mid[0] + out_dir * mid_finger_w * 1.06, w_mid[1] + 9.0], dtype=np.float32)
            if is_palm:
                pL, pR = outer_pt, w_mid + np.array([0.0, 5.0])
            else:
                pL, pR = w_mid + np.array([0.0, 5.0]), outer_pt
        else:
            # Middle & Ring fingers: exact web-to-web horizontal/tilted knuckle cut 5px below adjacent webs!
            wL = web_pts[i - 1]
            wR = web_pts[i]
            pL = wL + np.array([0.0, 5.0], dtype=np.float32)
            pR = wR + np.array([0.0, 5.0], dtype=np.float32)

        pivot = 0.5 * (pL + pR)
        v = tip - pivot
        length = float(np.hypot(v[0], v[1]))
        unit = v / max(length, 1e-4)
        half_w = 0.5 * float(np.hypot(pR[0] - pL[0], pR[1] - pL[1]))
        base_segments.append({
            "idx": i,
            "name": fname,
            "tip": tip,
            "pL": pL,
            "pR": pR,
            "pivot": pivot,
            "unit": unit,
            "length": length,
            "half_w": half_w,
        })

    # Sample clean warm peach palm/knuckle interior skin color for seamless overlap caps
    inner_palm_mask = dist_in > (palm_r * 0.45)
    palm_skin_rgb = np.median(norm[inner_palm_mask, :3], axis=0).astype(np.float32)

    finger_masks = {f["name"]: np.zeros((CANVAS, CANVAS), dtype=bool) for f in base_segments}
    all_fingers_mask = np.zeros((CANVAS, CANVAS), dtype=bool)

    def dist_to_seg(px_grid, py_grid, a, b):
        ab = b - a
        ab2 = float(ab[0] * ab[0] + ab[1] * ab[1]) + 1e-6
        t = np.clip(((px_grid - a[0]) * ab[0] + (py_grid - a[1]) * ab[1]) / ab2, 0.0, 1.0)
        cx_ = a[0] + t * ab[0]
        cy_ = a[1] + t * ab[1]
        return np.hypot(px_grid - cx_, py_grid - cy_)

    above_base = {}
    seg_dists = {}
    for f in base_segments:
        a, b, tip = f["pL"], f["pR"], f["tip"]
        side_tip = (b[0] - a[0]) * (tip[1] - a[1]) - (b[1] - a[1]) * (tip[0] - a[0])
        sgn = 1.0 if side_tip >= 0 else -1.0
        cross = ((b[0] - a[0]) * (yy - a[1]) - (b[1] - a[1]) * (xx - a[0])) * sgn
        proj = (xx - f["pivot"][0]) * f["unit"][0] + (yy - f["pivot"][1]) * f["unit"][1]
        d_seg = dist_to_seg(xx, yy, f["pivot"], f["tip"])
        seg_dists[f["name"]] = d_seg
        above_base[f["name"]] = (cross >= -1.0) & (proj >= -4.0) & (d_seg <= f["half_w"] * 1.65)

    best_dist = np.full((CANVAS, CANVAS), 1e9, dtype=np.float32)
    best_idx = np.full((CANVAS, CANVAS), -1, dtype=np.int32)
    for k, f in enumerate(base_segments):
        cand = above_base[f["name"]] & (seg_dists[f["name"]] < best_dist)
        best_dist = np.where(cand, seg_dists[f["name"]], best_dist)
        best_idx = np.where(cand, k, best_idx)

    out_dir = RIG5_PALM_DIR if is_palm else RIG5_BACK_DIR
    # Eroded interior silhouette of the original hand so overlap caps NEVER bulge outside the dark outer outline!
    k5_sil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner_hand_sil = cv2.erode((norm[:, :, 3] > 60).astype(np.uint8), k5_sil, iterations=1) > 0
    fingers_meta = {}

    for k, f in enumerate(base_segments):
        fname = f["name"]
        fmask = (best_idx == k) & (norm[:, :, 3] > 6)
        n_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(fmask.astype(np.uint8), connectivity=8)
        if n_f > 1:
            bf = 1 + int(np.argmax(st_f[1:, cv2.CC_STAT_AREA]))
            fmask = (lbl_f == bf)
        finger_masks[fname] = fmask
        all_fingers_mask |= fmask

        f_img = np.zeros_like(norm)
        f_img[fmask] = norm[fmask]

        piv = f["pivot"]
        u = f["unit"]
        proj = (xx - piv[0]) * u[0] + (yy - piv[1]) * u[1]
        perp = -(xx - piv[0]) * u[1] + (yy - piv[1]) * u[0]
        base_skin_zone = fmask & (proj >= 4.0) & (proj <= 22.0) & (np.abs(perp) <= f["half_w"] * 0.65)
        f_col = np.median(norm[base_skin_zone, :3], axis=0).astype(np.float32) if np.any(base_skin_zone) else palm_skin_rgb

        # Smooth knuckle overlap pad clipped STRICTLY inside inner_hand_sil (ZERO bulge outside outer silhouette!)
        r_perp = max(5.0, f["half_w"] * 0.72)
        r_along = max(7.0, f["half_w"] * 0.75)
        cap_ell = (perp / r_perp) ** 2 + ((proj + 2.0) / r_along) ** 2
        cap_a = np.clip((1.0 - cap_ell) / 0.30, 0.0, 1.0) * 255.0
        cap_a *= np.clip((proj + r_along) / (r_along * 0.70), 0.0, 1.0)
        cap_a = np.where(inner_hand_sil, cap_a, 0.0)

        orig_a = f_img[:, :, 3].astype(np.float32) / 255.0
        cut_fade = np.clip((proj + 2.0) / 5.0, 0.0, 1.0)
        orig_a_soft = np.where(proj < 3.0, orig_a * cut_fade, orig_a)
        cap_w = cap_a / 255.0
        out_a = orig_a_soft + cap_w * (1.0 - orig_a_soft)
        out_rgb = np.where(
            out_a[:, :, None] > 1e-4,
            (f_img[:, :, :3].astype(np.float32) * orig_a_soft[:, :, None]
             + f_col[None, None, :] * cap_w[:, :, None] * (1.0 - orig_a_soft[:, :, None]))
            / np.maximum(out_a[:, :, None], 1e-4),
            0.0,
        )
        f_img[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
        f_img[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)
        f_img[f_img[:, :, 3] < 4] = 0
        save_rgba(f_img, os.path.join(out_dir, f"{fname}.png"))

        fingers_meta[fname] = {
            "file": f"../assets/hands/rig5/{side_name}/{fname}.png",
            "pivot": {"x": round(float(piv[0]), 2), "y": round(float(piv[1]), 2)},
            "tip": {"x": round(float(f["tip"][0]), 2), "y": round(float(f["tip"][1]), 2)},
            "dir": {"x": round(float(u[0]), 4), "y": round(float(u[1]), 4)},
            "length": round(float(f["length"]), 2),
            "halfWidth": round(float(f["half_w"]), 2),
        }

    # --- Build Palm / Back Base (everything NOT in fingers + knuckle mounds clipped strictly inside original hand!) ---
    base_mask = (norm[:, :, 3] > 6) & (~all_fingers_mask)
    base_img = np.zeros_like(norm)
    base_img[base_mask] = norm[base_mask]

    for f in base_segments:
        piv = f["pivot"]
        u = f["unit"]
        proj = (xx - piv[0]) * u[0] + (yy - piv[1]) * u[1]
        perp = -(xx - piv[0]) * u[1] + (yy - piv[1]) * u[0]
        rx_m = f["half_w"] * 0.80
        ry_m = f["half_w"] * 0.55
        m_ell = (perp / rx_m) ** 2 + ((proj + 1.0) / ry_m) ** 2
        m_a = np.clip((1.0 - m_ell) / 0.25, 0.0, 1.0)
        # Clip strictly inside original hand silhouette so zero blob ever pokes outside thumb/pinky edge!
        m_a = np.where(inner_hand_sil, m_a, 0.0)
        m_col = palm_skin_rgb * (0.97 if is_palm else 0.99)
        cur_a = base_img[:, :, 3].astype(np.float32) / 255.0
        new_a = cur_a + m_a * (1.0 - cur_a)
        new_rgb = np.where(
            new_a[:, :, None] > 1e-4,
            (base_img[:, :, :3].astype(np.float32) * cur_a[:, :, None]
             + m_col[None, None, :] * m_a[:, :, None] * (1.0 - cur_a[:, :, None]))
            / np.maximum(new_a[:, :, None], 1e-4),
            0.0,
        )
        base_img[:, :, :3] = np.clip(new_rgb, 0, 255).astype(np.uint8)
        base_img[:, :, 3] = np.clip(new_a * 255.0, 0, 255).astype(np.uint8)

    save_rgba(base_img, os.path.join(out_dir, "base.png"))

    # --- Build Visual QC Panel (left: color-coded split + pivots; right: reassembled hand + curled test!) ---
    qc_l = np.zeros((CANVAS, CANVAS, 4), dtype=np.uint8)
    qc_l[:, :, :3] = [18, 22, 40]
    qc_l[:, :, 3] = 255
    qc_l = _alpha_over(qc_l, base_img)
    # Reassemble exploded outward by 12px along each finger axis so we see clean cuts + caps!
    for f in base_segments:
        f_rgba = np.array(Image.open(os.path.join(out_dir, f"{f['name']}.png")).convert("RGBA"))
        shift_x = f["unit"][0] * 14.0
        shift_y = f["unit"][1] * 14.0
        M_sh = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
        f_sh = cv2.warpAffine(f_rgba, M_sh, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        qc_l = _alpha_over(qc_l, f_sh)

    qc_l_rgb = qc_l[:, :, :3].copy()
    cv2.drawMarker(qc_l_rgb, (int(WR_X), int(WR_Y)), (255, 80, 120), cv2.MARKER_CROSS, 18, 2)
    for f in base_segments:
        px_, py_ = int(round(f["pivot"][0])), int(round(f["pivot"][1]))
        tx_, ty_ = int(round(f["tip"][0])), int(round(f["tip"][1]))
        cv2.circle(qc_l_rgb, (px_, py_), 5, (80, 255, 190), -1)
        cv2.line(qc_l_rgb, (px_, py_), (tx_, ty_), (120, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(qc_l_rgb, f"{side_name.upper()} exploded + pivots", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 240, 255), 2, cv2.LINE_AA)

    return {
        "base": f"../assets/hands/rig5/{side_name}/base.png",
        "width": CANVAS,
        "height": CANVAS,
        "wrist": {"x": WR_X, "y": WR_Y},
        "masterScale": 0.375,
        "fingers": fingers_meta,
    }, qc_l_rgb


def build_dual_5finger_rigs():
    print("\n=== PART 3: Splitting Dual-Side 5-Finger Hand Rigs (Palm & Back) ===")
    raw_im = Image.open(os.path.join(RAW_DIR, "gf_11_hand_5finger_dual_raw.jpg")).convert("RGB")
    rgba_dual = np.array(
        remove_gray_bg_to_rgba(
            raw_im,
            tol_bg=18.0,
            remove_interior_holes=True,
            hole_min_area=8,
            white_fabric_safe=False,
            edge_choke=0.12,
        )
    )
    H, W = rgba_dual.shape[:2]  # 864 x 1152
    mid_x = W // 2
    palm_crop = rgba_dual[:, :mid_x].copy()
    back_crop = rgba_dual[:, mid_x:].copy()

    palm_meta, qc_palm = split_single_5finger_hand(palm_crop, "palm", is_palm=True)
    back_meta, qc_back = split_single_5finger_hand(back_crop, "back", is_palm=False)

    qc = np.hstack([qc_palm, qc_back])
    Image.fromarray(qc).save(os.path.join(SCRATCH_DIR, "hand_5finger_split_qc.png"))
    print("  Saved dual 5-finger split rigs + scratch/hand_5finger_split_qc.png")
    return {"palm": palm_meta, "back": back_meta}


def update_layers_meta():
    meta_path = os.path.join(ROOT, "assets", "layers_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    # Clean any accidental top-level layer keys and update meta["layers"][key] properly
    for fname in ["07_torso.png", "09a_upper_arm_L.png", "10a_upper_arm_R.png", "09b_forearm_L.png", "10b_forearm_R.png"]:
        key = fname.replace(".png", "")
        meta.pop(key, None)
        p = os.path.join(LAYERS_DIR, fname)
        arr = np.array(Image.open(p).convert("RGBA"))
        ys, xs = np.where(arr[:, :, 3] > 8)
        if len(xs) > 0:
            meta["layers"][key] = {
                "file": fname,
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("Updated assets/layers_meta.json cleanly under meta['layers']")


if __name__ == "__main__":
    rebuild_seamless_torso_and_arms()
    sprites_meta = build_hand_sprites_3x3()
    rig5_meta = build_dual_5finger_rigs()
    hands_meta = {
        "sprites": sprites_meta,
        "rig5": rig5_meta,
    }
    with open(os.path.join(HANDS_DIR, "hands_meta.json"), "w", encoding="utf-8") as f:
        json.dump(hands_meta, f, indent=2, ensure_ascii=False)
    update_layers_meta()
    print("\nALL STAGE 3.6 ASSETS BUILT SUCCESSFULLY!")
