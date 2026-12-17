"""
Rebuild all 34 Live2D RGBA layers directly from assets/raw/gf_*.png with:
1. Studio-grade Color-Line Alpha Matting + Interior Gray-Pocket Hunter +
   Inward Foreground Color-Pull (eliminating gray halos, sawtooth fringes,
   and trapped opaque gray holes on dark starry & green-screen backgrounds).
2. Cleanly rounded anatomical shoulder sockets on 07_torso so arms can raise
   up to 120 deg with zero leftover hanging upper-arm stump.
3. 3-segment articulated arms per side (Upper Arm -> Hand -> Forearm/Bell Sleeve)
   with hidden overlap extensions at shoulder, elbow, and wrist joints.
4. Full re-extraction of facial layers + updated assets/layers_meta.json +
   2x dark-navy & green-screen visual QC contact sheets.
"""

import os
import json
import tempfile
import numpy as np
import cv2
from PIL import Image

import layer_utils as lu
import build_all_layers as bal

ROOT = lu.ROOT
RAW = os.path.join(ROOT, "assets", "raw")
LAYERS = os.path.join(ROOT, "assets", "layers")
PREVIEW = os.path.join(ROOT, "assets", "preview")
SCRATCH = os.path.join(tempfile.gettempdir(), "hakimi_live2d_scratch")
os.makedirs(LAYERS, exist_ok=True)
os.makedirs(PREVIEW, exist_ok=True)
os.makedirs(SCRATCH, exist_ok=True)


def save_rgba(arr, name):
    p = os.path.join(LAYERS, name)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA").save(p)
    return p


def load_raw_rgb(name):
    return Image.open(os.path.join(RAW, name)).convert("RGB")


def rematte_all_raw_passes():
    """Re-matte all raw RGB passes with our upgraded color-line + interior-pocket engine."""
    specs = [
        # (raw_rgb_file, out_rgba_file, white_fabric_safe, edge_choke)
        ("gf_01_hair_back.png",      "gf_01_hair_back_rgba.png",      False, 0.21),
        ("gf_02_tail_coattails.png", "gf_02_tail_coattails_rgba.png", False, 0.21),
        ("gf_03_body.png",           "gf_03_body_rgba.png",           True,  0.20),
        ("gf_04_arms.png",           "gf_04_arms_rgba.png",           True,  0.20),
        ("gf_05_face_clean.png",     "gf_05_face_clean_rgba.png",     False, 0.16),
        ("gf_06a_front_hair.png",    "gf_06a_front_hair_rgba.png",    False, 0.21),
        ("gf_06b_ears.png",          "gf_06b_ears_rgba.png",          False, 0.21),
    ]
    results = {}
    for src, dst, white_safe, choke in specs:
        pil_rgb = load_raw_rgb(src)
        rgba = lu.remove_gray_bg_to_rgba(
            pil_rgb,
            tol_bg=18.5,
            remove_interior_holes=True,
            hole_min_area=5,
            white_fabric_safe=white_safe,
            edge_choke=choke,
        )
        rgba.save(os.path.join(RAW, dst))
        results[dst] = np.array(rgba)
        print(f"Re-matted {src} -> {dst}")
    return results


def build_hair_back_and_tail_coattails(raw_rgba):
    """Save 02_hair_back, 01_tail, 03_coat_tail_L, 04_coat_tail_R."""
    # 02_hair_back
    hb = raw_rgba["gf_01_hair_back_rgba.png"].copy()
    save_rgba(hb, "02_hair_back.png")

    # 01_tail, 03_coat_tail_L, 04_coat_tail_R via exact connected components (0 dilation!)
    tc = raw_rgba["gf_02_tail_coattails_rgba.png"].copy()
    h, w, _ = tc.shape
    bin_m = (tc[:, :, 3] > 20).astype(np.uint8)
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(bin_m, connectivity=8)

    tail = np.zeros_like(tc)
    coat_l = np.zeros_like(tc)
    coat_r = np.zeros_like(tc)

    # Identify components cleanly by centroid/bbox (note dangling star charms may be thin/slightly separated)
    for l in range(1, n):
        area = stats[l, cv2.CC_STAT_AREA]
        if area < 10:
            continue
        cx, cy = cents[l]
        x0 = stats[l, cv2.CC_STAT_LEFT]
        y0 = stats[l, cv2.CC_STAT_TOP]
        comp = (lbl == l)
        # Right coat-tail: clearly right of center (cx > 620)
        if cx > 620:
            coat_r[comp] = tc[comp]
        # Left coat-tail: starts high on left hip (y0 < 700 and cx < 525) or dangling star charm below x<370, y>1100
        elif (y0 < 700 and cx < 525) or (cx < 380 and cy > 1100) or (x0 < 340 and cy < 1160):
            coat_l[comp] = tc[comp]
        else:
            tail[comp] = tc[comp]

    # Guard against stray pixels in coat_l/tail overlap: keep clean AA pixels around each mask
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for arr_out, name in [(tail, "01_tail.png"), (coat_l, "03_coat_tail_L.png"), (coat_r, "04_coat_tail_R.png")]:
        m = cv2.dilate((arr_out[:, :, 3] > 20).astype(np.uint8), k3, iterations=1) > 0
        out = np.zeros_like(tc)
        out[m] = tc[m]
        save_rgba(out, name)
    print("Saved 02_hair_back, 01_tail, 03_coat_tail_L, 04_coat_tail_R")


def build_body_skirt_legs_with_capped_shoulders(raw_rgba):
    """
    Split gf_03_body_rgba into 07_torso (with clean rounded anatomical shoulder sockets!),
    08_skirt, 05_leg_L, and 06_leg_R.
    """
    body = raw_rgba["gf_03_body_rgba.png"].copy()
    h, w, _ = body.shape
    yy, xx = np.mgrid[0:h, 0:w]

    # Use the exact V-waistband and skirt-hem silhouettes from Stage 2's verified 08_skirt mask
    # (intersected cleanly with our freshly re-matted body alpha!)
    prev_skirt = np.array(Image.open(os.path.join(LAYERS, "08_skirt.png")).convert("RGBA"))
    prev_sk_m = prev_skirt[:, :, 3] > 40

    # Derive smooth top & bottom boundary Y of skirt across x
    sk_top = np.full(w, 9999, dtype=np.int32)
    sk_bot = np.full(w, -1, dtype=np.int32)
    for x in range(w):
        ys = np.where(prev_sk_m[:, x])[0]
        if len(ys) > 0:
            sk_top[x] = ys[0]
            sk_bot[x] = ys[-1]

    # 1. 08_skirt: freshly re-matted pixels inside the verified skirt silhouette
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sk_zone = cv2.dilate(prev_sk_m.astype(np.uint8), k3, iterations=1) > 0
    skirt = np.zeros_like(body)
    skirt[sk_zone] = body[sk_zone]
    save_rgba(skirt, "08_skirt.png")

    # 2. 07_torso: above skirt V-waistband, extended cleanly downward ~28px behind skirt,
    #    AND shoulder sockets cleanly rounded so raising arms never exposes a bare upper-arm stump!
    torso_mask = (yy < 640) & (~prev_sk_m) & (body[:, :, 3] > 0)
    # Remove any isolated bits below skirt
    torso = np.zeros_like(body)
    torso[torso_mask] = body[torso_mask]

    # Extend midriff smoothly downward by ~28px tucked behind the V-waistband
    for x in range(470, 682):
        if sk_top[x] < 9000:
            ys = np.where((torso[:, x, 3] > 180) & (yy[:, x] <= sk_top[x] + 2))[0]
            if len(ys) > 0:
                yb = ys[-1]
                px = torso[max(yb - 2, 0), x].copy()
                for dy in range(1, 30):
                    if yb + dy < h:
                        fade = 1.0 if dy < 22 else (30 - dy) / 8.0
                        torso[yb + dy, x, :3] = px[:3]
                        torso[yb + dy, x, 3] = int(px[3] * fade)

    # Cap outer hanging bare upper-arm stumps on 07_torso cleanly at the anatomical shoulder/armpit!
    # Look at arm_anatomy.png:
    # - Left armpit is at (490, 412), outer deltoid curve passes through (472, 385), collarbone top at (495, 355).
    # - Right armpit is at (662, 412), outer deltoid curve passes through (680, 385), collarbone top at (657, 355).
    # Keep everything inside the torso core (x in [492..660]) PLUS a smooth rounded deltoid shoulder cap
    # centered at (492, 386) rx=24, ry=27 (left) and (660, 386) rx=24, ry=27 (right)!
    torso_core = (xx >= 492) & (xx <= 660)
    sh_ball_l = (((xx - 492.0) / 24.0) ** 2 + ((yy - 386.0) / 27.0) ** 2)
    sh_ball_r = (((xx - 660.0) / 24.0) ** 2 + ((yy - 386.0) / 27.0) ** 2)
    keep_l = np.clip((1.06 - sh_ball_l) / 0.14, 0.0, 1.0)
    keep_r = np.clip((1.06 - sh_ball_r) / 0.14, 0.0, 1.0)
    # Apply shoulder/arm-stump trim across full upper-body side zone (y in 348..540) so zero stray skin remains!
    arm_y_zone = (yy >= 348) & (yy <= 540)
    keep_shoulder = np.where(
        torso_core | (~arm_y_zone),
        1.0,
        np.where(xx < 576, keep_l, keep_r),
    )
    torso[:, :, 3] = np.clip(torso[:, :, 3].astype(np.float32) * keep_shoulder, 0, 255).astype(np.uint8)
    torso[torso[:, :, 3] < 4] = 0
    save_rgba(torso, "07_torso.png")

    # 3. 05_leg_L & 06_leg_R: below skirt hem, extended ~38px upward behind skirt
    for name, x_cond in [("05_leg_L.png", xx < 576), ("06_leg_R.png", xx >= 576)]:
        leg = np.zeros_like(body)
        l_mask = (yy > 760) & (~prev_sk_m) & x_cond & (body[:, :, 3] > 0)
        leg[l_mask] = body[l_mask]
        # Smoothly extend upper thigh ~38px upward behind skirt
        for x in range(445 if name == "05_leg_L.png" else 582, 572 if name == "05_leg_L.png" else 709):
            ys = np.where((leg[:, x, 3] > 180) & (yy[:, x] < 860))[0]
            if len(ys) > 3:
                yt = ys[0]
                px = leg[min(yt + 3, h - 1), x].copy()
                for dy in range(1, 40):
                    if yt - dy >= 0:
                        fade = 1.0 if dy < 30 else (40 - dy) / 10.0
                        leg[yt - dy, x, :3] = px[:3]
                        leg[yt - dy, x, 3] = int(px[3] * fade)
        save_rgba(leg, name)

    print("Saved 07_torso (capped shoulders!), 08_skirt, 05_leg_L, 06_leg_R")


def _extend_along_dir(rgba, mask_edge, dx, dy, steps=22, fade_tail=7, override_rgb=None):
    """Smoothly extend interior color along unit vector (dx, dy) for joint overlap seams."""
    h, w, _ = rgba.shape
    out = rgba.copy()
    a_f = out[:, :, 3].astype(np.float32)
    rgb_f = out[:, :, :3].astype(np.float32)
    ys, xs = np.where(mask_edge)
    if len(xs) == 0:
        return out
    for y, x in zip(ys, xs):
        if override_rgb is not None:
            col = override_rgb
            base_a = min(255.0, max(230.0, a_f[y, x]))
        else:
            sx = int(np.clip(round(x - dx * 3.0), 0, w - 1))
            sy = int(np.clip(round(y - dy * 3.0), 0, h - 1))
            if a_f[sy, sx] < 180:
                sx, sy = x, y
            col = rgb_f[sy, sx]
            base_a = min(255.0, max(a_f[sy, sx], a_f[y, x]))
        for s in range(1, steps + 1):
            tx = int(round(x + dx * s))
            ty = int(round(y + dy * s))
            if 0 <= tx < w and 0 <= ty < h:
                fade = 1.0 if s <= steps - fade_tail else (steps + 1 - s) / float(fade_tail + 1)
                new_a = base_a * fade
                if new_a > out[ty, tx, 3]:
                    out[ty, tx, :3] = col
                    out[ty, tx, 3] = int(round(new_a))
    return out


def build_articulated_arms(raw_rgba):
    """
    Split gf_04_arms_rgba into 6 seamlessly overlapping articulated arm layers:
      - 09a_upper_arm_L / 10a_upper_arm_R (rounded deltoid shoulder cap + purple cuff + white upper sleeve)
      - 09b_forearm_L   / 10b_forearm_R   (dark-navy starry bell sleeve + white lower ruffled cuff)
      - 09c_hand_L      / 10c_hand_R      (peach skin palm + 5 fingers + extended wrist tucked inside cuff)
    Also keeps legacy 09_arm_L / 10_arm_R refreshed for reference compatibility.
    """
    arms = raw_rgba["gf_04_arms_rgba.png"].copy()
    h, w, _ = arms.shape
    yy, xx = np.mgrid[0:h, 0:w]
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # Save freshly matted full arms too
    for full_name, x_cond in [("09_arm_L.png", xx < 576), ("10_arm_R.png", xx >= 576)]:
        tmp = np.zeros_like(arms)
        tmp[x_cond] = arms[x_cond]
        save_rgba(tmp, full_name)

    for is_left in [True, False]:
        side = "L" if is_left else "R"
        pref = "09" if is_left else "10"
        x_side = (xx < 576) if is_left else (xx >= 576)
        arm = np.zeros_like(arms)
        arm[x_side] = arms[x_side]

        rgb = arm[:, :, :3].astype(np.float32)
        alpha = arm[:, :, 3]
        valid = alpha > 12
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        # ------------------------------------------------------------------
        # A. Segment HAND (09c_hand_L / 10c_hand_R)
        # Warm peach skin (R - B > 14, R > 150) below y = 695 + dark outline around fingers
        # ------------------------------------------------------------------
        skin_core = valid & (yy >= 696) & ((rgb[:, :, 0] - rgb[:, :, 2]) > 14.0) & (rgb[:, :, 0] > 145.0) & (rgb[:, :, 1] > 110.0)
        # Keep main connected component(s) of hand skin (>= 25px) so no random gold-star speck gets picked up
        n_sk, lbl_sk, st_sk, _ = cv2.connectedComponentsWithStats(skin_core.astype(np.uint8), connectivity=8)
        hand_skin = np.zeros((h, w), dtype=bool)
        for l in range(1, n_sk):
            if st_sk[l, cv2.CC_STAT_AREA] >= 25:
                hand_skin |= (lbl_sk == l)

        # Include dark finger contour pixels within 3px of hand_skin, while NOT grabbing white ruffled cuff
        # OR the dark cuff shadow crease right above the wrist (y < 724 inside wrist column)
        near_skin = cv2.dilate(hand_skin.astype(np.uint8), k5, iterations=1) > 0
        is_white_cuff = (lum > 185.0) & ((rgb[:, :, 0] - rgb[:, :, 2]) < 13.0) & (yy < 758)
        wrist_x_band = ((xx >= 312) & (xx <= 372)) if is_left else ((xx >= 780) & (xx <= 840))
        is_cuff_crease = (yy < 728) & wrist_x_band & (lum < 140.0)
        hand_mask = valid & (hand_skin | (near_skin & (~is_white_cuff) & (~is_cuff_crease)))
        hand_mask = cv2.morphologyEx(hand_mask.astype(np.uint8), cv2.MORPH_CLOSE, k3, iterations=1).astype(bool) & valid

        hand = np.zeros_like(arm)
        hand[hand_mask] = arm[hand_mask]

        # Extend wrist smoothly upward along forearm vector toward elbow (~26px tucked BEHIND white lower cuff!)
        # Left forearm axis points up-right (+0.45, -0.89); Right points up-left (-0.45, -0.89)
        wx_dir = 0.45 if is_left else -0.45
        wy_dir = -0.89
        # Identify top wrist rim of hand_mask (pixels in upper 28px of hand touching cuff)
        hy_min = np.where(hand_mask)[0].min() if np.any(hand_mask) else 720
        wrist_top = hand_mask & (yy <= hy_min + 34) & (cv2.dilate((~hand_mask).astype(np.uint8), k3, iterations=1) > 0)
        # Restrict wrist extension strictly to the inner wrist core (stays 100% hidden inside purple cuff even at +-45 deg!)
        wrist_top = hand_skin & (yy <= hy_min + 28) & (cv2.dilate((~hand_skin).astype(np.uint8), k3, iterations=1) > 0)
        if is_left:
            wrist_top &= (xx >= 322) & (xx <= 360)
        else:
            wrist_top &= (xx >= 792) & (xx <= 830)
        palm_skin_col = np.median(rgb[hand_skin], axis=0) if np.any(hand_skin) else np.array([250.0, 224.0, 214.0])
        hand = _extend_along_dir(hand, wrist_top, wx_dir, wy_dir, steps=18, fade_tail=6, override_rgb=palm_skin_col)
        save_rgba(hand, f"{pref}c_hand_{side}.png")

        # ------------------------------------------------------------------
        # B. Segment UPPER ARM (09a) vs FOREARM + BELL SLEEVE (09b)
        # Look at arm_anatomy.png:
        #   - Above y ~ 505: bare shoulder + lavender ruffled cuff + white puffed upper sleeve
        #   - Below y ~ 465..518: dark-navy starry outer flared bell sleeve (lum < 145, B > R + 6)
        #     + gold star clasp at elbow + inner white lower bell ruffle
        # ------------------------------------------------------------------
        # Build dark-navy bell-sleeve seed (y >= 462, excluding hand_mask)
        dark_navy = valid & (~hand_mask) & (yy >= 462) & (lum < 148.0) & ((rgb[:, :, 2] - rgb[:, :, 0]) > 4.0)
        # Also include the elbow star clasp & gold trim right at y=482..535 near the dark-navy edge
        # Anything below y = 524 (and not hand) is guaranteed to be forearm + lower bell sleeve!
        forearm_seed = (valid & (~hand_mask) & (yy >= 524)) | dark_navy
        # Morphological close fills the gold-rimmed star clasp & bright stars inside the dark-navy upper rim
        forearm_closed = cv2.morphologyEx(forearm_seed.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1) > 0
        # Keep only the main connected component of the forearm bell sleeve
        n_fa, lbl_fa, st_fa, _ = cv2.connectedComponentsWithStats((forearm_closed & valid & (~hand_mask)).astype(np.uint8), connectivity=8)
        forearm_mask = np.zeros((h, w), dtype=bool)
        if n_fa > 1:
            best_fa = 1 + int(np.argmax(st_fa[1:, cv2.CC_STAT_AREA]))
            forearm_mask = (lbl_fa == best_fa)
        # Smoothly include 1px AA border along top of dark-navy rim
        forearm_mask = (cv2.dilate(forearm_mask.astype(np.uint8), k3, iterations=1) > 0) & valid & (~hand_mask)

        # Ensure forearm cuff does NOT leave stray pink skin pixels from hand
        forearm = np.zeros_like(arm)
        forearm[forearm_mask] = arm[forearm_mask]
        save_rgba(forearm, f"{pref}b_forearm_{side}.png")

        # Upper arm: everything in arm above forearm_mask (and y < 530), removing stray dark elbow cuff whiskers
        upper_mask = valid & (~forearm_mask) & (~hand_mask) & (yy < 528)
        # Remove tiny detached specks (< 40px) left around elbow clasp
        n_ua, lbl_ua, st_ua, _ = cv2.connectedComponentsWithStats(upper_mask.astype(np.uint8), connectivity=8)
        upper_clean = np.zeros((h, w), dtype=bool)
        for l in range(1, n_ua):
            if st_ua[l, cv2.CC_STAT_AREA] >= 40:
                upper_clean |= (lbl_ua == l)
        upper_mask = upper_clean
        upper = np.zeros_like(arm)
        upper[upper_mask] = arm[upper_mask]

        # Extend ONLY clean white-sleeve bottom seam pixels downward (~36px) tucked BEHIND forearm dark-navy cuff!
        elbow_seam = upper_mask & (yy >= 482) & (lum > 175.0) & (cv2.dilate(forearm_mask.astype(np.uint8), k5, iterations=1) > 0)
        white_slv_mask = upper_mask & (yy >= 445) & (yy <= 505) & (lum > 185.0)
        slv_col = np.median(rgb[white_slv_mask], axis=0) if np.any(white_slv_mask) else np.array([232.0, 226.0, 244.0])
        upper = _extend_along_dir(upper, elbow_seam, -wx_dir * 0.55, 0.94, steps=36, fade_tail=9, override_rgb=slv_col)

        # Smoothly round-fill the bare-shoulder deltoid dome centered at shoulder pivot L=(478,390), R=(674,390)
        # Note: 09a_upper_arm renders BEHIND 07_torso, so this rounded dome rotates invisibly inside the shoulder socket!
        sh_cx = 478.0 if is_left else 674.0
        sh_cy = 390.0
        skin_sample_mask = upper_mask & (yy >= 380) & (yy <= 410) & ((rgb[:, :, 0] - rgb[:, :, 2]) > 14.0)
        if np.any(skin_sample_mask):
            sh_skin_col = np.median(rgb[skin_sample_mask], axis=0)
            r_sh = np.hypot((xx - sh_cx) / 25.0, (yy - sh_cy) / 26.0)
            dome_a = np.clip((1.0 - r_sh) / 0.22, 0.0, 1.0) * 255.0
            dome_zone = (yy >= 360) & (yy <= 418) & (r_sh < 1.0)
            inner_side = (xx >= sh_cx - 8) if is_left else (xx <= sh_cx + 8)
            fill_dome = dome_zone & inner_side & (upper[:, :, 3] < dome_a)
            if np.any(fill_dome):
                upper[fill_dome, :3] = sh_skin_col.astype(np.uint8)
                upper[fill_dome, 3] = np.clip(dome_a[fill_dome], 0, 255).astype(np.uint8)

        save_rgba(upper, f"{pref}a_upper_arm_{side}.png")
        print(f"Split {pref}_arm_{side} -> {pref}a_upper_arm_{side}, {pref}b_forearm_{side}, {pref}c_hand_{side}")


def build_clean_face_and_hair():
    """Re-run Stage 2's clean face, ears, ahoge, star clip, bangs, side hair, eyes, brows, mouths on freshly matted raw RGBA."""
    # Save freshly re-matted 14_face_base first (build_facial_layers adds nose dot on top!)
    face_rgba = np.array(Image.open(os.path.join(RAW, "gf_05_face_clean_rgba.png")).convert("RGBA"))
    save_rgba(face_rgba, "14_face_base.png")

    # Call verified splitters from build_all_layers on our freshly re-matted raw RGBA passes!
    bal.build_ears_and_star_clip()
    # Note: build_front_hair_layers also feathers legacy 09/10_arm, which is fine (doesn't touch 09a/b/c)
    bal.build_front_hair_layers()
    bal.build_facial_layers()


def update_layers_meta():
    """Rebuild assets/layers_meta.json with exact bounding boxes for all 34 active layers."""
    # Exact Live2D Z-order: Upper arms sit BEHIND 07_torso shoulder sockets;
    # hands & forearms sit IN FRONT OF 07_torso / 08_skirt so raised hands pass cleanly across chest!
    layer_ids = [
        "01_tail",
        "02_hair_back",
        "03_coat_tail_L",
        "04_coat_tail_R",
        "05_leg_L",
        "06_leg_R",
        "09a_upper_arm_L",
        "10a_upper_arm_R",
        "07_torso",
        "08_skirt",
        "11_ear_L",
        "12_ear_R",
        "13_ahoge",
        "24_hair_side_L",
        "25_hair_side_R",
        "14_face_base",
        "15_eye_L_white",
        "16_eye_L_iris",
        "17_eye_L_lash",
        "17b_eye_L_closed",
        "18_eye_R_white",
        "19_eye_R_iris",
        "20_eye_R_lash",
        "20b_eye_R_closed",
        "21_eyebrow_L",
        "22_eyebrow_R",
        "23_mouth_neutral",
        "23b_mouth_open",
        "26_hair_bangs",
        "27_star_clip",
        "09c_hand_L",
        "09b_forearm_L",
        "10c_hand_R",
        "10b_forearm_R",
    ]
    meta = {"canvas": [1152, 1536], "layers": {}}
    for lid in layer_ids:
        fname = f"{lid}.png"
        arr = np.array(Image.open(os.path.join(LAYERS, fname)).convert("RGBA"))
        ys, xs = np.where(arr[:, :, 3] > 2)
        if len(xs) == 0:
            bbox = [0, 0, 1, 1]
        else:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        meta["layers"][lid] = {"file": fname, "bbox": bbox}
    meta_path = os.path.join(ROOT, "assets", "layers_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Updated {meta_path} ({len(layer_ids)} layers)")
    return layer_ids


def render_qc_sheets(layer_ids):
    """Render 2x Dark-Navy & Green-Screen matting QC sheet + Articulated Arm Pose Test QC sheet."""
    neutral_ids = [lid for lid in layer_ids if lid not in ("17b_eye_L_closed", "20b_eye_R_closed", "23b_mouth_open")]

    def composite_on(bg_rgba):
        comp = Image.new("RGBA", (1152, 1536), bg_rgba)
        for lid in neutral_ids:
            comp = Image.alpha_composite(comp, Image.open(os.path.join(LAYERS, f"{lid}.png")).convert("RGBA"))
        return comp.convert("RGB")

    dark_comp = composite_on((10, 14, 30, 255))
    green_comp = composite_on((0, 177, 64, 255))

    # 1. Matting Audit v2 (Left col: Dark Navy, Right col: Green Screen across the 4 key trouble zones!)
    crops = [
        (240, 470, 560, 810),   # hair curls + left bell sleeve & fingers
        (390, 50, 760, 340),    # head, ears, ahoge, bangs, star charm
        (260, 620, 890, 1020),  # skirt, chains, swallowtails, hands, thighs
        (340, 1080, 760, 1510), # tail tip, socks, ribbons, shoes
    ]
    panel = Image.new("RGB", (1400, 1400), (20, 20, 28))
    for i, box in enumerate(crops):
        y_pos = i * 350
        cd = dark_comp.crop(box)
        cd.thumbnail((690, 340), Image.LANCZOS)
        cg = green_comp.crop(box)
        cg.thumbnail((690, 340), Image.LANCZOS)
        panel.paste(cd, (5, y_pos + 5))
        panel.paste(cg, (705, y_pos + 5))
    p_mat = os.path.join(SCRATCH, "matting_audit_v2.png")
    panel.save(p_mat)
    print("Saved", p_mat)

    # 2. Arm Split & Raised-Pose Articulation QC!
    torso = Image.open(os.path.join(LAYERS, "07_torso.png")).convert("RGBA")
    ua_l = Image.open(os.path.join(LAYERS, "09a_upper_arm_L.png")).convert("RGBA")
    fa_l = Image.open(os.path.join(LAYERS, "09b_forearm_L.png")).convert("RGBA")
    ha_l = Image.open(os.path.join(LAYERS, "09c_hand_L.png")).convert("RGBA")
    ua_r = Image.open(os.path.join(LAYERS, "10a_upper_arm_R.png")).convert("RGBA")
    fa_r = Image.open(os.path.join(LAYERS, "10b_forearm_R.png")).convert("RGBA")
    ha_r = Image.open(os.path.join(LAYERS, "10c_hand_R.png")).convert("RGBA")

    def rot_layer(im, pivot, deg):
        # PIL rotate is CCW; use negative deg for clockwise screen-space angle
        return im.rotate(-deg, resample=Image.BICUBIC, center=pivot)

    def shift_layer(im, dx, dy):
        out = Image.new("RGBA", im.size, (0, 0, 0, 0))
        out.paste(im, (int(round(dx)), int(round(dy))))
        return out

    # Test Panel: (Left) Isolated capped torso, (Mid) Split 3-parts exploded view, (Right) Live +65 deg shoulder + +55 deg elbow raise test!
    bg_a = Image.new("RGBA", (1152, 1536), (14, 18, 36, 255))
    bg_a = Image.alpha_composite(bg_a, torso)

    bg_b = Image.new("RGBA", (1152, 1536), (14, 18, 36, 255))
    bg_b = Image.alpha_composite(bg_b, torso)
    bg_b = Image.alpha_composite(bg_b, shift_layer(ua_l, -18, 0))
    bg_b = Image.alpha_composite(bg_b, shift_layer(ha_l, -52, 34))
    bg_b = Image.alpha_composite(bg_b, shift_layer(fa_l, -36, 18))
    bg_b = Image.alpha_composite(bg_b, shift_layer(ua_r, 18, 0))
    bg_b = Image.alpha_composite(bg_b, shift_layer(ha_r, 52, 34))
    bg_b = Image.alpha_composite(bg_b, shift_layer(fa_r, 36, 18))

    # Right: Simulated Wave Pose with proper Z-order (upper_arm BEHIND torso, hand+forearm IN FRONT!)
    bg_c = Image.new("RGBA", (1152, 1536), (14, 18, 36, 255))
    def pose_arm(ua, fa, ha, sh, el, wr, sh_deg, el_deg, wr_deg):
        rad1 = np.deg2rad(sh_deg)
        c1, s1 = np.cos(rad1), np.sin(rad1)
        el_live = (sh[0] + (el[0] - sh[0]) * c1 - (el[1] - sh[1]) * s1,
                   sh[1] + (el[0] - sh[0]) * s1 + (el[1] - sh[1]) * c1)
        rad2 = np.deg2rad(sh_deg + el_deg)
        c2, s2 = np.cos(rad2), np.sin(rad2)
        wr_live = (el_live[0] + (wr[0] - el[0]) * c2 - (wr[1] - el[1]) * s2,
                   el_live[1] + (wr[0] - el[0]) * s2 + (wr[1] - el[1]) * c2)
        ua_p = rot_layer(ua, sh, sh_deg)
        fa_p = shift_layer(rot_layer(fa, el, sh_deg + el_deg), el_live[0] - el[0], el_live[1] - el[1])
        ha_p = shift_layer(rot_layer(ha, wr, sh_deg + el_deg + wr_deg), wr_live[0] - wr[0], wr_live[1] - wr[1])
        return ua_p, ha_p, fa_p

    # Left arm waves high (+68 deg outward/up, +62 deg elbow upward!), right arm cute lift (-42 deg outward, -55 deg elbow)
    uL, hL, fL = pose_arm(ua_l, fa_l, ha_l, (478, 390), (446, 522), (344, 712), 68, 62, 18)
    uR, hR, fR = pose_arm(ua_r, fa_r, ha_r, (674, 390), (706, 522), (808, 712), -42, -55, -15)
    for lay in [uL, uR, torso, hL, fL, hR, fR]:
        bg_c = Image.alpha_composite(bg_c, lay)

    box_arm = (140, 220, 1012, 860)
    ca = bg_a.crop(box_arm).convert("RGB").resize((436, 320), Image.LANCZOS)
    cb = bg_b.crop(box_arm).convert("RGB").resize((436, 320), Image.LANCZOS)
    cc = bg_c.crop(box_arm).convert("RGB").resize((436, 320), Image.LANCZOS)
    arm_panel = Image.new("RGB", (436 * 3 + 20, 320), (35, 35, 48))
    arm_panel.paste(ca, (0, 0))
    arm_panel.paste(cb, (446, 0))
    arm_panel.paste(cc, (892, 0))
    p_arm = os.path.join(SCRATCH, "arm_split_qc.png")
    arm_panel.save(p_arm)
    print("Saved", p_arm)


if __name__ == "__main__":
    raw_rgba = rematte_all_raw_passes()
    build_hair_back_and_tail_coattails(raw_rgba)
    build_body_skirt_legs_with_capped_shoulders(raw_rgba)
    build_articulated_arms(raw_rgba)
    build_clean_face_and_hair()
    layer_ids = update_layers_meta()
    render_qc_sheets(layer_ids)
    print("DONE rebuilding all 34 precision-matted layers!")
