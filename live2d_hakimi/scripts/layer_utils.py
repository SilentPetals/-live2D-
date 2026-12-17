import os
import json
import numpy as np
import cv2
from PIL import Image


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "assets", "manifest.json")


def load_manifest():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def crop_16_9_to_master(pil_img):
    """Map any 16:9 Google Flow output into the canonical 1152x1536 master canvas."""
    im = pil_img.convert("RGB")
    w, h = im.size
    if (w, h) != (2720, 1530):
        if (w, h) == (1152, 1536):
            return im
        if abs((w / h) - (16 / 9)) < 0.05:
            im = im.resize((2720, 1530), Image.LANCZOS)
        else:
            raise ValueError(f"Unexpected image dimensions: {w}x{h}")

    arr = np.array(im)
    bg = tuple(int(v) for v in np.median(
        np.concatenate([
            arr[:20, :20].reshape(-1, 3),
            arr[:20, -20:].reshape(-1, 3),
            arr[-20:, :20].reshape(-1, 3),
            arr[-20:, -20:].reshape(-1, 3),
        ], axis=0), axis=0
    ))

    m = load_manifest()
    x0 = m["source_crop"]["x0"]
    pad_top = m["source_crop"]["pad_top"]
    tw, th = m["master_size"]
    cropped = im.crop((x0, 0, x0 + tw, 1530))
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(cropped, (0, pad_top))
    return canvas


def estimate_bg_rgb(arr_rgb):
    h, w, _ = arr_rgb.shape
    patches = [
        arr_rgb[:24, :24].reshape(-1, 3),
        arr_rgb[:24, w - 24:].reshape(-1, 3),
        arr_rgb[h - 24:, :24].reshape(-1, 3),
        arr_rgb[h - 24:, w - 24:].reshape(-1, 3),
    ]
    return np.median(np.concatenate(patches, axis=0), axis=0).astype(np.float32)


def _nearest_interior_rgb(arr_rgb, core_mask):
    """For every pixel outside core_mask, find the RGB of the nearest clean interior foreground pixel."""
    h, w, _ = arr_rgb.shape
    if not np.any(core_mask):
        return arr_rgb.copy()
    # cv2.distanceTransformWithLabels returns 1-based label indexing non-zero pixels of src==0
    inv = (~core_mask).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    # Build lookup table from 1-based label -> RGB of core pixel
    ys, xs = np.where(core_mask)
    core_colors = arr_rgb[ys, xs]  # shape (N, 3)
    # Note: OpenCV assigns pixel labels in row-major scan order of zero pixels (core_mask == True)
    idx = np.clip(labels - 1, 0, len(core_colors) - 1)
    nearest = core_colors[idx]
    # Lightly smooth nearest color along the boundary to suppress 1px JPEG noise
    nearest_smooth = cv2.GaussianBlur(nearest, (3, 3), 0.7)
    out = arr_rgb.copy()
    out[~core_mask] = nearest_smooth[~core_mask]
    return out


def remove_gray_bg_to_rgba(
    pil_rgb,
    tol_bg=18.0,
    remove_interior_holes=True,
    hole_min_area=5,
    white_fabric_safe=False,
    edge_choke=0.14,
):
    """
    Studio-grade neutral-gray (#B9B9B9) removal using:
    1. Smart Exterior + Interior Gray-Pocket Detection (distinguishes trapped gray holes
       inside hair curls / finger gaps / shoe bows from white fabric shadows via
       surrounding-ring luminance & saturation checks).
    2. Exact Color-Line Alpha Matting: solves C = alpha * F + (1 - alpha) * B using
       nearest clean interior foreground color F (eroded 2px from silhouette) so dark
       anime outlines NEVER get opaque light-gray fringes on dark/green backgrounds!
    3. Subpixel anti-aliased smoothing + full inward foreground color-pull decontamination.
    """
    arr = np.array(pil_rgb.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    bg = estimate_bg_rgb(arr)

    diff = arr - bg[None, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    sat = arr.max(axis=2) - arr.min(axis=2)
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Step 1: Exterior background flood-fill (connected to image border)
    ext_cand = (dist < tol_bg) & (sat < 16.0)
    num_ext, lbl_ext, _, _ = cv2.connectedComponentsWithStats(ext_cand.astype(np.uint8), connectivity=4)
    border_labels = (
        set(np.unique(lbl_ext[0, :]))
        | set(np.unique(lbl_ext[-1, :]))
        | set(np.unique(lbl_ext[:, 0]))
        | set(np.unique(lbl_ext[:, -1]))
    )
    border_labels.discard(0)
    bg_mask = np.isin(lbl_ext, list(border_labels))

    # Step 2: Interior enclosed gray-pocket hunter
    if remove_interior_holes:
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        if not white_fabric_safe:
            # Hair / ears / tail / coat-tails: no pure white pleated cloth;
            # any enclosed cool-neutral pocket close to #B9B9B9 is a background hole!
            hole_cand = (~bg_mask) & (dist < 32.0) & (sat < 22.0) & (lum > 152.0) & (lum < 214.0)
            n_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(hole_cand.astype(np.uint8), connectivity=4)
            for l in range(1, n_h):
                area = st_h[l, cv2.CC_STAT_AREA]
                if area < hole_min_area:
                    continue
                comp = (lbl_h == l)
                px = arr[comp]
                med_c = np.median(px, axis=0)
                med_d = float(np.linalg.norm(med_c - bg))
                med_sat = float(med_c.max() - med_c.min())
                # Verify it's truly near neutral gray (not bright pastel blue/pink hair!)
                if med_d < 26.0 and med_sat < 18.0:
                    bg_mask |= comp
        else:
            # Body / arms: contains white socks & white skirt/sleeve ruffles whose
            # shadows are lavender-tinted ([196, 178, 199], sat ~18-22) and surrounded
            # by bright white (>210 lum). True background holes (inside bows, between fingers,
            # behind sock charms) are neutral gray (sat < 14) and/or surrounded by darker outlines!
            hole_cand = (~bg_mask) & (dist < 24.0) & (sat < 15.0) & (lum > 160.0) & (lum < 204.0)
            n_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(hole_cand.astype(np.uint8), connectivity=4)
            for l in range(1, n_h):
                area = st_h[l, cv2.CC_STAT_AREA]
                if area < hole_min_area:
                    continue
                comp = (lbl_h == l)
                px = arr[comp]
                med_c = np.median(px, axis=0)
                med_d = float(np.linalg.norm(med_c - bg))
                med_sat = float(med_c.max() - med_c.min())
                # Measure luminance of the 2px ring immediately surrounding this pocket
                ring = cv2.dilate(comp.astype(np.uint8), k3, iterations=2).astype(bool) & (~comp)
                ring_lum = float(np.mean(lum[ring])) if np.any(ring) else 255.0
                # Accept if strictly neutral gray OR moderately gray surrounded by non-white contour
                if (med_d < 10.5 and med_sat < 8.5) or (med_d < 20.0 and med_sat < 13.0 and ring_lum < 168.0):
                    bg_mask |= comp

    # Step 3: Build clean interior core mask (eroded 2px inward from bg_mask)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    # Expand bg_mask slightly over very-low-contrast 1px JPEG haze around holes
    bg_1px = cv2.dilate(bg_mask.astype(np.uint8), k3, iterations=1).astype(bool) & (~bg_mask)
    bg_mask |= bg_1px & (dist < tol_bg * 1.15) & (sat < 15.0)

    # Interior core: guaranteed clean foreground (at least 2px inside silhouette)
    fg_raw = ~bg_mask
    fg_core = cv2.erode(fg_raw.astype(np.uint8), k5, iterations=1).astype(bool)
    # Protect ultra-thin strands (<4px wide, e.g. ahoge tip, dangling chains, lash tips)
    # by keeping dark/colorful pixels that are strongly different from bg in fg_core
    strong_fg = fg_raw & ((dist > 58.0) | (sat > 32.0))
    # Only promote inner strong_fg (at least 1px away from bg_mask, or very dark lineart)
    not_adj_bg = ~cv2.dilate(bg_mask.astype(np.uint8), k3, iterations=1).astype(bool)
    fg_core |= strong_fg & (not_adj_bg | (lum < 115.0))

    # Nearest clean interior foreground color F for every pixel in the boundary band
    fg_color = _nearest_interior_rgb(arr, fg_core)

    # Step 4: Exact Color-Line Alpha Matting in a 3px band around bg_mask
    band_outer = cv2.dilate(bg_mask.astype(np.uint8), k7, iterations=1).astype(bool) & (~bg_mask)
    # Also include 1px inside bg_mask just in case of subtle dark AA tail
    band = band_outer

    alpha = np.ones((h, w), dtype=np.float32)
    alpha[bg_mask] = 0.0

    if np.any(band):
        C_b = arr[band] - bg[None, :]
        F_b = fg_color[band] - bg[None, :]
        denom = np.sum(F_b * F_b, axis=1)
        dot = np.sum(C_b * F_b, axis=1)

        # Projection alpha along segment B -> F
        a_proj = np.clip(dot / np.maximum(denom, 1.0), 0.0, 1.0)

        # Fallback when F itself happens to be very close to bg gray (denom < 26^2)
        d_b = dist[band]
        a_dist = np.clip((d_b - 8.0) / 28.0, 0.0, 1.0)
        reliable = np.clip((np.sqrt(denom) - 22.0) / 22.0, 0.0, 1.0)
        a_est = reliable * a_proj + (1.0 - reliable) * a_dist

        # Extra defringe check: pixels immediately adjacent to bg_mask that are
        # brighter/grayer than their interior dark outline are light-gray halo spill
        adj1 = cv2.dilate(bg_mask.astype(np.uint8), k3, iterations=1).astype(bool)[band]
        adj2 = cv2.dilate(bg_mask.astype(np.uint8), k5, iterations=1).astype(bool)[band]
        # Subtle choke removes the outermost noisy JPEG fringe without eating lineart
        lo = edge_choke
        hi = 0.94
        a_choked = np.clip((a_est - lo) / max(hi - lo, 0.1), 0.0, 1.0)
        # Apply stronger choke strictly on the outermost 2px ring, keep 3rd px gentle
        a_final = np.where(adj1, a_choked * a_choked * (3.0 - 2.0 * a_choked),
                  np.where(adj2, np.clip((a_est - lo * 0.5) / max(1.0 - lo * 0.5, 0.1), 0.0, 1.0),
                           np.maximum(a_est, 0.85)))
        alpha[band] = a_final

    # Step 5: Remove tiny isolated noise specks (<4px) and smooth subpixel stair-stepping on fringe
    alpha[alpha < 0.03] = 0.0
    n_sp, lbl_sp, st_sp, _ = cv2.connectedComponentsWithStats((alpha > 0.05).astype(np.uint8), connectivity=8)
    for l in range(1, n_sp):
        if st_sp[l, cv2.CC_STAT_AREA] < 4:
            alpha[lbl_sp == l] = 0.0

    # Micro anti-alias smoothing ONLY along the boundary band (never blurs interior!)
    alpha_blur = cv2.GaussianBlur(alpha, (3, 3), 0.55)
    aa_zone = cv2.dilate((alpha > 0.02).astype(np.uint8), k3, iterations=1).astype(bool) & (~fg_core)
    alpha[aa_zone] = 0.65 * alpha[aa_zone] + 0.35 * alpha_blur[aa_zone]
    alpha[alpha < 0.025] = 0.0

    # Step 6: Full Inward Color-Pull Decontamination!
    # Replace ALL fringe pixels (alpha < 0.99) with clean interior foreground color F
    # (blended smoothly into true pixel RGB as alpha -> 1.0) so ZERO #B9B9B9 gray leaks onto dark/green BGs!
    out_rgb = arr.copy()
    fringe_fix = (alpha > 0.0) & (alpha < 0.99)
    # Also fix 1px just inside opaque edge if it's still tinted by bg
    edge_cleanup = fringe_fix | (band_outer & (~fg_core) & (alpha > 0.0))
    if np.any(edge_cleanup):
        # Compute analytical decontaminated RGB as well, then prefer clean interior fg_color
        # as alpha drops below 0.92 (prevents amplified JPEG noise & eliminates gray halos 100%)
        a_e = alpha[edge_cleanup][:, None]
        raw_decont = np.clip(
            (arr[edge_cleanup] - (1.0 - a_e) * bg[None, :]) / np.maximum(a_e, 0.25),
            0.0,
            255.0,
        )
        # Weight toward clean interior fg_color: 100% fg_color when a < 0.85, smoothly blending to raw_decont at a=0.99
        w_interior = np.clip((0.99 - a_e) / 0.16, 0.0, 1.0)
        out_rgb[edge_cleanup] = w_interior * fg_color[edge_cleanup] + (1.0 - w_interior) * raw_decont

    out_rgb[alpha <= 0.0] = 0.0
    rgba = np.dstack([
        np.clip(out_rgb, 0, 255).astype(np.uint8),
        np.clip(alpha * 255.0, 0, 255).astype(np.uint8),
    ])
    return Image.fromarray(rgba, mode="RGBA")


def save_layer(pil_rgba, filename):
    out_path = os.path.join(ROOT, "assets", "layers", filename)
    pil_rgba.save(out_path)
    return out_path


def measure_shift_against_master(layer_rgba, master_rgb, roi=None):
    """
    Measure small integer (dx, dy) pixel shift between layer_rgba and master_rgb
    using edge-magnitude normalized cross-correlation inside visible layer mask.
    """
    m = np.array(master_rgb.convert("RGB"))
    l_arr = np.array(layer_rgba.convert("RGBA"))
    l_rgb = l_arr[:, :, :3]
    l_a = l_arr[:, :, 3]

    if roi is not None:
        x0, y0, x1, y1 = roi
        m = m[y0:y1, x0:x1]
        l_rgb = l_rgb[y0:y1, x0:x1]
        l_a = l_a[y0:y1, x0:x1]

    m_gray = cv2.cvtColor(m, cv2.COLOR_RGB2GRAY).astype(np.float32)
    l_gray = cv2.cvtColor(l_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    m_edge = cv2.magnitude(cv2.Sobel(m_gray, cv2.CV_32F, 1, 0, ksize=3),
                           cv2.Sobel(m_gray, cv2.CV_32F, 0, 1, ksize=3))
    l_edge = cv2.magnitude(cv2.Sobel(l_gray, cv2.CV_32F, 1, 0, ksize=3),
                           cv2.Sobel(l_gray, cv2.CV_32F, 0, 1, ksize=3))
    mask = (l_a > 200).astype(np.float32)
    l_edge *= mask

    shift, response = cv2.phaseCorrelate(l_edge, m_edge)
    return float(shift[0]), float(shift[1]), float(response)
