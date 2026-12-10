"""Tissue detection on a slide thumbnail. Classical image processing only."""
import cv2
import numpy as np

MIN_SATURATION = 20        # Otsu is not trusted below this: a blank slide has no tissue mode
MIN_VALUE = 50             # darker than this is marker ink or a scanner border
MIN_AREA_UM2 = 50_000      # connected pieces smaller than 0.05 mm^2 are dropped
# Pen ink. H&E is pink to purple (OpenCV hue >= 120 of 180); strongly coloured
# green, cyan and blue pixels are not stain. Red ink is not caught: its hue is
# that of eosin and blood.
INK_HUE = (35, 120)
INK_MIN_SATURATION = 70
INK_MARGIN_UM = 40         # the stroke's paler fringe


def ink_mask(hsv, mask_mpp=8.0):
    """Boolean mask of green-to-blue pen ink, grown by INK_MARGIN_UM."""
    hue, sat = hsv[..., 0], hsv[..., 1]
    ink = (hue >= INK_HUE[0]) & (hue < INK_HUE[1]) & (sat >= INK_MIN_SATURATION)
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    r = max(1, int(round(INK_MARGIN_UM / mask_mpp)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(ink, kernel).astype(bool)


def tissue_mask(rgb, mask_mpp=8.0):
    """Boolean tissue mask of an RGB thumbnail at `mask_mpp` um/px.

    Stained tissue is saturated; glass is not. The saturation channel is
    blurred and Otsu-thresholded, very dark pixels and pen ink are removed, and
    the result is cleaned with a morphological open/close and a minimum-area
    filter. Ink is left out of the Otsu threshold, which it would otherwise
    pull up, away from pale tissue.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ink = ink_mask(hsv, mask_mpp)
    sat = cv2.GaussianBlur(hsv[..., 1], (0, 0), sigmaX=2)
    values = sat[~ink] if ink.any() and not ink.all() else sat.ravel()
    thr, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (sat > max(thr, MIN_SATURATION)) & (hsv[..., 2] > MIN_VALUE) & ~ink

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask[ink] = 0                                  # the close must not refill a stroke

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_px = MIN_AREA_UM2 / (mask_mpp ** 2)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[labels]
