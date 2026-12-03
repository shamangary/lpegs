"""Conservative same-camera RAW-donor alignment diagnostic, independent of LPEGS."""

import cv2
import numpy as np


def check_alignment(path_a, path_b):
    images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in (path_a, path_b)]
    if any(image is None for image in images):
        return {"passed": False, "reason": "unreadable image"}
    detector = cv2.SIFT_create(nfeatures=2000)
    descriptors = []
    for image in images:
        gray = cv2.resize(image, (512, 288))
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        descriptors.append(detector.detectAndCompute(gray, None))
    (ka, da), (kb, db) = descriptors
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return {"passed": False, "reason": "no features"}
    matcher = cv2.BFMatcher()
    reverse = {
        m.queryIdx: m.trainIdx
        for m, n in matcher.knnMatch(db, da, k=2)
        if m.distance < 0.7 * n.distance
    }
    pairs = []
    for matches in matcher.knnMatch(da, db, k=2):
        if len(matches) != 2:
            continue
        m, n = matches
        if m.distance >= 0.7 * n.distance or reverse.get(m.trainIdx) != m.queryIdx:
            continue
        a, b = np.array(ka[m.queryIdx].pt), np.array(kb[m.trainIdx].pt)
        if 51 < a[0] < 461 and 58 < a[1] < 274:
            pairs.append((a, float(np.linalg.norm(a - b))))
    near = [(a, distance) for a, distance in pairs if distance <= 2]
    cells = {(min(int(a[0] // 128), 3), min(int(a[1] // 72), 3)) for a, _ in near}
    fraction = len(near) / max(len(pairs), 1)
    passed = len(near) >= 20 and fraction >= 0.8 and len(cells) >= 4
    return {
        "passed": passed,
        "mutual_workspace_matches": len(pairs),
        "matches_within_2px": len(near),
        "fraction_within_2px": fraction,
        "occupied_grid_cells": len(cells),
        "reference_resolution": [512, 288],
        "scope": "Sparse workspace alignment diagnostic; not dense object ground truth. No image warping or evaluated metric scores used.",
    }
