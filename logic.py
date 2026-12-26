"""Warning, speed, and review rules. No external libraries."""
from math import hypot

VEHICLE_LABELS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def dist_to_zone(p, zone):
    x, y, w, h = zone
    dx = max(x - p[0], 0, p[0] - (x + w))
    dy = max(y - p[1], 0, p[1] - (y + h))
    return hypot(dx, dy)


def speed(history, start, end):
    """Average pixels/second between two times; None if too little data."""
    pts = [(t, p) for t, p in history if start <= t <= end]
    if len(pts) < 3 or pts[-1][0] - pts[0][0] < 0.3:
        return None
    path = sum(hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]) for a, b in zip(pts, pts[1:]))
    return path / (pts[-1][0] - pts[0][0])


def approaching(history, zone, max_dist):
    if len(history) < 5:
        return False
    old = dist_to_zone(history[-5][1], zone)
    new = dist_to_zone(history[-1][1], zone)
    return 0 < new <= max_dist and old - new > 3


def verdict(before, after):
    if before is None or after is None or before == 0:
        return "unknown"
    return "slowed" if after < 0.8 * before else "did not slow"


def is_rider(person, bike):
    """True if most of the person box's width overlaps a bike they sit on."""
    px1, py1, px2, py2 = person
    bx1, by1, bx2, by2 = bike
    wide = max(0, min(px2, bx2) - max(px1, bx1)) / max(1, px2 - px1)
    return wide > 0.5 and by1 - (by2 - by1) * 0.5 < py2 <= by2 and py2 > by1


def vehicle_label(cls_id):
    return VEHICLE_LABELS.get(cls_id, "vehicle")


def is_fast(px_per_sec, frame_width, threshold):
    """True if screen speed meets or exceeds threshold * frame_width px/s."""
    return px_per_sec is not None and frame_width > 0 and px_per_sec >= threshold * frame_width


def needs_review(result, fast):
    """True when an event should be queued for human officer review."""
    return bool(fast or result == "did not slow")
