"""Small image helpers with no hardware dependencies (run under MicroPython and CPython)."""


def jpeg_dimensions(data):
    """Return (width, height) from a JPEG byte string by reading its SOF marker.

    camera.capture() returns a JPEG whose size the DFRobot docs do not state, and the espdl
    detector/encoder must be built with the exact frame size, so we read it from the file.
    """
    if data[0] != 0xFF or data[1] != 0xD8:
        raise ValueError("not a JPEG")
    i = 2
    n = len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # standalone markers
            i += 2
            continue
        seg_len = (data[i + 2] << 8) | data[i + 3]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height = (data[i + 5] << 8) | data[i + 6]
            width = (data[i + 7] << 8) | data[i + 8]
            return width, height
        i += 2 + seg_len
    raise ValueError("no SOF marker found")


def draw_rectangle(buffer, width, height, x1, y1, x2, y2, color=(255, 0, 0), thick=2):
    """Draw a box outline on an RGB888 bytearray (same layout the DFRobot examples use)."""
    x1 = max(0, min(width - 1, int(x1)))
    x2 = max(0, min(width - 1, int(x2)))
    y1 = max(0, min(height - 1, int(y1)))
    y2 = max(0, min(height - 1, int(y2)))
    r, g, b = color
    for t in range(thick):
        for x in range(x1, x2 + 1):
            for y in (y1 + t, y2 - t):
                if 0 <= y < height:
                    o = (y * width + x) * 3
                    buffer[o] = r
                    buffer[o + 1] = g
                    buffer[o + 2] = b
        for y in range(y1, y2 + 1):
            for x in (x1 + t, x2 - t):
                if 0 <= x < width:
                    o = (y * width + x) * 3
                    buffer[o] = r
                    buffer[o + 1] = g
                    buffer[o + 2] = b
