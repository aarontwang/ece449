// OV5647 over 2-lane MIPI CSI -> ISP (RAW8 Bayer -> RGB888) -> PSRAM frame buffer. The same driver stack the
// DFRobot MicroPython firmware uses (its format string is MIPI_2lane_24Minput_RAW8_800x640_50fps); modelled
// on $IDF_PATH/examples/peripherals/camera/mipi_isp_dsi.
#pragma once
#include "dl_image_define.hpp"

namespace camera {
// Powers the MIPI PHY, finds the sensor on the SCCB bus, starts streaming. Aborts on a wiring fault.
void init();
// Copies the next complete frame into the detector's frame buffer. img.data stays owned by this module.
// Returns false if no frame arrived within timeout_ms.
bool capture(dl::image::img_t &img, int timeout_ms = 1000);
void deinit();
} // namespace camera
