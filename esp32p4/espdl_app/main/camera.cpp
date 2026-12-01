#include "camera.hpp"
#include "driver/i2c_master.h"
#include "driver/isp.h"
#include "esp_cache.h"
#include "esp_cam_ctlr.h"
#include "esp_cam_ctlr_csi.h"
#include "esp_cam_sensor.h"
#include "esp_cam_sensor_detect.h"
#include "esp_heap_caps.h"
#include "esp_ldo_regulator.h"
#include "esp_log.h"
extern "C" {
#include "esp_sccb_i2c.h"   // no extern "C" guard in the component header
}
#include "esp_sccb_intf.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include <cstdio>
#include <cstring>

namespace camera {

static const char *TAG = "camera";
static const int W = CONFIG_APP_CAM_WIDTH, H = CONFIG_APP_CAM_HEIGHT;
static const size_t FRAME_BYTES = (size_t)W * H * 3;

static esp_ldo_channel_handle_t s_ldo = nullptr;
static i2c_master_bus_handle_t s_i2c = nullptr;
static esp_sccb_io_handle_t s_sccb = nullptr;
static esp_cam_sensor_device_t *s_sensor = nullptr;
static esp_cam_ctlr_handle_t s_cam = nullptr;
static isp_proc_handle_t s_isp = nullptr;
static uint8_t *s_frame = nullptr;

// No buffer is handed out here, so between captures the driver drops frames into its own backup buffer and
// our frame buffer is only written while capture() is waiting for it (esp_cam_ctlr_receive queues it).
static bool IRAM_ATTR on_get_new_trans(esp_cam_ctlr_handle_t, esp_cam_ctlr_trans_t *, void *) { return false; }
static bool IRAM_ATTR on_trans_finished(esp_cam_ctlr_handle_t, esp_cam_ctlr_trans_t *, void *) { return false; }

static void sensor_init()
{
    i2c_master_bus_config_t bus = {};
    bus.clk_source = I2C_CLK_SRC_DEFAULT;
    bus.sda_io_num = (gpio_num_t)CONFIG_APP_CAM_SDA_PIN;
    bus.scl_io_num = (gpio_num_t)CONFIG_APP_CAM_SCL_PIN;
    bus.i2c_port = I2C_NUM_0;
    bus.flags.enable_internal_pullup = true;
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus, &s_i2c));

    esp_cam_sensor_config_t cfg = {};
    cfg.reset_pin = (gpio_num_t)CONFIG_APP_CAM_RESET_PIN;
    cfg.pwdn_pin = (gpio_num_t)CONFIG_APP_CAM_PWDN_PIN;
    cfg.xclk_pin = (gpio_num_t)-1;   // the camera module carries its own oscillator
    // Try every sensor driver compiled in (sdkconfig: OV5647) at its SCCB address until one answers.
    for (esp_cam_sensor_detect_fn_t *p = &__esp_cam_sensor_detect_fn_array_start;
         p < &__esp_cam_sensor_detect_fn_array_end; ++p) {
        sccb_i2c_config_t io = {};
        io.scl_speed_hz = 100 * 1000;
        io.device_address = p->sccb_addr;
        io.dev_addr_length = I2C_ADDR_BIT_LEN_7;
        ESP_ERROR_CHECK(sccb_new_i2c_io(s_i2c, &io, &cfg.sccb_handle));
        cfg.sensor_port = p->port;
        s_sensor = (*(p->detect))(&cfg);
        if (s_sensor) {
            if (p->port != ESP_CAM_SENSOR_MIPI_CSI) {
                ESP_LOGE(TAG, "sensor found on a non-CSI interface");
                abort();
            }
            s_sccb = cfg.sccb_handle;
            break;
        }
        ESP_ERROR_CHECK(esp_sccb_del_i2c_io(cfg.sccb_handle));
    }
    if (!s_sensor) {
        ESP_LOGE(TAG, "no camera sensor on SCL %d / SDA %d (ribbon seated? contacts toward the connector pins?)",
                 CONFIG_APP_CAM_SCL_PIN, CONFIG_APP_CAM_SDA_PIN);
        abort();
    }

    char wanted[64];
    snprintf(wanted, sizeof(wanted), "MIPI_2lane_24Minput_RAW8_%dx%d_50fps", W, H);
    esp_cam_sensor_format_array_t fmts = {};
    esp_cam_sensor_query_format(s_sensor, &fmts);
    const esp_cam_sensor_format_t *fmt = nullptr;
    for (int i = 0; i < fmts.count; i++) {
        ESP_LOGI(TAG, "sensor format[%d]: %s", i, fmts.format_array[i].name);
        if (!strcmp(fmts.format_array[i].name, wanted)) {
            fmt = &fmts.format_array[i];
        }
    }
    if (!fmt) {
        ESP_LOGE(TAG, "sensor has no format %s (enable it in menuconfig: Camera sensor configuration)", wanted);
        abort();
    }
    ESP_ERROR_CHECK(esp_cam_sensor_set_format(s_sensor, fmt));
    int on = 1;
    ESP_ERROR_CHECK(esp_cam_sensor_ioctl(s_sensor, ESP_CAM_SENSOR_IOC_S_STREAM, &on));
    ESP_LOGI(TAG, "sensor %s streaming %s", s_sensor->name, fmt->name);
}

void init()
{
    esp_ldo_channel_config_t ldo = {};
    ldo.chan_id = CONFIG_APP_CAM_LDO_CHANNEL;
    ldo.voltage_mv = CONFIG_APP_CAM_LDO_MV;
    ESP_ERROR_CHECK(esp_ldo_acquire_channel(&ldo, &s_ldo));   // MIPI PHY supply

    sensor_init();

    esp_cam_ctlr_csi_config_t csi = {};
    csi.ctlr_id = 0;
    csi.clk_src = MIPI_CSI_PHY_CLK_SRC_DEFAULT;
    csi.h_res = W;
    csi.v_res = H;
    csi.lane_bit_rate_mbps = CONFIG_APP_CAM_LANE_MBPS;
    csi.input_data_color_type = CAM_CTLR_COLOR_RAW8;
    csi.output_data_color_type = CAM_CTLR_COLOR_RGB888;
    csi.data_lane_num = 2;
    csi.byte_swap_en = false;
    csi.queue_items = 1;
    ESP_ERROR_CHECK(esp_cam_new_csi_ctlr(&csi, &s_cam));

    esp_cam_ctlr_evt_cbs_t cbs = {};
    cbs.on_get_new_trans = on_get_new_trans;
    cbs.on_trans_finished = on_trans_finished;
    ESP_ERROR_CHECK(esp_cam_ctlr_register_event_callbacks(s_cam, &cbs, nullptr));
    ESP_ERROR_CHECK(esp_cam_ctlr_enable(s_cam));

    esp_isp_processor_cfg_t ispc = {};
    ispc.clk_hz = 80 * 1000 * 1000;
    ispc.input_data_source = ISP_INPUT_DATA_SOURCE_CSI;
    ispc.input_data_color_type = ISP_COLOR_RAW8;
    ispc.output_data_color_type = ISP_COLOR_RGB888;
    ispc.has_line_start_packet = false;
    ispc.has_line_end_packet = false;
    ispc.h_res = W;
    ispc.v_res = H;
    ESP_ERROR_CHECK(esp_isp_new_processor(&ispc, &s_isp));
    ESP_ERROR_CHECK(esp_isp_enable(s_isp));

    s_frame = (uint8_t *)esp_cam_ctlr_alloc_buffer(s_cam, FRAME_BYTES, MALLOC_CAP_SPIRAM);
    if (!s_frame) {
        ESP_LOGE(TAG, "no PSRAM for a %u byte frame", (unsigned)FRAME_BYTES);
        abort();
    }
    ESP_ERROR_CHECK(esp_cam_ctlr_start(s_cam));
    ESP_LOGI(TAG, "camera %dx%d RGB888 running; %d ms for the exposure to settle", W, H, CONFIG_APP_CAM_WARMUP_MS);
    vTaskDelay(pdMS_TO_TICKS(CONFIG_APP_CAM_WARMUP_MS));
}

bool capture(dl::image::img_t &img, int timeout_ms)
{
    esp_cam_ctlr_trans_t trans = {};
    trans.buffer = s_frame;
    trans.buflen = FRAME_BYTES;
    esp_err_t err = esp_cam_ctlr_receive(s_cam, &trans, timeout_ms);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "no frame within %d ms (%s)", timeout_ms, esp_err_to_name(err));
        return false;
    }
    if (trans.received_size && trans.received_size != FRAME_BYTES) {
        ESP_LOGW(TAG, "short frame: %u of %u bytes", (unsigned)trans.received_size, (unsigned)FRAME_BYTES);
        return false;
    }
    // DMA wrote PSRAM behind the cache: drop stale cache lines before the CPU reads the pixels
    esp_cache_msync(s_frame, FRAME_BYTES, ESP_CACHE_MSYNC_FLAG_DIR_M2C);
    img.data = s_frame;
    img.width = W;
    img.height = H;
#if CONFIG_APP_CAM_BGR
    img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_BGR888;
#else
    img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888;
#endif
    return true;
}

void deinit()
{
    if (s_cam) {
        esp_cam_ctlr_stop(s_cam);
        esp_cam_ctlr_disable(s_cam);
        esp_cam_ctlr_del(s_cam);
        s_cam = nullptr;
    }
    if (s_isp) {
        esp_isp_disable(s_isp);
        esp_isp_del_processor(s_isp);
        s_isp = nullptr;
    }
    if (s_sensor) {
        int off = 0;
        esp_cam_sensor_ioctl(s_sensor, ESP_CAM_SENSOR_IOC_S_STREAM, &off);
        esp_cam_sensor_del_dev(s_sensor);
        s_sensor = nullptr;
    }
    if (s_sccb) {
        esp_sccb_del_i2c_io(s_sccb);
        s_sccb = nullptr;
    }
    if (s_i2c) {
        i2c_del_master_bus(s_i2c);
        s_i2c = nullptr;
    }
    if (s_ldo) {
        esp_ldo_release_channel(s_ldo);
        s_ldo = nullptr;
    }
}

} // namespace camera
