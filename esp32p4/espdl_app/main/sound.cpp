#include "sound.hpp"
#include "driver/i2s_std.h"
#include "esp_log.h"
#include "sdkconfig.h"
#include <cstdio>
#include <cstring>
#include <vector>

namespace sound {

static const char *TAG = "sound";
static const size_t CHUNK = 4096;

struct WavInfo {
    uint16_t channels = 0;
    uint32_t rate = 0;
    uint16_t bits = 0;
    long data_offset = 0;
    uint32_t data_size = 0;
};

static uint32_t le32(const uint8_t *p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
static uint16_t le16(const uint8_t *p) { return p[0] | (p[1] << 8); }

static bool parse_wav(FILE *f, WavInfo &info)
{
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
        ESP_LOGE(TAG, "not a WAV");
        return false;
    }
    uint8_t chunk[8];
    while (fread(chunk, 1, 8, f) == 8) {
        uint32_t size = le32(chunk + 4);
        if (!memcmp(chunk, "fmt ", 4)) {
            std::vector<uint8_t> fmt(size);
            if (fread(fmt.data(), 1, size, f) != size || size < 16) {
                return false;
            }
            uint16_t audio_format = le16(fmt.data());
            info.channels = le16(fmt.data() + 2);
            info.rate = le32(fmt.data() + 4);
            info.bits = le16(fmt.data() + 14);
            if (audio_format != 1 || info.bits != 16) {
                ESP_LOGE(TAG, "need PCM 16-bit WAV (got format %u, %u bits)", audio_format, info.bits);
                return false;
            }
        } else if (!memcmp(chunk, "data", 4)) {
            info.data_offset = ftell(f);
            info.data_size = size;
            return info.channels > 0;
        } else {
            fseek(f, size + (size & 1), SEEK_CUR);
        }
    }
    ESP_LOGE(TAG, "no data chunk");
    return false;
}

bool play_wav(const char *path, const std::function<void()> &on_chunk)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        ESP_LOGE(TAG, "cannot open %s", path);
        return false;
    }
    WavInfo info;
    if (!parse_wav(f, info)) {
        fclose(f);
        return false;
    }
    fseek(f, info.data_offset, SEEK_SET);

    i2s_chan_handle_t tx = nullptr;
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);   // I2S0 is the PDM mic
    chan_cfg.auto_clear = true;
    esp_err_t err = i2s_new_channel(&chan_cfg, &tx, nullptr);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2s_new_channel: %s", esp_err_to_name(err));
        fclose(f);
        return false;
    }
    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(info.rate),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
            I2S_DATA_BIT_WIDTH_16BIT, info.channels == 2 ? I2S_SLOT_MODE_STEREO : I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = (gpio_num_t)CONFIG_APP_I2S_BCLK_PIN,
            .ws = (gpio_num_t)CONFIG_APP_I2S_LRCLK_PIN,
            .dout = (gpio_num_t)CONFIG_APP_I2S_DOUT_PIN,
            .din = I2S_GPIO_UNUSED,
            .invert_flags = {.mclk_inv = false, .bclk_inv = false, .ws_inv = false},
        },
    };
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_BOTH;   // mono clip on both DAC channels
    bool ok = true;
    if ((err = i2s_channel_init_std_mode(tx, &std_cfg)) != ESP_OK || (err = i2s_channel_enable(tx)) != ESP_OK) {
        ESP_LOGE(TAG, "i2s init: %s", esp_err_to_name(err));
        ok = false;
    } else {
        std::vector<uint8_t> buf(CHUNK);
        uint32_t remaining = info.data_size;
        while (remaining > 0) {
            size_t want = remaining < CHUNK ? remaining : CHUNK;
            size_t n = fread(buf.data(), 1, want, f);
            if (n == 0) {
                break;
            }
            size_t written = 0;
            if (i2s_channel_write(tx, buf.data(), n, &written, 1000) != ESP_OK) {
                ESP_LOGW(TAG, "i2s write timed out");
                ok = false;
                break;
            }
            remaining -= n;
            if (on_chunk) {
                on_chunk();
            }
        }
        std::vector<uint8_t> silence(2000, 0);   // let the DMA drain before tearing the channel down
        size_t written = 0;
        i2s_channel_write(tx, silence.data(), silence.size(), &written, 500);
        i2s_channel_disable(tx);
    }
    i2s_del_channel(tx);
    fclose(f);
    return ok;
}

} // namespace sound
