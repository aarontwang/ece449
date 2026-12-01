#include "servo.hpp"
#include "driver/ledc.h"
#include "esp_log.h"

namespace servo {

static const char *TAG = "servo";
static const bool INVERT = true;             // same as servo.py: flip if the bird swings the wrong way
static const int FREQ_HZ = 50;
static const int MIN_US = 500, MAX_US = 2500;
static const int MIN_ANGLE = -90, MAX_ANGLE = 90;
static const ledc_timer_bit_t RES = LEDC_TIMER_14_BIT;   // 16384 steps over the 20 ms period: 1.2 us per step
static const ledc_mode_t MODE = LEDC_LOW_SPEED_MODE;
static const ledc_timer_t TIMER = LEDC_TIMER_0;
static const ledc_channel_t CHANNEL = LEDC_CHANNEL_0;
static bool s_ready = false;

void init(int pin)
{
    ledc_timer_config_t timer = {};
    timer.speed_mode = MODE;
    timer.duty_resolution = RES;
    timer.timer_num = TIMER;
    timer.freq_hz = FREQ_HZ;
    timer.clk_cfg = LEDC_AUTO_CLK;
    ESP_ERROR_CHECK(ledc_timer_config(&timer));

    ledc_channel_config_t ch = {};
    ch.gpio_num = pin;
    ch.speed_mode = MODE;
    ch.channel = CHANNEL;
    ch.timer_sel = TIMER;
    ch.duty = 0;
    ch.hpoint = 0;
    ESP_ERROR_CHECK(ledc_channel_config(&ch));
    s_ready = true;
    ESP_LOGI(TAG, "servo on GPIO %d", pin);
}

void angle(int deg)
{
    if (!s_ready) {
        return;
    }
    if (INVERT) {
        deg = -deg;
    }
    if (deg < MIN_ANGLE) deg = MIN_ANGLE;
    if (deg > MAX_ANGLE) deg = MAX_ANGLE;
    float us = MIN_US + (float)(deg - MIN_ANGLE) * (MAX_US - MIN_US) / (float)(MAX_ANGLE - MIN_ANGLE);
    uint32_t duty = (uint32_t)(us * (1 << RES) / (1000000.f / FREQ_HZ));
    ledc_set_duty(MODE, CHANNEL, duty);
    ledc_update_duty(MODE, CHANNEL);
}

void detach()
{
    if (!s_ready) {
        return;
    }
    ledc_set_duty(MODE, CHANNEL, 0);
    ledc_update_duty(MODE, CHANNEL);
}

} // namespace servo
