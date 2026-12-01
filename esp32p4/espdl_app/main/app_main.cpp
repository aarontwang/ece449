/* PIR-triggered camera for the FireBeetle 2 ESP32-P4 AI kit with the fine-tuned YOLOv8n on ESP-DL.
 * Native ESP-IDF port of ../app.py (which runs the firmware's fixed COCO model under MicroPython).
 *
 * Per PIR trigger:  LED on -> capture (RGB888 frame) -> AnimalDetector -> rules::decide
 *   -> "stuffed_animal": servo sweeps + light flashes while N_SOUNDS clips play; otherwise stay quiet
 *   -> boxes drawn, JPEG encoded in hardware, saved to /sdcard/images (TF card) or /flash/images
 *   -> cooldown, wait for the PIR to drop, lights off
 * Photo names: result_b<boot>_<uptime s>_<label>_p<person>_a<plush>.jpg (no battery clock on the board).
 * Test mode (scare on every trigger): CONFIG_APP_SCARE_ALWAYS or a file `scare_always` on the card / flash.
 */
#include "camera.hpp"
#include "detector.hpp"
#include "dl_image_draw.hpp"
#include "dl_image_jpeg.hpp"
#include "driver/gpio.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "model_meta.h"
#include "rules.hpp"
#include "sdkconfig.h"
#include "servo.hpp"
#include "sound.hpp"
#include "storage.hpp"
#include <cstdio>
#include <string>
#include <vector>

static const char *TAG = "app";

// ------------------------------------------------------------------ behaviour (Kconfig; same meaning as app.py)
static const float HUMAN_THRESHOLD = CONFIG_APP_HUMAN_THRESHOLD_PCT / 100.f;
static const float MIN_AREA = CONFIG_APP_MIN_AREA_PCT10 / 1000.f;
static const float ANIMAL_THRESHOLD = CONFIG_APP_ANIMAL_THRESHOLD_PCT / 100.f;
static const float NMS_THRESHOLD = CONFIG_APP_NMS_THRESHOLD_PCT / 100.f;
static const int N_SOUNDS = CONFIG_APP_N_SOUNDS;
static const int COOLDOWN_S = CONFIG_APP_COOLDOWN_S;
static const int REST_ANGLE = 0;
static const int SETTLE_MS = 1500;
static const int STEP_MS = 1000;
static const int SWEEPS[2][4] = {{-90, 0, 90, 0}, {90, 0, -90, 0}};
static const int CAPTURE_TRIES = 5;
static const size_t MIN_FREE_KB = 300;

static const gpio_num_t PIR = (gpio_num_t)CONFIG_APP_PIR_PIN;
static const gpio_num_t LED = (gpio_num_t)CONFIG_APP_LED_PIN;
static const gpio_num_t LIGHT = (gpio_num_t)CONFIG_APP_LIGHT_PIN;

#ifdef CONFIG_APP_SCARE_ALWAYS
static bool s_scare_always = true;
#else
static bool s_scare_always = false;
#endif
static uint32_t s_boot = 0;
static int s_sweep_n = 0;
static std::vector<std::string> s_sounds;

static void lights(bool on)
{
    gpio_set_level(LED, on);
    gpio_set_level(LIGHT, on);
}

static void wait_for(gpio_num_t pin, int level)
{
    while (gpio_get_level(pin) != level) {
        vTaskDelay(pdMS_TO_TICKS(50));
    }
}

static int64_t now_ms() { return esp_timer_get_time() / 1000; }

static void servo_rest()
{
    servo::angle(REST_ANGLE);
    vTaskDelay(pdMS_TO_TICKS(SETTLE_MS));
    servo::detach();
}

// Cooperative servo + light stepper: tick() runs between audio chunks (sound::play_wav) and from idle().
struct Sweep {
    const int *positions;
    int n, i = 0;
    int64_t t = now_ms();
    Sweep(const int *p, int n) : positions(p), n(n) { apply(); }
    void apply()
    {
        servo::angle(positions[i % n]);
        gpio_set_level(LIGHT, (i % 2) == 0);
    }
    void tick()
    {
        if (now_ms() - t >= STEP_MS) {
            t += STEP_MS;
            i++;
            apply();
        }
    }
    void idle(int ms)
    {
        int64_t end = now_ms() + ms;
        while (now_ms() < end) {
            tick();
            vTaskDelay(pdMS_TO_TICKS(20));
        }
    }
};

static void scare()
{
    const int *positions = SWEEPS[s_sweep_n % 2];
    s_sweep_n++;
    ESP_LOGI(TAG, "servo sweep starting toward %+d", positions[0]);
    storage::sd_present();                     // (re)mount / drop the TF card before looking for sounds on it
    std::vector<std::string> sounds = storage::find_sounds();
    if (sounds.empty()) {
        sounds = s_sounds;                     // card pulled between runs -> the flash copies, if any
    }
    Sweep sweep(positions, 4);
    if (sounds.empty()) {
        sweep.idle(3000);
    }
    for (int k = 0; k < N_SOUNDS && !sounds.empty(); k++) {
        const std::string &clip = sounds[esp_random() % sounds.size()];
        if (!sound::play_wav(clip.c_str(), [&] { sweep.tick(); })) {   // bad WAV / no DAC: still finish the sweep
            sweep.idle(3000);
            break;
        }
    }
    servo_rest();
    gpio_set_level(LIGHT, 0);
}

static std::string save_annotated(dl::image::img_t &img, const std::list<dl::detect::result_t> &results,
                                  const rules::Verdict &v)
{
    for (const auto &r : results) {
        bool person = r.category == MODEL_PERSON_CLASS_ID;
        dl::image::draw_hollow_rectangle(img, r.box[0], r.box[1], r.box[2], r.box[3],
                                         person ? std::vector<uint8_t>{0, 0, 255} : std::vector<uint8_t>{255, 0, 0}, 2);
    }
    dl::image::jpeg_img_t jpeg = dl::image::hw_encode_jpeg(img, 80);
    if (!jpeg.data) {
        return "(jpeg encode failed)";
    }
    char name[96];
    snprintf(name, sizeof(name), "result_b%04lu_%07lld_%s_p%.2f_a%.2f.jpg", (unsigned long)s_boot,
             (long long)(now_ms() / 1000), v.label, v.person, v.plush);
    std::string result;
    for (int attempt = 0; attempt < 2; attempt++) {
        std::string dir = storage::image_dir();      // card if in right now, else flash; retried on the flash
        bool on_flash = dir.rfind(storage::FLASH_ROOT, 0) == 0;
        if (on_flash) {
            storage::prune_flash_images(CONFIG_APP_MAX_FLASH_IMAGES);
            if (storage::free_kb(storage::FLASH_ROOT) < MIN_FREE_KB) {
                result = "(skipped: only " + std::to_string(storage::free_kb(storage::FLASH_ROOT)) + " KB free on flash)";
                break;
            }
        }
        std::string path = dir + "/" + name;
        if (dl::image::write_jpeg(jpeg, path.c_str()) == ESP_OK) {
            result = path;
            break;
        }
        ESP_LOGW(TAG, "write to %s failed%s", path.c_str(), on_flash ? "" : "; saving to the flash");
        if (on_flash) {
            result = "(write failed)";
            break;
        }
        storage::sd_present();   // drops the dead card so image_dir() falls back to the flash
    }
    heap_caps_free(jpeg.data);
    return result;
}

extern "C" void app_main(void)
{
    gpio_config_t io = {};
    io.pin_bit_mask = (1ULL << LED) | (1ULL << LIGHT);
    io.mode = GPIO_MODE_OUTPUT;
    ESP_ERROR_CHECK(gpio_config(&io));
    lights(false);
    io = {};
    io.pin_bit_mask = 1ULL << PIR;
    io.mode = GPIO_MODE_INPUT;
    io.pull_down_en = GPIO_PULLDOWN_ENABLE;
    ESP_ERROR_CHECK(gpio_config(&io));

    servo::init(CONFIG_APP_SERVO_PIN);
    servo_rest();
    ESP_LOGI(TAG, "servo at rest (%+d)", REST_ANGLE);

    storage::init();
    s_boot = storage::next_boot_number();
    s_sounds = storage::find_sounds();
    if (storage::flag_present("scare_always")) {
        s_scare_always = true;
    }
    ESP_LOGI(TAG, "boot #%lu  human>=%.2f (area>=%.3f)  animal>=%.2f  sounds=%d x %d files", (unsigned long)s_boot,
             HUMAN_THRESHOLD, MIN_AREA, ANIMAL_THRESHOLD, N_SOUNDS, (int)s_sounds.size());
    for (const auto &s : s_sounds) {
        ESP_LOGI(TAG, "  %s", s.c_str());
    }
    if (s_sounds.empty()) {
        ESP_LOGW(TAG, "no .wav found in /sdcard/sounds or /flash/sounds; the scare will be servo-only");
    }

    // The model is loaded before the camera so a bad flash is reported with the camera still off.
    float score_floor = HUMAN_THRESHOLD < ANIMAL_THRESHOLD ? HUMAN_THRESHOLD : ANIMAL_THRESHOLD;
    AnimalDetector *detector = new AnimalDetector(score_floor, NMS_THRESHOLD, CONFIG_APP_TOP_K);
    if (!detector->loaded()) {
        ESP_LOGE(TAG, "detector unavailable: every trigger will be logged as 'nothing'%s",
                 s_scare_always ? " (test mode still scares)" : "");
    } else {
#if CONFIG_APP_MODEL_SELFTEST
        detector->self_test();
#endif
        detector->print_info();
    }

    camera::init();
    dl::image::img_t frame = {};
    if (detector->loaded() && camera::capture(frame)) {   // warm-up pass: first run allocates the arenas
        int64_t t0 = now_ms();
        auto &res = detector->run(frame);
        ESP_LOGI(TAG, "warm-up detection: %lld ms, %s", (long long)(now_ms() - t0),
                 rules::describe(res, MODEL_CLASS_NAMES, MODEL_NUM_CLASSES).c_str());
    }
    ESP_LOGI(TAG, "ready -- %s", s_scare_always ? "TEST MODE: scaring on every trigger" : "normal detection");

    while (true) {
        wait_for(PIR, 1);
        ESP_LOGI(TAG, "motion");
        gpio_set_level(LED, 1);                 // indicator only; the external light stays off for the photo

        int64_t t0 = now_ms();
        bool got = false;
        for (int attempt = 1; attempt <= CAPTURE_TRIES && !got; attempt++) {
            got = camera::capture(frame);
            if (!got) {
                ESP_LOGW(TAG, "bad frame (try %d/%d)", attempt, CAPTURE_TRIES);
                vTaskDelay(pdMS_TO_TICKS(300));
            }
        }
        if (!got) {
            ESP_LOGE(TAG, "capture failed; skipping this trigger");
            vTaskDelay(pdMS_TO_TICKS(1000));
            wait_for(PIR, 0);
            lights(false);
            continue;
        }
        std::list<dl::detect::result_t> empty;
        std::list<dl::detect::result_t> &results = detector->loaded() ? detector->run(frame) : empty;
        rules::Verdict v = rules::decide(results, frame.width, frame.height, MODEL_PERSON_CLASS_ID, HUMAN_THRESHOLD,
                                         MIN_AREA, ANIMAL_THRESHOLD);
        ESP_LOGI(TAG, "%s  (person %.2f, plush %.2f, %lld ms)  boxes: %s", v.label, v.person, v.plush,
                 (long long)(now_ms() - t0), rules::describe(results, MODEL_CLASS_NAMES, MODEL_NUM_CLASSES).c_str());

        if (!strcmp(v.label, "stuffed_animal")) {
            ESP_LOGI(TAG, "Kachow");
            scare();
        } else if (s_scare_always) {
            ESP_LOGI(TAG, "Kachow (test mode: classified %s, scaring anyway)", v.label);
            scare();
        } else {
            ESP_LOGI(TAG, "staying quiet");
        }

        ESP_LOGI(TAG, "saved %s", save_annotated(frame, results, v).c_str());

        vTaskDelay(pdMS_TO_TICKS(COOLDOWN_S * 1000));   // ignore the PIR for a while after a trigger
        wait_for(PIR, 0);
        lights(false);
        ESP_LOGI(TAG, "motion stopped");
    }
}
