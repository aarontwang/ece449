#include "detector.hpp"
#include "dl_detect_yolo11_postprocessor.hpp"
#include "dl_image_preprocessor.hpp"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_partition.h"
#include "fbs_loader.hpp"
#include "model_meta.h"

static const char *TAG = "detector";
static const char *PARTITION = "model";

AnimalDetector::AnimalDetector(float score_thr, float nms_thr, int top_k)
{
    m_model = nullptr;
    m_image_preprocessor = nullptr;
    m_postprocessor = nullptr;

    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, PARTITION);
    if (!part) {
        ESP_LOGE(TAG, "no '%s' partition in the partition table", PARTITION);
        return;
    }
    char magic[5] = {0};
    esp_partition_read(part, 0, magic, 4);
    if (strncmp(magic, "EDL", 3) != 0 && strncmp(magic, "PDL", 3) != 0) {
        ESP_LOGE(TAG, "'%s' partition holds no .espdl (first bytes '%s'): run export_espdl.py and flash again",
                 PARTITION, magic);
        return;
    }

    // With 32 MB PSRAM copy the ~3 MB of weights out of the flash (faster); on a small-PSRAM board run them
    // from flash (same rule as esp-dl's coco_detect).
    bool param_copy = heap_caps_get_total_size(MALLOC_CAP_SPIRAM) >= 9 * 1024 * 1024;
    m_model = new dl::Model(PARTITION, fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0, dl::MEMORY_MANAGER_GREEDY,
                            nullptr, param_copy);
    m_model->minimize();
    // input = pixel / 255, letterboxed onto a MODEL_IMGSZ square with 114-grey borders (what export_espdl.py
    // calibrated with and what ultralytics trained with)
    m_image_preprocessor = new dl::image::ImagePreprocessor(m_model, {0, 0, 0}, {255, 255, 255});
    m_image_preprocessor->enable_letterbox({114, 114, 114});
    m_postprocessor = new dl::detect::yolo11PostProcessor(
        m_model, m_image_preprocessor, score_thr, nms_thr, top_k, {{8, 8, 4, 4}, {16, 16, 8, 8}, {32, 32, 16, 16}});
    ESP_LOGI(TAG, "loaded %s (%s, %dx%d input, %d classes, person id %d, weights %s)", MODEL_FILE, MODEL_SOURCE,
             MODEL_IMGSZ, MODEL_IMGSZ, MODEL_NUM_CLASSES, MODEL_PERSON_CLASS_ID, param_copy ? "in PSRAM" : "in flash");
}

bool AnimalDetector::self_test()
{
    if (!m_model) {
        return false;
    }
    esp_err_t err = m_model->test();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "model self-test FAILED (%s): the flashed .espdl does not compute what export_espdl.py "
                      "recorded", esp_err_to_name(err));
        return false;
    }
    ESP_LOGI(TAG, "model self-test passed");
    return true;
}

void AnimalDetector::print_info()
{
    if (m_model) {
        m_model->profile_memory();
    }
}
