#include "storage.hpp"
#include "driver/sdmmc_host.h"
#include "esp_log.h"
#include "esp_vfs_fat.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "sd_pwr_ctrl_by_on_chip_ldo.h"
#include "sdkconfig.h"
#include "sdmmc_cmd.h"
#include "wear_levelling.h"
#include <algorithm>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace storage {

static const char *TAG = "storage";
static sdmmc_card_t *s_card = nullptr;
static sd_pwr_ctrl_handle_t s_sd_pwr = nullptr;
static wl_handle_t s_wl = WL_INVALID_HANDLE;

static bool ends_with(const std::string &s, const char *suffix)
{
    size_t n = strlen(suffix);
    if (s.size() < n) {
        return false;
    }
    std::string tail = s.substr(s.size() - n);
    std::transform(tail.begin(), tail.end(), tail.begin(), ::tolower);
    return tail == suffix;
}

static void sd_unmount()
{
    if (s_card) {
        esp_vfs_fat_sdcard_unmount(SD_ROOT, s_card);
        s_card = nullptr;
    }
}

static bool sd_mount()
{
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.max_freq_khz = SDMMC_FREQ_HIGHSPEED;
#if CONFIG_APP_SD_LDO_CHANNEL >= 0
    if (!s_sd_pwr) {
        sd_pwr_ctrl_ldo_config_t ldo = {.ldo_chan_id = CONFIG_APP_SD_LDO_CHANNEL};
        if (sd_pwr_ctrl_new_on_chip_ldo(&ldo, &s_sd_pwr) != ESP_OK) {
            ESP_LOGW(TAG, "SD LDO channel %d unavailable; trying without it", CONFIG_APP_SD_LDO_CHANNEL);
            s_sd_pwr = nullptr;
        }
    }
    host.pwr_ctrl_handle = s_sd_pwr;
#endif
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 4;
    slot.clk = (gpio_num_t)CONFIG_APP_SD_CLK_PIN;
    slot.cmd = (gpio_num_t)CONFIG_APP_SD_CMD_PIN;
    slot.d0 = (gpio_num_t)CONFIG_APP_SD_D0_PIN;
    slot.d1 = (gpio_num_t)CONFIG_APP_SD_D1_PIN;
    slot.d2 = (gpio_num_t)CONFIG_APP_SD_D2_PIN;
    slot.d3 = (gpio_num_t)CONFIG_APP_SD_D3_PIN;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;

    esp_vfs_fat_mount_config_t mount = {};
    mount.format_if_mount_failed = false;
    mount.max_files = 4;
    mount.allocation_unit_size = 16 * 1024;
    esp_err_t err = esp_vfs_fat_sdmmc_mount(SD_ROOT, &host, &slot, &mount, &s_card);
    if (err != ESP_OK) {
        s_card = nullptr;
        return false;
    }
    mkdir((std::string(SD_ROOT) + "/images").c_str(), 0775);
    ESP_LOGI(TAG, "TF card mounted at %s (%llu MB)", SD_ROOT,
             ((uint64_t)s_card->csd.capacity) * s_card->csd.sector_size / (1024 * 1024));
    return true;
}

void init()
{
    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ESP_ERROR_CHECK(nvs_flash_init());
    }
    esp_vfs_fat_mount_config_t mount = {};
    mount.format_if_mount_failed = true;
    mount.max_files = 4;
    mount.allocation_unit_size = 4096;
    err = esp_vfs_fat_spiflash_mount_rw_wl(FLASH_ROOT, "storage", &mount, &s_wl);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "flash storage partition: %s (photos/sounds on the flash unavailable)", esp_err_to_name(err));
    } else {
        mkdir((std::string(FLASH_ROOT) + "/images").c_str(), 0775);
        ESP_LOGI(TAG, "flash storage mounted at %s, %u KB free", FLASH_ROOT, (unsigned)free_kb(FLASH_ROOT));
    }
    if (!sd_mount()) {
        ESP_LOGI(TAG, "no TF card; saving up to %d photos in %s/images on the flash", CONFIG_APP_MAX_FLASH_IMAGES, FLASH_ROOT);
    }
}

bool sd_present()
{
    if (s_card) {
        DIR *d = opendir(SD_ROOT);
        if (d) {
            closedir(d);
            // opendir can succeed from the cache; a real read tells whether the card still answers
            if (sdmmc_get_status(s_card) == ESP_OK) {
                return true;
            }
        }
        ESP_LOGW(TAG, "TF card gone; saving to the flash");
        sd_unmount();
        return false;
    }
    return sd_mount();
}

std::vector<std::string> find_sounds()
{
    std::vector<std::string> out;
    for (const char *root : {SD_ROOT, FLASH_ROOT}) {
        std::string dir = std::string(root) + "/sounds";
        DIR *d = opendir(dir.c_str());
        if (!d) {
            continue;
        }
        while (dirent *e = readdir(d)) {
            std::string name = e->d_name;
            if (ends_with(name, ".wav")) {
                out.push_back(dir + "/" + name);
            }
        }
        closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool flag_present(const char *name)
{
    struct stat st;
    for (const char *root : {SD_ROOT, FLASH_ROOT}) {
        if (stat((std::string(root) + "/" + name).c_str(), &st) == 0) {
            return true;
        }
    }
    return false;
}

std::string image_dir()
{
    return std::string(sd_present() ? SD_ROOT : FLASH_ROOT) + "/images";
}

void prune_flash_images(int keep)
{
    std::string dir = std::string(FLASH_ROOT) + "/images";
    std::vector<std::string> names;
    DIR *d = opendir(dir.c_str());
    if (!d) {
        return;
    }
    while (dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (ends_with(n, ".jpg")) {
            names.push_back(n);
        }
    }
    closedir(d);
    std::sort(names.begin(), names.end());   // names sort by boot number + uptime, i.e. by capture order
    int remove_n = (int)names.size() - (keep - 1);
    for (int i = 0; i < remove_n; i++) {
        unlink((dir + "/" + names[i]).c_str());
    }
}

size_t free_kb(const char *root)
{
    struct statvfs st;
    if (statvfs(root, &st) != 0) {
        return 0;
    }
    return (size_t)((uint64_t)st.f_bsize * st.f_bavail / 1024);
}

uint32_t next_boot_number()
{
    nvs_handle_t h;
    uint32_t n = 0;
    if (nvs_open("app", NVS_READWRITE, &h) == ESP_OK) {
        nvs_get_u32(h, "boots", &n);
        n++;
        nvs_set_u32(h, "boots", n);
        nvs_commit(h);
        nvs_close(h);
    }
    return n;
}

} // namespace storage
