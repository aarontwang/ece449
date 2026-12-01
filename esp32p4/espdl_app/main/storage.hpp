// TF card (hot-swappable) + flash FAT partition: where sounds come from and photos go (port of the
// sd_dir()/find_sounds()/_write_photo() parts of ../app.py).
#pragma once
#include <string>
#include <vector>

namespace storage {

constexpr const char *SD_ROOT = "/sdcard";
constexpr const char *FLASH_ROOT = "/flash";

void init();                         // mounts the flash `storage` partition, tries the TF card once
bool sd_present();                   // re-checks (mounts a newly inserted card, drops one that was pulled)
std::vector<std::string> find_sounds();            // /sdcard/sounds/*.wav first, then /flash/sounds/*.wav
bool flag_present(const char *name);               // a file named `name` in the root of either filesystem
std::string image_dir();                           // /sdcard/images if a card is in right now, else /flash/images
void prune_flash_images(int keep);                 // keep only the newest `keep`-1 photos on the flash
size_t free_kb(const char *root);
uint32_t next_boot_number();                       // NVS boot counter, used in photo names (no battery clock)

} // namespace storage
