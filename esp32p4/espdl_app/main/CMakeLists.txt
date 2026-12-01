idf_component_register(
    SRCS "app_main.cpp" "camera.cpp" "detector.cpp" "rules.cpp" "servo.cpp" "sound.cpp" "storage.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp-dl esp_cam_sensor
             esp_driver_cam esp_driver_isp esp_driver_i2c esp_driver_gpio esp_driver_ledc esp_driver_i2s
             esp_driver_sdmmc sdmmc fatfs wear_levelling nvs_flash vfs esp_mm esp_timer esp_partition)

# ---- model: the raw .espdl written by `python export_espdl.py` goes into the `model` partition at `idf.py flash`
set(model_file ${CMAKE_CURRENT_SOURCE_DIR}/../model/animal_detect.espdl)
if(EXISTS ${model_file})
    esptool_py_flash_to_partition(flash "model" ${model_file})
    # `idf.py model-flash` writes only the model (after re-running export_espdl.py), like `app-flash`
    add_custom_target(animal_model DEPENDS ${model_file})
    esptool_py_custom_target(model-flash model "animal_model")
    esptool_py_flash_to_partition(model-flash "model" ${model_file})
else()
    message(WARNING "no model at ${model_file}: run `python export_espdl.py --weights <best.pt>` first; "
                    "the app will boot but detection is disabled")
endif()

# ---- storage: FAT image with the sound clips (esp32p4/sounds/*.wav -> /flash/sounds/*.wav), flashed with the app.
# Photos saved to /flash/images when no TF card is present live on the same partition, so `idf.py flash`
# erases them; `idf.py app-flash` leaves the storage partition alone.
set(fat_root ${CMAKE_BINARY_DIR}/fatfs_root)
file(REMOVE_RECURSE ${fat_root})
file(MAKE_DIRECTORY ${fat_root}/sounds ${fat_root}/images)
file(GLOB wavs ${CMAKE_CURRENT_SOURCE_DIR}/../../sounds/*.wav)
file(COPY ${wavs} DESTINATION ${fat_root}/sounds)
file(WRITE ${fat_root}/images/.keep "")
fatfs_create_spiflash_image(storage ${fat_root} FLASH_IN_PROJECT)
