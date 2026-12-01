# ESP-IDF project: PIR camera with the fine-tuned YOLOv8n running on ESP-DL (see ../README.md, "Custom model").
cmake_minimum_required(VERSION 3.16)

add_compile_options(-fdiagnostics-color=always)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(animal_scarer)
