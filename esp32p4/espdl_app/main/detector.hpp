// The fine-tuned YOLOv8n/YOLO11n from export_espdl.py, loaded from the `model` flash partition and run with
// ESP-DL's YOLO11 post-processor (the heads are identical: 3 scales, DFL with reg_max 16, class logits).
// Mirrors esp-dl/models/coco_detect (coco_detect::Yolo11n) with our own model and thresholds.
#pragma once
#include "dl_detect_base.hpp"

class AnimalDetector : public dl::detect::DetectImpl {
public:
    // score_thr is the lowest score that can change the verdict (min of the human/animal thresholds);
    // rules::decide applies the real thresholds per class afterwards.
    AnimalDetector(float score_thr, float nms_thr, int top_k);
    bool loaded() const { return m_model != nullptr; }
    // Replays the test vector stored in the .espdl (export_test_values); true if the flashed model is intact.
    bool self_test();
    void print_info();
};
