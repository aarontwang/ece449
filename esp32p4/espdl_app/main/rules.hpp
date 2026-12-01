// Decision rule, a port of ../rules.py (which mirrors pir_camera_animal.py on the Pi).
#pragma once
#include "dl_detect_define.hpp"
#include <list>
#include <string>

namespace rules {

struct Verdict {
    const char *label;   // "human", "stuffed_animal" or "nothing"
    float person;        // best qualifying person score
    float plush;         // best plush score
};

// A person box scoring >= human_thr and covering >= min_area of the frame -> "human" (stay quiet).
// Else any non-person box >= animal_thr -> "stuffed_animal" (scare). Else "nothing".
Verdict decide(const std::list<dl::detect::result_t> &results, int width, int height, int person_class,
               float human_thr, float min_area, float animal_thr);

// "stuffed animal 0.61, person 0.40" style summary for the log.
std::string describe(const std::list<dl::detect::result_t> &results, const char *const *names, int n_names);

} // namespace rules
