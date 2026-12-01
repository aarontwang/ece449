#include "rules.hpp"
#include <cstdio>

namespace rules {

Verdict decide(const std::list<dl::detect::result_t> &results, int width, int height, int person_class,
               float human_thr, float min_area, float animal_thr)
{
    const float frame_area = (float)width * (float)height;
    float person = 0.f, plush = 0.f;
    for (const auto &r : results) {
        if (r.category == person_class) {
            float area = (float)(r.box[2] - r.box[0]) * (float)(r.box[3] - r.box[1]) / frame_area;
            if (area >= min_area && r.score > person) {
                person = r.score;
            }
        } else if (r.score > plush) {
            plush = r.score;
        }
    }
    if (person >= human_thr) {
        return {"human", person, plush};
    }
    if (plush >= animal_thr) {
        return {"stuffed_animal", person, plush};
    }
    return {"nothing", person, plush};
}

std::string describe(const std::list<dl::detect::result_t> &results, const char *const *names, int n_names)
{
    if (results.empty()) {
        return "no boxes";
    }
    std::string out;
    char buf[64];
    for (const auto &r : results) {
        if (!out.empty()) {
            out += ", ";
        }
        if (r.category >= 0 && r.category < n_names) {
            snprintf(buf, sizeof(buf), "%s %.2f", names[r.category], r.score);
        } else {
            snprintf(buf, sizeof(buf), "class %d %.2f", r.category, r.score);
        }
        out += buf;
    }
    return out;
}

} // namespace rules
