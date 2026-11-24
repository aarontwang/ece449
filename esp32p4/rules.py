"""Decision rule shared with pir_camera_animal.py, written in plain Python so it runs under
MicroPython on the board and under CPython on the laptop (tests/test_rules.py).

Detector results are dicts like the espdl.CocoDetector output:
    {"box": (x1, y1, x2, y2), "category": 77, "score": 0.83}
"""

# COCO class ids used by the espdl.CocoDetector (YOLO11n, 80 classes)
PERSON = 0
# A fixed COCO detector has no "raccoon plush" class: the plushes come back as teddy bear or as one
# of the animal classes (the raccoon on the board was boxed but not as 77, so it scored 0).  Any of
# these counts as a plush; furniture / bottles / laptops etc. still do not.
PLUSH_IDS = (77,                       # teddy bear
             14, 15, 16, 17, 18, 19,   # bird, cat, dog, horse, sheep, cow
             20, 21, 22, 23)           # elephant, bear, zebra, giraffe
NAMES = {0: "person", 14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
         20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 77: "teddy bear"}


def describe(results):
    """'dog 0.61, teddy bear 0.40' style summary of a result list, for the log."""
    return ", ".join("%s %.2f" % (NAMES.get(int(r["category"]), "class %d" % int(r["category"])), float(r["score"]))
                     for r in results) or "no boxes"


def decide(results, width, height, human_threshold=0.5, min_area=0.01, animal_threshold=0.3):
    """Return (label, best_person_score, best_plush_score).

    label is "human" when a person box scores >= human_threshold and covers >= min_area of
    the frame, else "stuffed_animal" when a plush box scores >= animal_threshold, else "nothing".
    """
    frame_area = float(width * height)
    person = plush = 0.0
    for r in results:
        cat, score = int(r["category"]), float(r["score"])
        if cat == PERSON:
            x1, y1, x2, y2 = r["box"]
            if (x2 - x1) * (y2 - y1) / frame_area >= min_area and score > person:
                person = score
        elif cat in PLUSH_IDS and score > plush:
            plush = score
    if person >= human_threshold:
        return "human", person, plush
    if plush >= animal_threshold:
        return "stuffed_animal", person, plush
    return "nothing", person, plush
