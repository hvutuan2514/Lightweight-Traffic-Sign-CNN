"""GTSRB class names (index = label 0..42) and the standard class groups.

The groups follow the GTSRB benchmark paper (Stallkamp et al., 2012) and are
used in the error analysis, e.g. "how many speed-limit errors are another
speed limit?".
"""

CLASS_NAMES = (
    "Speed limit (20 km/h)",                        # 0
    "Speed limit (30 km/h)",                        # 1
    "Speed limit (50 km/h)",                        # 2
    "Speed limit (60 km/h)",                        # 3
    "Speed limit (70 km/h)",                        # 4
    "Speed limit (80 km/h)",                        # 5
    "End of speed limit (80 km/h)",                 # 6
    "Speed limit (100 km/h)",                       # 7
    "Speed limit (120 km/h)",                       # 8
    "No passing",                                   # 9
    "No passing for vehicles over 3.5 t",           # 10
    "Right-of-way at the next intersection",        # 11
    "Priority road",                                # 12
    "Yield",                                        # 13
    "Stop",                                         # 14
    "No vehicles",                                  # 15
    "Vehicles over 3.5 t prohibited",               # 16
    "No entry",                                     # 17
    "General caution",                              # 18
    "Dangerous curve to the left",                  # 19
    "Dangerous curve to the right",                 # 20
    "Double curve",                                 # 21
    "Bumpy road",                                   # 22
    "Slippery road",                                # 23
    "Road narrows on the right",                    # 24
    "Road work",                                    # 25
    "Traffic signals",                              # 26
    "Pedestrians",                                  # 27
    "Children crossing",                            # 28
    "Bicycles crossing",                            # 29
    "Beware of ice/snow",                           # 30
    "Wild animals crossing",                        # 31
    "End of all speed and passing limits",          # 32
    "Turn right ahead",                             # 33
    "Turn left ahead",                              # 34
    "Ahead only",                                   # 35
    "Go straight or right",                         # 36
    "Go straight or left",                          # 37
    "Keep right",                                   # 38
    "Keep left",                                    # 39
    "Roundabout mandatory",                         # 40
    "End of no passing",                            # 41
    "End of no passing by vehicles over 3.5 t",     # 42
)

CLASS_GROUPS = {
    "speed limit": (0, 1, 2, 3, 4, 5, 7, 8),
    "other prohibitory": (9, 10, 15, 16),
    "derestriction": (6, 32, 41, 42),
    "mandatory": (33, 34, 35, 36, 37, 38, 39, 40),
    "danger": (11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31),
    "unique": (12, 13, 14, 17),
}

CLASS_TO_GROUP = {c: group for group, classes in CLASS_GROUPS.items() for c in classes}

assert len(CLASS_NAMES) == 43 and len(CLASS_TO_GROUP) == 43
