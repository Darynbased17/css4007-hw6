# reward - награда, когда ход заканчивается на этой клетке
# terminal - эпизод заканчивается
# slippery - ход С этой клетки может соскользнуть
FLOORS = {
    "S": {"reward": -1, "terminal": False, "slippery": False},
    ".": {"reward": -1, "terminal": False, "slippery": False},
    "M": {"reward": -3, "terminal": False, "slippery": False},
    "I": {"reward": -1, "terminal": False, "slippery": True},
    "G": {"reward": 10, "terminal": True, "slippery": False},
    "H": {"reward": -10, "terminal": True, "slippery": False},
    "D": {"reward": -2, "terminal": False, "slippery": False},
    "W": {"reward": -5, "terminal": False, "slippery": False},
}

WALL = "#"