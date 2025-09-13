# Path to your txt file
class_file = "test.txt"

categories = []
with open(class_file, "r", encoding="utf-8") as f:
    for line in f:
        if ":" in line:
            # split on ":", take right-hand side, strip whitespace
            category = line.split(":", 1)[1].strip()
            categories.append(category)

print("Total categories:", len(categories))
print(categories[:20])  # preview
