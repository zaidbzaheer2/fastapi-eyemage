from collections import defaultdict


class YoloDescriber:
    def __init__(self, class_names):
        self.class_names = class_names

    def summarize_counts(self, detections):
        """Count objects by class."""
        counts = defaultdict(int)
        for det in detections:
            cls_id = det["class"]
            counts[self.class_names.get(cls_id, f"class {cls_id}")] += 1
        return counts

    def generate_response(self, detections, mode="concise"):
        if not detections:
            return "No objects detected."

        if mode == "concise":
            # Just counts
            counts = self.summarize_counts(detections)
            parts = [f"{v} {k}{'s' if v > 1 else ''}" for k, v in counts.items()]
            return "I see " + ", ".join(parts) + "."

        elif mode == "detailed":
            # Group by class + summarize positions/distances
            grouped = defaultdict(list)
            for det in detections:
                cls_id = det["class"]
                name = self.class_names.get(cls_id, f"class {cls_id}")
                grouped[name].append({"pos": det["pos"], "dist": det["dist"]})

            phrases = []
            for name, objs in grouped.items():
                positions = [o["pos"] for o in objs]
                dists = [o["dist"] for o in objs]
                pos_summary = ", ".join(set(positions))
                dist_summary = ", ".join(set(dists))
                phrases.append(
                    f"{len(objs)} {name}{'s' if len(objs) > 1 else ''} ({dist_summary}, {pos_summary})"
                )

            return "There are " + "; ".join(phrases) + "."

        elif mode == "raw":
            # Your old raw verbose output
            phrases = []
            for det in detections:
                name = self.class_names.get(det["class"], f"class {det['class']}")
                phrases.append(
                    f"{name} {det['dist']} {det['pos']} (confidence {det['confidence']:.0%})"
                )
            return "Warning: " + "; ".join(phrases) + "."

        else:
            raise ValueError(f"Unknown mode: {mode}")
