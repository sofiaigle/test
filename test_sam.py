import cv2
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

# ====== INSTÄLLNINGAR ======
IMAGE_PATH = "test_sam.jpg"
CHECKPOINT_PATH = "../segment-anything/segment-anything/checkpoints/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"

# Om du vill göra testet snabbare på din Mac:
RESIZE_TO = 900  # sätt t.ex. till 700 eller 512 om det går för långsamt


# ====== LÄS BILD ======
image_bgr_original = cv2.imread(IMAGE_PATH)
if image_bgr_original is None:
    raise FileNotFoundError(f"Kunde inte läsa bilden: {IMAGE_PATH}")

h0, w0 = image_bgr_original.shape[:2]

if RESIZE_TO is not None:
    scale = min(RESIZE_TO / max(h0, w0), 1.0)
    new_w = int(w0 * scale)
    new_h = int(h0 * scale)
    image_bgr = cv2.resize(image_bgr_original, (new_w, new_h))
else:
    image_bgr = image_bgr_original.copy()

image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


# ====== LADDA MODELL ======
print("Laddar modell...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
predictor = SamPredictor(sam)
predictor.set_image(image_rgb)
print("Modell laddad.")


# ====== STATE ======
points = []
labels = []
current_mask = None
window_name = "SAM klickverktyg"


def draw_overlay():
    canvas = image_bgr.copy()

    # Rita mask om den finns
    if current_mask is not None:
        color_mask = np.zeros_like(canvas)
        color_mask[:, :] = (0, 0, 255)  # röd overlay i BGR
        alpha = 0.35
        mask_uint8 = current_mask.astype(np.uint8)
        canvas = np.where(
            mask_uint8[:, :, None] == 1,
            cv2.addWeighted(canvas, 1 - alpha, color_mask, alpha, 0),
            canvas
        )

    # Rita punkter
    for (x, y), label in zip(points, labels):
        if label == 1:
            cv2.circle(canvas, (x, y), 6, (0, 255, 0), -1)  # grön positiv
            cv2.circle(canvas, (x, y), 10, (255, 255, 255), 1)
        else:
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)  # röd negativ
            cv2.line(canvas, (x - 8, y - 8), (x + 8, y + 8), (255, 255, 255), 2)
            cv2.line(canvas, (x - 8, y + 8), (x + 8, y - 8), (255, 255, 255), 2)

    # Hjälptext
    info_lines = [
        "Vansterklick = lagg till objekt",
        "Hogerklick = ta bort / bakgrund",
        "c = rensa punkter",
        "s = spara overlay + mask",
        "q = avsluta",
    ]

    y = 25
    for line in info_lines:
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
        y += 28

    cv2.imshow(window_name, canvas)


def update_mask():
    global current_mask

    if len(points) == 0:
        current_mask = None
        draw_overlay()
        return

    input_points = np.array(points)
    input_labels = np.array(labels)

    masks, scores, _ = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True,
    )

    best_idx = np.argmax(scores)
    current_mask = masks[best_idx]
    print(f"Uppdaterad mask. Score: {scores[best_idx]:.3f}")
    draw_overlay()


def mouse_callback(event, x, y, flags, param):
    global points, labels

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        labels.append(1)
        update_mask()

    elif event == cv2.EVENT_RBUTTONDOWN:
        points.append([x, y])
        labels.append(0)
        update_mask()


# ====== START UI ======
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window_name, mouse_callback)
draw_overlay()

print("Klicka i bilden. Tryck q for att avsluta.")

while True:
    key = cv2.waitKey(20) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("c"):
        points = []
        labels = []
        current_mask = None
        print("Rensade punkter.")
        draw_overlay()

    elif key == ord("s"):
        if current_mask is None:
            print("Ingen mask att spara ännu.")
            continue

        # Spara svartvit mask
        mask_img = (current_mask.astype(np.uint8)) * 255
        cv2.imwrite("saved_mask.png", mask_img)

        # Spara overlay
        overlay = image_bgr.copy()
        color_mask = np.zeros_like(overlay)
        color_mask[:, :] = (0, 0, 255)
        alpha = 0.35
        overlay = np.where(
            current_mask[:, :, None] == 1,
            cv2.addWeighted(overlay, 1 - alpha, color_mask, alpha, 0),
            overlay
        )

        # Rita punkter även på sparad bild
        for (px, py), label in zip(points, labels):
            if label == 1:
                cv2.circle(overlay, (px, py), 6, (0, 255, 0), -1)
            else:
                cv2.circle(overlay, (px, py), 6, (0, 0, 255), -1)

        cv2.imwrite("saved_overlay.png", overlay)
        print("Sparade: saved_mask.png och saved_overlay.png")

cv2.destroyAllWindows()