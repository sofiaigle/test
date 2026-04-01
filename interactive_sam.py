import cv2
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

# =========================
# INSTÄLLNINGAR
# =========================
IMAGE_PATH = "patient_1.jpg"
CHECKPOINT_PATH = "../segment-anything/segment-anything/checkpoints/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"

# Sätt lägre om det går för långsamt på din Mac
RESIZE_TO = 900


# =========================
# LÄS BILD
# =========================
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


# =========================
# LADDA MODELL
# =========================
print("Laddar modell...")
sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
predictor = SamPredictor(sam)
predictor.set_image(image_rgb)
print("Modell laddad.")


# =========================
# STATE
# =========================
points = []
labels = []
current_mask = None
last_logits = None

bbox = None
drag_start = None
drag_end = None

window_name = "SAM klickverktyg"


# =========================
# RITA OVERLAY
# =========================
def draw_overlay():
    canvas = image_bgr.copy()

    # Rita mask
    if current_mask is not None:
        color_mask = np.zeros_like(canvas)
        color_mask[:, :] = (0, 0, 255)  # röd overlay
        alpha = 0.35
        mask_uint8 = current_mask.astype(np.uint8)

        blended = cv2.addWeighted(canvas, 1 - alpha, color_mask, alpha, 0)
        canvas = np.where(mask_uint8[:, :, None] == 1, blended, canvas)

    # Rita box om den finns
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 255, 0), 2)

    # Rita box medan man drar
    if drag_start is not None and drag_end is not None:
        x0, y0 = drag_start
        x1, y1 = drag_end
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (255, 255, 0), 1)

    # Rita klickpunkter
    for (x, y), label in zip(points, labels):
        if label == 1:
            cv2.circle(canvas, (x, y), 6, (0, 255, 0), -1)
            cv2.circle(canvas, (x, y), 10, (255, 255, 255), 1)
        else:
            cv2.circle(canvas, (x, y), 6, (0, 0, 255), -1)
            cv2.line(canvas, (x - 8, y - 8), (x + 8, y + 8), (255, 255, 255), 2)
            cv2.line(canvas, (x - 8, y + 8), (x + 8, y - 8), (255, 255, 255), 2)

    cv2.imshow(window_name, canvas)


# =========================
# UPPDATERA MASK
# =========================
def update_mask():
    global current_mask, last_logits

    if len(points) == 0 and bbox is None:
        current_mask = None
        last_logits = None
        draw_overlay()
        return

    input_points = np.array(points, dtype=np.float32) if len(points) > 0 else None
    input_labels = np.array(labels, dtype=np.int32) if len(labels) > 0 else None

    box_array = None
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        box_array = np.array([x0, y0, x1, y1], dtype=np.float32)

    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        box=box_array,
        mask_input=last_logits[None, :, :] if last_logits is not None else None,
        multimask_output=False,
    )

    current_mask = masks[0]
    last_logits = logits[0]
    print(f"Uppdaterad mask. Score: {scores[0]:.3f}")
    draw_overlay()


# =========================
# MUSINTERAKTION
# =========================
def mouse_callback(event, x, y, flags, param):
    global points, labels, bbox, drag_start, drag_end, last_logits

    # Shift + vänsterklick och dra = box
    if event == cv2.EVENT_LBUTTONDOWN:
        if flags & cv2.EVENT_FLAG_SHIFTKEY:
            drag_start = (x, y)
            drag_end = (x, y)
        else:
            points.append([x, y])
            labels.append(1)
            update_mask()

    elif event == cv2.EVENT_MOUSEMOVE:
        if drag_start is not None:
            drag_end = (x, y)
            draw_overlay()

    elif event == cv2.EVENT_LBUTTONUP:
        if drag_start is not None:
            drag_end = (x, y)
            x0 = min(drag_start[0], drag_end[0])
            y0 = min(drag_start[1], drag_end[1])
            x1 = max(drag_start[0], drag_end[0])
            y1 = max(drag_start[1], drag_end[1])
            bbox = [x0, y0, x1, y1]
            drag_start = None
            drag_end = None
            last_logits = None
            print(f"Satte box: {bbox}")
            update_mask()

    elif event == cv2.EVENT_RBUTTONDOWN:
        points.append([x, y])
        labels.append(0)
        update_mask()


# =========================
# START UI
# =========================
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(window_name, mouse_callback)
draw_overlay()

print("Klicka i bilden.")
print("Vanlig vänsterklick = lägg till objekt")
print("Högerklick = ta bort / bakgrund")
print("Shift + dra med vänster mus = sätt box")
print("Tangenter: c = rensa, u = ångra senaste punkt, b = ta bort box, s = spara, q = avsluta")


while True:
    key = cv2.waitKey(20) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("c"):
        points = []
        labels = []
        current_mask = None
        last_logits = None
        bbox = None
        drag_start = None
        drag_end = None
        print("Rensade punkter och box.")
        draw_overlay()

    elif key == ord("u"):
        if len(points) > 0:
            points.pop()
            labels.pop()
            last_logits = None
            print("Tog bort senaste punkt.")
            update_mask()

    elif key == ord("b"):
        bbox = None
        last_logits = None
        print("Tog bort box.")
        update_mask()

    elif key == ord("s"):
        if current_mask is None:
            print("Ingen mask att spara ännu.")
            continue

        mask_img = (current_mask.astype(np.uint8)) * 255
        cv2.imwrite("saved_mask.png", mask_img)

        overlay = image_bgr.copy()
        color_mask = np.zeros_like(overlay)
        color_mask[:, :] = (0, 0, 255)
        alpha = 0.35
        blended = cv2.addWeighted(overlay, 1 - alpha, color_mask, alpha, 0)
        overlay = np.where(current_mask[:, :, None] == 1, blended, overlay)

        cv2.imwrite("saved_overlay.png", overlay)
        print("Sparade: saved_mask.png och saved_overlay.png")

cv2.destroyAllWindows()