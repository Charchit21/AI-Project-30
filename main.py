import numpy as np
from PIL import Image

H, W = 240, 200
yy, xx = np.ogrid[:H, :W]

photo = np.full((H, W, 3), (225, 218, 204), dtype=np.uint8)
shoulders = ((xx - 100) / 68) ** 2 + ((yy - 205) / 55) ** 2 <= 1.0
head = ((xx - 100) / 36) ** 2 + ((yy - 105) / 44) ** 2 <= 1.0
face_mask = ((xx - 100) / 24) ** 2 + ((yy - 108) / 28) ** 2 <= 1.0

photo[shoulders] = (54, 78, 122)   
photo[head] = (214, 172, 140)       
photo[face_mask] = (228, 184, 152)  

raw_matte = np.zeros((H, W), dtype=np.float32)
raw_matte[shoulders | head] = 0.92
halo = (((xx - 100) / 42) ** 2 + ((yy - 105) / 50) ** 2 <= 1.0) & (~head)
raw_matte[halo] = 0.45
raw_matte[18:30, 15:28] = 0.88
raw_matte[185:195, 95:108] = 0.10

blue_card = np.zeros((H, W, 3), dtype=np.uint8)
blue_card[:, :] = (32, 98, 196)


def connected_components(binary_mask: np.ndarray) -> list[np.ndarray]:
    """4-connected component labeling using pure NumPy/Python BFS."""
    h, w = binary_mask.shape
    visited = np.zeros((h, w), dtype=bool)
    components = []

    for r in range(h):
        for c in range(w):
            if binary_mask[r, c] and not visited[r, c]:
                coords = []
                stack = [(r, c)]
                visited[r, c] = True
                while stack:
                    cr, cc = stack.pop()
                    coords.append((cr, cc))
                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                        if 0 <= nr < h and 0 <= nc < w and binary_mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            stack.append((nr, nc))
                comp = np.zeros((h, w), dtype=bool)
                rr, cc = zip(*coords)
                comp[rr, cc] = True
                components.append(comp)
    return components


def fill_interior_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    outside = np.zeros((h, w), dtype=bool)
    stack = []

    for r in range(h):
        for c in (0, w - 1):
            if not mask[r, c] and not outside[r, c]:
                outside[r, c] = True
                stack.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if not mask[r, c] and not outside[r, c]:
                outside[r, c] = True
                stack.append((r, c))

    while stack:
        cr, cc = stack.pop()
        for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
            if 0 <= nr < h and 0 <= nc < w and not mask[nr, nc] and not outside[nr, nc]:
                outside[nr, nc] = True
                stack.append((nr, nc))

    return ~outside


print("PART 1: Matte pixel counts")
SURE_LOW, SURE_HIGH = 0.2, 0.8
room_pixels = int(np.sum(raw_matte < SURE_LOW))
sure_pixels = int(np.sum(raw_matte >= SURE_HIGH))
unsure_pixels = int(np.sum((raw_matte >= SURE_LOW) & (raw_matte < SURE_HIGH)))
print(f"  Sure (>= {SURE_HIGH}): {sure_pixels} | Unsure: {unsure_pixels} | Room (< {SURE_LOW}): {room_pixels}")


print("\nPART 2: Cleaning the matte")
fg_binary = raw_matte >= 0.5
components = connected_components(fg_binary)
biggest_patch = max(components, key=lambda m: int(m.sum())) if components else fg_binary
cleaned_mask = fill_interior_holes(biggest_patch)
cleaned_matte = cleaned_mask.astype(np.float32)
print(f"  Components found: {len(components)} | Biggest patch: {int(biggest_patch.sum())} px | After hole fill: {int(cleaned_mask.sum())} px")


print("\nPART 3: Blending onto blue ID card")
alpha_clean = cleaned_matte[:, :, None]
id_card_clean = (photo * alpha_clean + blue_card * (1.0 - alpha_clean)).astype(np.uint8)
Image.fromarray(id_card_clean, mode="RGB").save("id_card_clean.png")
print("  Saved id_card_clean.png")


print("\nPART 4: Face comparison (raw vs. cleaned matte)")
alpha_raw = raw_matte[:, :, None]
id_card_raw = (photo * alpha_raw + blue_card * (1.0 - alpha_raw)).astype(np.uint8)
Image.fromarray(id_card_raw, mode="RGB").save("id_card_raw.png")

face_raw = id_card_raw[face_mask].astype(np.float32)
face_clean = id_card_clean[face_mask].astype(np.float32)
face_orig = photo[face_mask].astype(np.float32)

raw_ghost_diff = float(np.mean(np.abs(face_raw - face_orig)))
clean_ghost_diff = float(np.mean(np.abs(face_clean - face_orig)))
raw_unsure_in_face = int(np.sum((raw_matte[face_mask] >= SURE_LOW) & (raw_matte[face_mask] < SURE_HIGH)))

print(f"  Unsure pixels inside face (raw): {raw_unsure_in_face}")
print(f"  Mean face color shift vs. original -> Raw: {raw_ghost_diff:.2f} | Cleaned: {clean_ghost_diff:.2f}")