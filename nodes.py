import numpy as np
import torch
from collections import deque
from PIL import Image, ImageFilter, ImageChops


def snap_alpha_edge(alpha_np, solid_threshold=200, empty_threshold=10, connectivity=8):
    """
    Treat semi-transparent pixels as empty if they are adjacent to a solid pixel.
    Returns a refined binary mask (uint8 0/255).
    """
    h, w = alpha_np.shape

    solid = alpha_np >= solid_threshold
    semi = (alpha_np > empty_threshold) & (alpha_np < solid_threshold)

    refined = solid.copy()

    if connectivity == 8:
        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        ]
    else:
        neighbors = [(-1, 0), (0, -1), (0, 1), (1, 0)]

    for y in range(h):
        for x in range(w):
            if not semi[y, x]:
                continue

            # If this semi pixel touches a solid pixel → drop it
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if solid[ny, nx]:
                        refined[y, x] = False
                        break
            else:
                # Semi pixel not touching solid → keep it
                refined[y, x] = True

    return refined.astype(np.uint8) * 255


def parse_hex_color(s: str):
    s = s.strip().lstrip("#")
    if len(s) not in (6, 8):
        raise ValueError("Color must be RRGGBB or RRGGBBAA (optionally with #).")
    r = int(s[0:2], 16)
    g = int(s[2:4], 16)
    b = int(s[4:6], 16)
    a = int(s[6:8], 16) if len(s) == 8 else 255
    return r, g, b, a


def connected_components(binary_mask: np.ndarray, connectivity: int = 8):
    """
    binary_mask: bool array (H,W) where True = foreground
    returns: labels int32 (H,W), sizes list (index corresponds to label id starting at 1)
    """
    h, w = binary_mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    sizes = [0]  # dummy for label 0
    label_id = 0

    if connectivity == 8:
        nbrs = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        ]
    else:  # 4-connected
        nbrs = [(-1, 0), (0, -1), (0, 1), (1, 0)]

    for y in range(h):
        for x in range(w):
            if not binary_mask[y, x] or labels[y, x] != 0:
                continue

            label_id += 1
            q = deque([(y, x)])
            labels[y, x] = label_id
            comp_size = 0

            while q:
                cy, cx = q.popleft()
                comp_size += 1
                for dy, dx in nbrs:
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        if binary_mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = label_id
                            q.append((ny, nx))

            sizes.append(comp_size)

    return labels, sizes


def clean_islands(mask_np_u8: np.ndarray, connectivity: int = 8):
    """
    mask_np_u8: uint8 mask 0/255
    Returns cleaned uint8 mask 0/255 with islands removed (keeps largest).
    """
    fg = mask_np_u8 > 0
    labels, sizes = connected_components(fg, connectivity=connectivity)

    if len(sizes) <= 1:
        return mask_np_u8  # nothing found

    keep = np.zeros(len(sizes), dtype=bool)
    largest = int(np.argmax(sizes[1:]) + 1)  # skip label 0
    keep[largest] = True

    cleaned = keep[labels]
    return cleaned.astype(np.uint8) * 255


def tensor_to_pil_rgba(image_tensor: torch.Tensor) -> Image.Image:
    image_np = image_tensor.detach().cpu().numpy()
    image_np = np.clip(image_np, 0.0, 1.0)
    image_np = (image_np * 255.0).astype(np.uint8)

    if image_np.ndim != 3:
        raise ValueError("Expected image tensor with shape (H, W, C).")

    if image_np.shape[2] == 3:
        alpha = np.full((image_np.shape[0], image_np.shape[1], 1), 255, dtype=np.uint8)
        image_np = np.concatenate([image_np, alpha], axis=2)
    elif image_np.shape[2] != 4:
        raise ValueError("Expected image with 3 or 4 channels.")

    return Image.fromarray(image_np, mode="RGBA")


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    image_np = np.array(image).astype(np.float32) / 255.0
    return torch.from_numpy(image_np).unsqueeze(0)


def add_outline_pil(image: Image.Image, width: int, color_rgba):
    im = image.convert("RGBA")
    _, _, _, alpha = im.split()

    # 1) Binary mask from alpha (snap semi to empty near solid)
    alpha_np = np.array(alpha, dtype=np.uint8)
    mask_np = snap_alpha_edge(
        alpha_np,
        solid_threshold=200,
        empty_threshold=10,
        connectivity=8,
    )

    # 2) Remove islands / stray components (keep largest only)
    mask_np = clean_islands(mask_np, connectivity=8)

    # Apply cleaned mask back to the image (deletes islands from the actual pixels)
    im_np = np.array(im, dtype=np.uint8)
    im_np[..., 3] = np.minimum(im_np[..., 3], mask_np)
    im = Image.fromarray(im_np, mode="RGBA")

    mask = Image.fromarray(mask_np, mode="L")

    # 3) Dilate outward for outline
    if width < 1:
        return im

    dilated = mask.filter(ImageFilter.MaxFilter(size=2 * width + 1))

    # 4) Outside-only ring
    outline = ImageChops.subtract(dilated, mask)

    # 5) Colorize outline using outline as alpha
    outline_alpha = np.array(outline, dtype=np.uint8)
    outline_alpha = (outline_alpha.astype(np.uint16) * color_rgba[3] // 255).astype(np.uint8)

    outline_rgba = np.zeros((im.height, im.width, 4), dtype=np.uint8)
    outline_rgba[..., 0] = color_rgba[0]
    outline_rgba[..., 1] = color_rgba[1]
    outline_rgba[..., 2] = color_rgba[2]
    outline_rgba[..., 3] = outline_alpha
    outline_img = Image.fromarray(outline_rgba, mode="RGBA")

    return Image.alpha_composite(outline_img, im)


class OutlineAlphaSnap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "width": ("INT", {"default": 1, "min": 0, "max": 256, "step": 1}),
                "color": ("STRING", {"default": "#222222"}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply"
    CATEGORY = "Image/Outline"

    def apply(self, image, width, color):
        color_rgba = parse_hex_color(color)
        outputs = []
        for img in image:
            pil_img = tensor_to_pil_rgba(img)
            outlined = add_outline_pil(pil_img, int(width), color_rgba)
            outputs.append(pil_to_tensor(outlined))
        return (torch.cat(outputs, dim=0),)


NODE_CLASS_MAPPINGS = {
    "OutlineAlphaSnap": OutlineAlphaSnap,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OutlineAlphaSnap": "Outline Alpha Snap",
}
