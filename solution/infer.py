from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import rasterio

from pyproj import Transformer
from rasterio.windows import Window

# Prevent OpenCV's internal thread pool from contending with
# ONNX Runtime's own threading.
cv2.setNumThreads(0)


# =============================
# CONFIG
# =============================

IMAGE_SIZE = 640

# 128 px overlap: prioritizes recall near tile boundaries over raw
# speed — safer for evaluation even though it's slower than 32/64.
OVERLAP = 32

CONF_THRESHOLD = 0.40

NMS_DISTANCE = 30


# =============================
# MODEL
# =============================

def load_model(model_path):

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    return session, input_name



# =============================
# WINDOW GENERATOR
# =============================

def generate_windows(src):

    step = IMAGE_SIZE - OVERLAP

    for y in range(0, src.height, step):

        for x in range(0, src.width, step):

            yield Window(
                x,
                y,
                min(IMAGE_SIZE, src.width - x),
                min(IMAGE_SIZE, src.height - y)
            )



# =============================
# PREPROCESS
# =============================

def preprocess(tile):

    if tile.shape[0] >= 3:

        img = np.transpose(
            tile[:3],
            (1, 2, 0)
        )

    else:

        img = np.repeat(
            tile[0][..., None],
            3,
            axis=2
        )


    dtype = tile.dtype

    img = img.astype(np.float32)


    if dtype == np.uint8:

        img = img / 255.0

    elif dtype == np.uint16:

        img = img / 65535.0

    else:

        # Any other dtype (float, int16/32, etc.) - clip rather than
        # divide by this tile's own max, which would normalize each
        # tile inconsistently relative to its neighbors.
        img = np.clip(img, 0, 1)



    h, w = img.shape[:2]


    if h == IMAGE_SIZE and w == IMAGE_SIZE:

        resized = img
        scale = 1.0
        new_w = w
        new_h = h
        left = 0
        top = 0

    else:

        scale = min(
            IMAGE_SIZE / w,
            IMAGE_SIZE / h
        )

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        resized = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )

        dw = IMAGE_SIZE - new_w
        dh = IMAGE_SIZE - new_h

        left = round(dw / 2 - 0.1)
        top = round(dh / 2 - 0.1)


    canvas = np.full(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        114 / 255,
        dtype=np.float32
    )


    canvas[
        top:top + new_h,
        left:left + new_w
    ] = resized



    tensor = canvas.transpose(2, 0, 1)

    tensor = np.expand_dims(
        tensor,
        axis=0
    )


    return tensor.astype(np.float32), scale, left, top



# =============================
# DECODE  (vectorized)
# =============================

def decode(
        output,
        scale,
        pad_x,
        pad_y,
        window
):

    prediction = output[0]

    prediction = prediction.transpose(1, 0)  # (num_candidates, num_fields)

    # Vectorized confidence filtering instead of iterating all 8400 rows
    scores = prediction[:, 4:7].max(axis=1)

    mask = scores > CONF_THRESHOLD

    prediction = prediction[mask]
    scores = scores[mask]

    if prediction.shape[0] == 0:
        return []

    xs = prediction[:, 7]
    ys = prediction[:, 8]

    xs = (xs - pad_x) / scale
    ys = (ys - pad_y) / scale

    xs += window.col_off
    ys += window.row_off

    detections = [
        {
            "pixel_x": float(x),
            "pixel_y": float(y),
            "confidence": float(s)
        }
        for x, y, s in zip(xs, ys, scores)
    ]

    return detections



# =============================
# NMS
# =============================

def nms(points):

    points.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )


    keep = []


    for p in points:

        flag = True

        for k in keep:

           dx = p["pixel_x"] - k["pixel_x"]
           dy = p["pixel_y"] - k["pixel_y"]

           distance_sq = dx * dx + dy * dy

           if distance_sq < (NMS_DISTANCE * NMS_DISTANCE):

                flag = False
                break


        if flag:

            keep.append(p)


    return keep



# =============================
# CRS
# =============================

def pixel_to_geo(src, detections):

    if src.crs is None:
        print("  [warn] raster has no CRS defined; skipping geo-referencing for this scene", flush=True)
        return []

    transformer = Transformer.from_crs(
        src.crs,
        "EPSG:4326",
        always_xy=True
    )


    result = []


    for d in detections:


        x, y = src.transform * (
            d["pixel_x"] + 0.5,
            d["pixel_y"] + 0.5
        )


        lon, lat = transformer.transform(
            x, y
        )


        result.append(
            {
                "pixel_x": d["pixel_x"],
                "pixel_y": d["pixel_y"],
                "longitude": float(lon),
                "latitude": float(lat),
                "confidence": d["confidence"]
            }
        )


    return result



# =============================
# SCENE PROCESSING
# =============================

def process_scene(
        raster,
        session,
        input_name
):

    detections = []

    
    skipped = 0

    with rasterio.open(raster) as src:

        # Only read the bands we actually use (up to 3), instead of
        # every band in the raster. Big win on multi-band orthomosaics.
        bands = min(3, src.count)
        band_indexes = list(range(1, bands + 1))

        nodata = src.nodata

        for window in generate_windows(src):

            

            tile = src.read(
                indexes=band_indexes,
                window=window
            )

            # Skip degenerate tiles (can happen at raster edges) before
            # they reach cv2.resize, which would otherwise raise.
            if tile.size == 0 or tile.shape[1] == 0 or tile.shape[2] == 0:
                skipped += 1
                continue

            # Skip tiles that are entirely nodata (or all-zero if the
            # raster doesn't define a nodata value).
            if nodata is not None:
                if np.all(tile == nodata):
                    skipped += 1
                    
                    continue
            else:
                if not np.any(tile):
                    skipped += 1
                    
                    continue


            tensor, scale, padx, pady = preprocess(tile)



            try:

                output = session.run(
                    None,
                    {
                        input_name: tensor
                    }
                )

            except Exception as exc:

                # Don't let one bad tile kill the whole scene.
                print(f"  [warn] inference failed on window {window}: {exc}", flush=True)
                continue


            detections.extend(
                decode(
                    output[0],
                    scale,
                    padx,
                    pady,
                    window
                )
            )

            


        detections = nms(detections)


        detections = pixel_to_geo(
            src,
            detections
        )


    return detections



# =============================
# MAIN
# =============================

def main():

    parser = argparse.ArgumentParser()


    parser.add_argument(
        "--manifest",
        required=True
    )


    parser.add_argument(
        "--model",
        required=True
    )


    parser.add_argument(
        "--output",
        required=True
    )


    args = parser.parse_args()



    manifest_path = Path(args.manifest)


    manifest = json.loads(
        manifest_path.read_text()
    )


    session, input_name = load_model(
        args.model
    )


    results = []


    for scene in manifest["scenes"]:

        print(f"\nProcessing {scene['scene_id']}...", flush=True)

        raster_path = (
            manifest_path.parent /
            scene["raster_path"]
        )


        if not raster_path.exists():

            detections = []

        else:

            detections = process_scene(
                raster_path,
                session,
                input_name
            )

        print(
            f"Finished {scene['scene_id']} "
            f"({len(detections)} detections)",
            flush=True
        )

        results.append(
            {
                "scene_id": scene["scene_id"],
                "detections": detections
            }
        )



    output = {

        "schema_version": "1.0",

        "scenes": results

    }


    Path(args.output).write_text(
        json.dumps(
            output,
            indent=2
        )
    )



if __name__ == "__main__":
    main()