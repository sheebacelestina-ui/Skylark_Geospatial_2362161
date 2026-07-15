# Starter submission

This archive defines the required ENTRYPOINT interface and emits empty, schema-valid predictions. Replace the body of `solution/infer.py` with your implementation.

Build and run:

```bash
docker build --platform linux/amd64 -t gcp-submission .
docker run --rm \
  --platform linux/amd64 \
  --network none \
  --read-only \
  --tmpfs /tmp:rw,size=2g \
  -v /host/input:/input:ro \
  -v /host/model:/model:ro \
  -v /host/output:/output \
  gcp-submission \
  --manifest /input/manifest.json \
  --model /model/gcp_pose.onnx \
  --output /output/predictions.json
```

Validate the included samples with:

```bash
python validate_predictions.py sample_predictions.json --manifest sample_manifest.json
```

This utility validates the JSON schemas and exact manifest-scene coverage. It does not open the rasters or verify raster-specific pixel bounds, pixel-to-geographic consistency, detection quality, or runtime behaviour.

The evaluation runtime is offline. The 2 GiB `/tmp` setting above is a local compatibility test, not a published evaluator limit. Do not copy the dataset or model into the image.
