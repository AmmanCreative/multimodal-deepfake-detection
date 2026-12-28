# Video: face-manipulation detection

```bash
uv run mdd faces --ff-dir /mnt/d/datasets/faceforensics_pp      # crop faces
uv run mdd train configs/train/face_resnet50.yaml               # fine-tuned ResNet-50
uv run mdd features faceforensics_pp                            # or frozen CLIP
uv run mdd probe faceforensics_pp --holdout-family faceshifter
uv run mdd video-eval runs/<face run> runs/<probe run>          # results per video
uv run mdd predict-video my_video.mp4 --run runs/<face run>
```

## Steps

1. Read evenly spaced frames with OpenCV: 8 per video, 16 for real training videos.
2. Find faces with YuNet, following the same face from frame to frame.
3. Crop a square 1.3 times the face size, to keep the edge where blending shows,
   and save it at 256x256 as PNG.
4. Score each crop. The video's score is the mean over its crops.

## Rules

- Official FaceForensics++ splits. A fake is in the split of both source videos.
- Trained on Deepfakes, Face2Face, FaceSwap and NeuralTextures. **FaceShifter is
  only in test**, as the method the model never saw.
- Training uses all 720 real videos and a seeded sample of 360 fakes per method.
  Validation and test are complete.
- Metrics count videos, not frames. The threshold comes from validation videos.
- `mdd faces` also reports how well file properties alone (size, frame rate,
  length, bitrate, face size) predict the label.

## Limitations

- One dataset at one compression level (c23). There is no cross-dataset test yet.
- If a video shows several people, only the main face is checked.
- Frames are scored separately, so motion over time is not used.
- It detects manipulated faces, not fully AI-generated video.

The face detector is `face_detection_yunet_2023mar.onnx` from OpenCV Zoo (MIT
licence, in `src/mdd/assets/`).
