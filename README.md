================================================================================
         CCTV TRAFFIC ACCIDENT ANALYSIS USING DATA MINING
         ACCIDENT @ CVPR 2026 — Kaggle Competition Submission
================================================================================

Course    : Data Mining
Program   : BS Data Science (BSCS 6th Semester)
Year      : 2026

--------------------------------------------------------------------------------
GROUP MEMBERS
--------------------------------------------------------------------------------
1. Faryal Zahra      23L-2551
2. Areeba Noor       23L-2562
3. Hira Khalid       23L-2594

--------------------------------------------------------------------------------
PROJECT OVERVIEW
--------------------------------------------------------------------------------
This project applies Data Mining techniques to automatically detect and analyze
traffic accidents from CCTV surveillance footage. The system predicts:

  1. WHEN  -- accident_time (seconds) -- Temporal Localization
  2. WHERE -- center_x, center_y     -- Spatial Localization
  3. WHAT  -- collision type         -- Pattern Classification

Competition: ACCIDENT @ CVPR 2026 (Kaggle)
Submission:  submission.csv (2027 real test video predictions)

--------------------------------------------------------------------------------
FINAL RESULTS (Evaluated on Synthetic Validation Set)
--------------------------------------------------------------------------------
  Temporal Score  (T)  :  0.9654   (mean error: 0.56 seconds)
  Spatial Score   (S)  :  0.7937   (mean error: 46.2 pixels)
  Class Score     (C)  :  0.6205   (62.1% accuracy)
  Harmonic Mean   (H)  :  0.5603   (Kaggle competition metric)

Per-Class Breakdown:
  rear-end   : T=0.988  S=0.817  C=1.000  H=0.922  (Best class)
  t-bone     : T=0.998  S=0.750  C=0.874  H=0.778
  sideswipe  : T=0.903  S=0.776  C=0.316  H=0.260
  head-on    : T=0.965  S=0.793  C=0.233  H=0.209
  single     : T=0.901  S=0.859  C=0.000  H=0.000  (Too few samples: 66)

--------------------------------------------------------------------------------
TWO APPROACHES SUBMITTED
--------------------------------------------------------------------------------

APPROACH 1 -- EfficientNet + BiLSTM (Baseline)
-----------------------------------------------
  Feature Extraction : EfficientNetB0 pretrained on ImageNet
  Temporal Model     : Bidirectional LSTM (128 units each direction)
  Spatial Model      : Attention pooling over frame features
  Classification     : Global average pooling + Dense + Softmax
  Loss Function      : Harmonic mean of T_loss + S_loss + C_loss
  Training           : 50 epochs, batch size 64, Adam optimizer
  Augmentation       : Feature-space temporal dropout + noise
  Key Insight        : Frame-level CNN features + LSTM sequence modeling

APPROACH 2 -- YOLO + Transformer (Final/Improved)
--------------------------------------------------
  Object Detection   : YOLOv8-nano (vehicle bounding boxes per frame)
  Feature Extraction : EfficientNetB0 (appearance + motion) + YOLO (32,7)
  Temporal Model     : 4-layer Transformer encoder (8-head self-attention)
  Spatial Model      : Dual-path (Transformer attention + YOLO cx/cy direct)
  Classification     : CLS token + GAP + weather/map one-hot metadata
  Domain Adaptation  : AdaIN style transfer (synthetic frames -> real look)
  Loss               : Harmonic mean + sqrt class weights
  Training           : 60 epochs, 2x Tesla T4 GPU (MirroredStrategy)
  TTA                : 5-prediction weighted average at inference
  Key Insight        : YOLO provides domain-invariant vehicle features
                       bridging the synthetic-to-real gap

WHAT IMPROVED IN APPROACH 2 vs APPROACH 1:
  + YOLO bounding boxes give explicit vehicle location per frame
  + Transformer self-attention captures global temporal context
  + AdaIN domain adaptation reduces synthetic-to-real distribution gap
  + Dual-path spatial head uses YOLO cx/cy directly for localization
  + Class-weighted loss handles severe imbalance (single class: 66 samples)
  + Test-Time Augmentation improves robustness on unseen real CCTV data

--------------------------------------------------------------------------------
DATA MINING TECHNIQUES APPLIED
--------------------------------------------------------------------------------
  1.  Pattern Discovery    -- Motion peak detection for accident localization
  2.  Feature Extraction   -- Deep CNN features via EfficientNetB0
  3.  Object Detection     -- YOLOv8 vehicle detection (32 frames x 7 features)
  4.  Classification       -- 5-class collision type prediction
  5.  Temporal Mining      -- Accident frame/time localization
  6.  Anomaly Detection    -- Accidents as rare motion anomalies in video
  7.  Domain Adaptation    -- AdaIN style transfer (synthetic -> real)
  8.  Data Augmentation    -- 3x data: JPEG, blur, saturation, AdaIN variants
  9.  Imbalanced Learning  -- Sqrt-scaled class weights in loss
  10. Metric Optimization  -- Harmonic mean loss (directly optimizes Kaggle)
  11. Ensemble Methods     -- Test-Time Augmentation (5x TTA averaging)
  12. Multi-task Learning  -- Joint 3-task optimization with shared backbone

--------------------------------------------------------------------------------
DATASET
--------------------------------------------------------------------------------
Source    : ACCIDENT @ CVPR 2026 Kaggle Competition
Training  : 2,211 synthetic CCTV videos (CARLA autonomous driving simulator)
Test      : 2,027 real-world CCTV videos (unlabeled)

Class Distribution:
  rear-end   : 794 videos  (35.9%)
  head-on    : 588 videos  (26.6%)
  sideswipe  : 405 videos  (18.3%)
  t-bone     : 358 videos  (16.2%)
  single     :  66 videos   (3.0%)

Weather Conditions : clear, sunset, night, wet, rain
Map Environments   : Town03, Town04, Town05, Town06, Town07, Town10HD
Camera Positions   : 147 distinct fixed overhead viewpoints
Resolution         : 1920 x 1080 pixels

Annotations per video (CSV):
  accident_frame, accident_time, center_x, center_y
  x1, y1, x2, y2 (bounding box), type, weather, map

JSON annotations per video:
  Per-frame collision_bbox [[x1,y1],[x2,y2]] during collision event

--------------------------------------------------------------------------------
FILES SUBMITTED
--------------------------------------------------------------------------------
  submission.csv       -- Final predictions for 2027 real test videos
                          Format: path, accident_time, center_x, center_y, type
                          Example row:
                          videos/Z4kg2Ev3vhk_00.mp4,8.45,0.4921,0.5134,rear-end

  Kaggle Notebook (pipeline cells):
    Cell 1  -- Setup, paths, constants
    Cell 2  -- Real video color stats (AdaIN calibration, n=200 videos)
    Cell 3  -- Domain augmentation functions (AdaIN, JPEG, blur, saturation)
    Cell 4  -- Smart frame extraction (sliding window + motion detection)
    Cell 5  -- Feature extraction (EfficientNetB0 + YOLOv8 + AdaIN)
    Cell 6  -- Label refinement (JSON bbox + CSV frame-to-32frame mapping)
    Cell 7  -- Train/val split + multi-stream data generator
    Cell 8  -- Transformer model (PositionalEncoding, TransformerBlock,
                WeightedPool, YoloCxCy, HarmonicModel -- Keras 3 compatible)
    Cell 9  -- Training with MirroredStrategy on 2x T4 GPU
    Cell 10 -- Inference + submission.csv generation (TTA x5)

--------------------------------------------------------------------------------
SYSTEM REQUIREMENTS
--------------------------------------------------------------------------------
Platform   : Kaggle Notebooks
GPU        : 2x Tesla T4 (T4x2 accelerator)
RAM        : 30 GB
Framework  : TensorFlow 2.16, Keras 3, PyTorch (for YOLOv8)
Libraries  : ultralytics, opencv-python, scipy, scikit-learn, pandas, numpy

Install:
  pip install ultralytics

--------------------------------------------------------------------------------
HOW TO REPRODUCE
--------------------------------------------------------------------------------
1. Open Kaggle notebook with ACCIDENT @ CVPR 2026 dataset attached
2. Set accelerator to T4 x2
3. Run cells 1 through 10 in order

Estimated runtime:
  Frame extraction   : ~40 minutes  (4,238 total videos)
  Feature extraction : ~90 minutes  (EfficientNetB0 + YOLO per frame)
  Training           : ~3-4 hours   (60 epochs, 2x T4)
  Inference          : ~15 minutes  (2,027 test videos, TTA x5)
  Total              : ~6-7 hours

--------------------------------------------------------------------------------
KEY DESIGN DECISIONS
--------------------------------------------------------------------------------
1. Sliding Window Frame Extraction
   Problem : Uniform sampling missed accident frames (41-frame error observed)
   Solution: Motion-aware extraction -- 60% frames dense around accident peak,
             40% sparse for context. For synthetic videos, CSV ground-truth
             frame used directly (0-frame error).

2. Harmonic Mean Loss Function
   Problem : Standard weighted sum loss does not match evaluation metric
   Solution: Train directly with 3/(1/T + 1/S + 1/C). One weak head tanks
             the entire score, so all three must improve jointly.

3. YOLO Spatial Grounding
   Problem : Abstract CNN features struggle with precise (x,y) localization
   Solution: YOLOv8 bounding box centers (cx, cy) fed directly to spatial
             prediction head via temporal attention-weighted averaging.
             YOLO pretrained on real data provides domain-robust features.

4. AdaIN Domain Adaptation
   Problem : CARLA synthetic frames look different from real CCTV footage
             (higher saturation, uniform lighting, no compression artifacts)
   Solution: Transfer per-channel mean/std from 200 real test videos onto
             synthetic training frames. Applied stochastically during training
             with strength ~ Uniform(0.2, 0.8).

5. Multi-stream Feature Fusion
   Problem : Single feature stream insufficient for multi-task prediction
   Solution: Three parallel streams -- appearance (32,1280), motion (31,1280),
             YOLO (32,7) -- all projected to d=512 and fused via Add() before
             the Transformer encoder.

6. Class Weight Balancing
   Problem : single class has only 66 samples vs 794 rear-end samples
   Solution: weight = sqrt(total / n_classes / count) applied per sample
             in classification loss. Sqrt smoothing prevents extreme weights.

--------------------------------------------------------------------------------
COMPETITION EVALUATION METRIC
--------------------------------------------------------------------------------
Kaggle score = harmonic mean of three component scores:

  Final_Score = 3 / (1/T + 1/S + 1/C)

  Where:
  T = max(0, 1 - |predicted_time - ground_truth_time| / video_duration)
  S = max(0, 1 - sqrt((pred_cx-gt_cx)^2 + (pred_cy-gt_cy)^2))
  C = 1.0 if predicted_type == ground_truth_type else 0.0

Key property of harmonic mean:
  If ANY ONE of T, S, C = 0 then Final_Score = 0
  This is why we use harmonic mean loss during training.

--------------------------------------------------------------------------------
================================================================================
BSCS 6th Semester | Data Mining Course | 2026
Faryal Zahra 23L-2551 | Areeba Noor 23L-2562 | Hira Khalid 23L-2594
================================================================================
