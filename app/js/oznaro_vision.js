/* OZNARO Client-Side Real Neural Vision Engine (Apache-2.0, 0 TL)
 * Uses official Google MediaPipe Tasks Vision (@mediapipe/tasks-vision@0.10.21)
 * running 100% inside the user's browser via WebAssembly/WebGL.
 * Photos NEVER leave the device.
 */
(function () {
  "use strict";

  const TASKS_CDN =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
  const WASM_ROOT =
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
  const FACE_MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
  const SEGMENTER_MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite";
  const HAND_MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";

  // Canonical MediaPipe FaceMesh polygon indices
  const OUTER_LIPS = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
    37, 39, 40, 185,
  ];
  const INNER_LIPS = [
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13,
    82, 81, 80, 191,
  ];
  const LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
  const RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
  const LEFT_EYE = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
  ];
  const RIGHT_EYE = [
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388,
    466,
  ];
  const LEFT_UPPER_LID = [33, 246, 161, 160, 159, 158, 157, 173, 133];
  const RIGHT_UPPER_LID = [263, 466, 388, 387, 386, 385, 384, 398, 362];
  const FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
  ];
  // Clean jawline/chin/sideburn inner guide
  const BEARD_POLY = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379,
    365, 397, 288, 361, 323, 454, 366, 376, 411, 427, 434, 432, 422, 424, 418,
    421, 200, 201, 194, 204, 202, 212, 214, 192, 213, 147, 123,
  ];
  const MUSTACHE_POLY = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 322, 391, 326, 2, 97, 165,
    92,
  ];
  const GOATEE_POLY = [
    212, 202, 204, 194, 201, 200, 421, 418, 424, 422, 432, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136,
  ];

  let visionModCache = null;
  let filesetCache = null;
  let visionPromise = null;
  let faceLandmarker = null;
  let imageSegmenter = null;
  let handLandmarker = null;
  let handPromise = null;
  let lastKey = null;
  let lastAnalysis = null;

  async function ensureModels() {
    if (faceLandmarker && imageSegmenter) return true;
    if (!visionPromise) {
      visionPromise = (async () => {
        visionModCache = await import(TASKS_CDN);
        filesetCache = await visionModCache.FilesetResolver.forVisionTasks(
          WASM_ROOT
        );
        const createFace = async (delegate) =>
          visionModCache.FaceLandmarker.createFromOptions(filesetCache, {
            baseOptions: {
              modelAssetPath: FACE_MODEL_URL,
              delegate,
            },
            runningMode: "IMAGE",
            numFaces: 1,
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
          });
        const createSeg = async (delegate) =>
          visionModCache.ImageSegmenter.createFromOptions(filesetCache, {
            baseOptions: {
              modelAssetPath: SEGMENTER_MODEL_URL,
              delegate,
            },
            runningMode: "IMAGE",
            outputCategoryMask: false,
            outputConfidenceMasks: true,
          });

        try {
          faceLandmarker = await createFace("GPU");
        } catch (_) {
          faceLandmarker = await createFace("CPU");
        }
        try {
          imageSegmenter = await createSeg("GPU");
        } catch (_) {
          imageSegmenter = await createSeg("CPU");
        }
        return true;
      })().catch((err) => {
        visionPromise = null;
        throw err;
      });
    }
    return visionPromise;
  }

  async function ensureHandLandmarker() {
    if (handLandmarker) return handLandmarker;
    if (!handPromise) {
      handPromise = (async () => {
        if (!visionModCache) {
          visionModCache = await import(TASKS_CDN);
        }
        if (!filesetCache) {
          filesetCache = await visionModCache.FilesetResolver.forVisionTasks(
            WASM_ROOT
          );
        }
        const createHand = async (delegate) =>
          visionModCache.HandLandmarker.createFromOptions(filesetCache, {
            baseOptions: {
              modelAssetPath: HAND_MODEL_URL,
              delegate,
            },
            runningMode: "IMAGE",
            numHands: 2,
          });
        try {
          handLandmarker = await createHand("GPU");
        } catch (_) {
          handLandmarker = await createHand("CPU");
        }
        return handLandmarker;
      })().catch((err) => {
        handPromise = null;
        throw err;
      });
    }
    return handPromise;
  }

  function loadImageFromDataUrl(dataUrl) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = (e) => reject(new Error("Görüntü yüklenemedi."));
      img.src = dataUrl;
    });
  }

  function dist(a, b, w, h) {
    const dx = (a.x - b.x) * w;
    const dy = (a.y - b.y) * h;
    return Math.hypot(dx, dy);
  }

  function computeFaceMetrics(lm, w, h) {
    if (!lm || lm.length < 460) return null;
    const faceH = dist(lm[10], lm[152], w, h);
    const cheekW = Math.max(1, dist(lm[234], lm[454], w, h));
    const foreheadW = dist(lm[103], lm[332], w, h);
    const jawW = dist(lm[172], lm[397], w, h);
    const lengthToCheek = +(faceH / cheekW).toFixed(3);
    const foreheadToCheek = +(foreheadW / cheekW).toFixed(3);
    const jawToCheek = +(jawW / cheekW).toFixed(3);

    // Log-sum-exp softmax matching ai_server/face_analyzer.py & style_advisor.dart
    const scores = {
      oval:
        -Math.abs(lengthToCheek - 1.42) * 3.8 -
        Math.abs(foreheadToCheek - 0.87) * 3.2 -
        Math.abs(jawToCheek - 0.77) * 3.0,
      round:
        -Math.abs(lengthToCheek - 1.15) * 4.5 -
        Math.abs(jawToCheek - 0.86) * 2.5 -
        Math.abs(foreheadToCheek - 0.88) * 2.0,
      square:
        -Math.abs(lengthToCheek - 1.24) * 3.8 -
        Math.abs(jawToCheek - 0.94) * 4.2 -
        Math.abs(foreheadToCheek - 0.92) * 3.0,
      rectangle:
        -Math.abs(lengthToCheek - 1.66) * 4.2 -
        Math.abs(foreheadToCheek - 0.86) * 2.0 -
        Math.abs(jawToCheek - 0.80) * 2.0,
      heart:
        -Math.abs(foreheadToCheek - 0.98) * 3.5 -
        Math.abs(jawToCheek - 0.65) * 4.5 -
        Math.abs(lengthToCheek - 1.38) * 1.8,
      diamond:
        -Math.abs(foreheadToCheek - 0.74) * 4.2 -
        Math.abs(jawToCheek - 0.66) * 4.0 -
        Math.abs(lengthToCheek - 1.40) * 1.8,
    };
    const keys = Object.keys(scores);
    const maxS = Math.max(...keys.map((k) => scores[k]));
    const exps = keys.map((k) => Math.exp(scores[k] - maxS));
    const sumExp = exps.reduce((a, b) => a + b, 0);
    const probs = {};
    keys.forEach((k, i) => {
      probs[k] = +(exps[i] / sumExp).toFixed(3);
    });
    const sorted = keys.sort((a, b) => probs[b] - probs[a]);
    return {
      primaryShape: sorted[0],
      secondaryShape: sorted[1],
      confidence: probs[sorted[0]],
      lengthToCheek,
      foreheadToCheek,
      jawToCheek,
      probabilities: probs,
    };
  }

  function tracePoly(ctx, lm, indices, w, h) {
    ctx.beginPath();
    for (let i = 0; i < indices.length; i++) {
      const p = lm[indices[i]];
      const x = p.x * w;
      const y = p.y * h;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.closePath();
  }

  function makeColorSpec(name) {
    const low = (name || "").toLowerCase();
    if (low.includes("beyaz saçı koyu kahve")) return [68, 44, 30];
    if (low.includes("beyaz saçı kumral")) return [126, 92, 64];
    if (low.includes("beyaz saçı siyah")) return [24, 22, 20];
    if (low.includes("doğal siyah") || low.includes("siyah")) return [24, 22, 20];
    if (low.includes("çikolata") || low.includes("kahve")) return [84, 52, 34];
    if (low.includes("kumral")) return [142, 106, 74];
    if (low.includes("platin")) return [226, 222, 218];
    if (low.includes("küllü") || low.includes("soğuk sarı")) return [194, 186, 174];
    if (low.includes("bal") || low.includes("karamel")) return [196, 146, 86];
    if (low.includes("sarı")) return [214, 178, 106];
    if (low.includes("bakır")) return [166, 78, 42];
    if (low.includes("kızıl") || low.includes("şarap")) return [134, 36, 44];
    if (low.includes("ombre")) return [198, 152, 92];
    if (low.includes("sombre")) return [168, 128, 86];
    if (low.includes("balayage") || low.includes("balyaj")) return [214, 174, 112];
    if (low.includes("röfle")) return [224, 196, 142];
    if (low.includes("mavi")) return [48, 86, 168];
    if (low.includes("mor")) return [116, 56, 152];
    if (low.includes("pembe")) return [198, 84, 130];
    if (low.includes("kırmızı")) return [168, 30, 42];
    if (low.includes("nude")) return [194, 128, 116];
    if (low.includes("bordo") || low.includes("mürdüm")) return [112, 32, 48];
    if (low.includes("gold") || low.includes("altın")) return [212, 175, 55];
    if (low.includes("french")) return [236, 206, 208];
    if (low.includes("pastel")) return [218, 182, 196];
    return [138, 104, 74];
  }

  function rgbToHsl(r, g, b) {
    r /= 255;
    g /= 255;
    b /= 255;
    const max = Math.max(r, g, b);
    const min = Math.min(r, g, b);
    let h = 0;
    let s = 0;
    const l = (max + min) / 2;
    if (max !== min) {
      const d = max - min;
      s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
      switch (max) {
        case r:
          h = (g - b) / d + (g < b ? 6 : 0);
          break;
        case g:
          h = (b - r) / d + 2;
          break;
        case b:
          h = (r - g) / d + 4;
          break;
      }
      h /= 6;
    }
    return [h, s, l];
  }

  function hslToRgb(h, s, l) {
    if (s === 0) {
      const v = Math.round(l * 255);
      return [v, v, v];
    }
    const hue2rgb = (p, q, t) => {
      if (t < 0) t += 1;
      if (t > 1) t -= 1;
      if (t < 1 / 6) return p + (q - p) * 6 * t;
      if (t < 1 / 2) return q;
      if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
      return p;
    };
    const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
    const p = 2 * l - q;
    return [
      Math.round(hue2rgb(p, q, h + 1 / 3) * 255),
      Math.round(hue2rgb(p, q, h) * 255),
      Math.round(hue2rgb(p, q, h - 1 / 3) * 255),
    ];
  }

  function smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0 || 1)));
    return t * t * (3 - 2 * t);
  }

  function bilinearSampleMask(mask, mw, mh, x, y) {
    const gx = Math.max(0, Math.min(mw - 1, x * (mw - 1)));
    const gy = Math.max(0, Math.min(mh - 1, y * (mh - 1)));
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const x1 = Math.min(mw - 1, x0 + 1);
    const y1 = Math.min(mh - 1, y0 + 1);
    const fx = gx - x0;
    const fy = gy - y0;
    const v00 = mask[y0 * mw + x0];
    const v10 = mask[y0 * mw + x1];
    const v01 = mask[y1 * mw + x0];
    const v11 = mask[y1 * mw + x1];
    const top = v00 + (v10 - v00) * fx;
    const bot = v01 + (v11 - v01) * fx;
    return top + (bot - top) * fy;
  }

  async function analyzeDataUrl(dataUrl) {
    const t0 = performance.now();
    await ensureModels();
    const img = await loadImageFromDataUrl(dataUrl);

    // Prepare working canvas (max 720px for crisp detail & fast on-device inference)
    const maxDim = 720;
    const scale = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    const w = Math.max(64, Math.round(img.naturalWidth * scale));
    const h = Math.max(64, Math.round(img.naturalHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);

    // Run REAL MediaPipe FaceLandmarker (478 3D points)
    const faceRes = faceLandmarker.detect(canvas);
    const landmarks =
      faceRes && faceRes.faceLandmarks && faceRes.faceLandmarks.length > 0
        ? faceRes.faceLandmarks[0]
        : null;
    const faceMetrics = computeFaceMetrics(landmarks, w, h);

    // Run REAL MediaPipe ImageSegmenter (selfie_multiclass_256x256)
    // Classes: 0=bg, 1=hair, 2=body-skin, 3=face-skin, 4=clothes, 5=others
    const segRes = imageSegmenter.segment(canvas);
    let hairMask = null;
    let bodySkinMask = null;
    let faceSkinMask = null;
    let mw = 0;
    let mh = 0;
    if (segRes && segRes.confidenceMasks && segRes.confidenceMasks.length >= 4) {
      mw = segRes.confidenceMasks[1].width;
      mh = segRes.confidenceMasks[1].height;
      hairMask = segRes.confidenceMasks[1].getAsFloat32Array().slice();
      bodySkinMask = segRes.confidenceMasks[2].getAsFloat32Array().slice();
      faceSkinMask = segRes.confidenceMasks[3].getAsFloat32Array().slice();
      segRes.confidenceMasks.forEach((m) => m.close && m.close());
    }

    // Compute real pixel bounding box of detected hair for adaptive ombre/sombre
    let hairMinY = 0.05;
    let hairMaxY = 0.85;
    let hairPixels = 0;
    if (hairMask && mw > 0 && mh > 0) {
      let minY = mh;
      let maxY = 0;
      for (let y = 0; y < mh; y++) {
        for (let x = 0; x < mw; x++) {
          if (hairMask[y * mw + x] > 0.45) {
            hairPixels++;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (hairPixels > 20) {
        hairMinY = minY / mh;
        hairMaxY = maxY / mh;
      }
    }

    // Compute real skin undertone directly from detected face cheeks (if landmarks found!)
    let undertone = "neutral";
    let meanLuma = 128;
    let skinSample = null;
    const imgData = ctx.getImageData(0, 0, w, h).data;
    if (landmarks && landmarks.length > 400) {
      const samplePts = [50, 116, 123, 280, 345, 352, 168, 197];
      let sumR = 0,
        sumG = 0,
        sumB = 0,
        cnt = 0;
      for (const idx of samplePts) {
        const p = landmarks[idx];
        const px = Math.max(0, Math.min(w - 1, Math.round(p.x * w)));
        const py = Math.max(0, Math.min(h - 1, Math.round(p.y * h)));
        for (let dy = -3; dy <= 3; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            const x = Math.max(0, Math.min(w - 1, px + dx));
            const y = Math.max(0, Math.min(h - 1, py + dy));
            const o = (y * w + x) * 4;
            sumR += imgData[o];
            sumG += imgData[o + 1];
            sumB += imgData[o + 2];
            cnt++;
          }
        }
      }
      if (cnt > 0) {
        const mr = sumR / cnt;
        const mg = sumG / cnt;
        const mb = sumB / cnt;
        meanLuma = +(0.299 * mr + 0.587 * mg + 0.114 * mb).toFixed(1);
        const cb = 128 - 0.168736 * mr - 0.331264 * mg + 0.5 * mb;
        const cr = 128 + 0.5 * mr - 0.418688 * mg - 0.081312 * mb;
        skinSample = { r: mr, g: mg, b: mb, y: meanLuma, cb, cr };
        const warmIndex = cr - cb;
        if (warmIndex >= 36) undertone = "warm";
        else if (warmIndex <= 27) undertone = "cool";
        else undertone = "neutral";
      }
    }

    const analysis = {
      key: dataUrl.slice(0, 64) + "_" + dataUrl.length,
      w,
      h,
      baseCanvas: canvas,
      landmarks,
      faceMetrics,
      hairMask,
      bodySkinMask,
      faceSkinMask,
      skinSample,
      mw,
      mh,
      hairMinY,
      hairMaxY,
      hairRatio: mw && mh ? +(hairPixels / (mw * mh)).toFixed(4) : 0,
      undertone,
      meanLuma,
      processingMs: Math.round(performance.now() - t0),
    };
    lastKey = analysis.key;
    lastAnalysis = analysis;
    return analysis;
  }

  function applyHairMaskColor(
    outCtx,
    analysis,
    style,
    color,
    intensity,
    lengthLabel,
    volumeLabel
  ) {
    const {
      w,
      h,
      hairMask,
      bodySkinMask,
      faceSkinMask,
      skinSample,
      mw,
      mh,
      hairMinY,
      hairMaxY,
      landmarks,
    } = analysis;
    if (!hairMask || mw === 0 || mh === 0 || analysis.hairRatio < 0.005) {
      return { applied: false, reason: "Fotoğrafta belirgin saç bölgesi bulunamadı." };
    }

    const imgData = outCtx.getImageData(0, 0, w, h);
    const data = imgData.data;
    const [tr, tg, tb] = makeColorSpec(color);
    const [th, ts, tl] = rgbToHsl(tr, tg, tb);
    const lowS = (style || "").toLowerCase();
    const lowC = (color || "").toLowerCase();
    const lowVol = (volumeLabel || "Orta").toLowerCase();
    const lowLen = (lengthLabel || "Orta").toLowerCase();
    const isCoolAsh =
      lowC.includes("küllü") ||
      lowC.includes("soğuk") ||
      lowC.includes("platin");
    const isOmbre = lowS.includes("ombre") || lowC.includes("ombre");
    const isSombre = lowS.includes("sombre") || lowC.includes("sombre");
    const isBalayage =
      lowS.includes("balyaj") ||
      lowC.includes("balayage") ||
      lowS.includes("röfle") ||
      lowC.includes("röfle");
    const isFadeCue =
      lowS.includes("fade") ||
      lowS.includes("taper") ||
      lowS.includes("buzz") ||
      lowS.includes("alt kesim") ||
      lowS.includes("undercut");
    const isBuzzCue = lowS.includes("buzz");
    const isGrayCover = lowC.includes("beyaz saçı");
    const hairSpan = Math.max(0.08, hairMaxY - hairMinY);

    // Real face bounding metrics for side-fade, money-piece & crown volume cues
    let faceCenterX = 0.5;
    let faceHalfW = 0.2;
    let templeY = hairMinY + hairSpan * 0.45;
    if (landmarks && landmarks.length > 454) {
      faceCenterX = (landmarks[234].x + landmarks[454].x) * 0.5;
      faceHalfW = Math.max(0.08, Math.abs(landmarks[454].x - landmarks[234].x) * 0.5);
      templeY = (landmarks[10].y + landmarks[234].y) * 0.52;
    }

    const volBoost = lowVol.includes("dolgun")
      ? 0.055
      : lowVol.includes("doğal") || lowVol.includes("düz")
      ? -0.015
      : 0.015;

    // Compute average luminance of confident hair pixels
    let hairLumaSum = 0;
    let hairLumaCnt = 0;
    for (let y = 0; y < h; y += 3) {
      const ny = y / h;
      for (let x = 0; x < w; x += 3) {
        const nx = x / w;
        const hp = bilinearSampleMask(hairMask, mw, mh, nx, ny);
        if (hp > 0.72) {
          const o = (y * w + x) * 4;
          hairLumaSum +=
            (0.299 * data[o] + 0.587 * data[o + 1] + 0.114 * data[o + 2]) / 255;
          hairLumaCnt++;
        }
      }
    }
    const meanHairL = hairLumaCnt > 0 ? hairLumaSum / hairLumaCnt : 0.22;

    let affected = 0;
    for (let y = 0; y < h; y++) {
      const ny = y / h;
      const relY = Math.max(0, Math.min(1, (ny - hairMinY) / hairSpan));
      let grad = 1.0;
      if (isOmbre) {
        grad = smoothstep(0.26, 0.76, relY);
      } else if (isSombre) {
        grad = 0.14 + 0.86 * smoothstep(0.20, 0.86, relY);
      }
      if (lowLen.includes("uzun") && !isOmbre && !isSombre) {
        grad *= 0.90 + 0.10 * smoothstep(0.14, 0.84, relY);
      }

      // Soft root-shadow melt on lift shades so hairline & parting never look painted on
      const lifting = tl > meanHairL + 0.08;
      const rootMelt = lifting ? 0.42 + 0.58 * smoothstep(0.03, 0.24, relY) : 1.0;

      for (let x = 0; x < w; x++) {
        const nx = x / w;
        const rawHair = bilinearSampleMask(hairMask, mw, mh, nx, ny);
        if (rawHair < 0.36) continue;
        const faceP = faceSkinMask
          ? bilinearSampleMask(faceSkinMask, mw, mh, nx, ny)
          : 0;
        const bodyP = bodySkinMask
          ? bilinearSampleMask(bodySkinMask, mw, mh, nx, ny)
          : 0;
        const skinMask = Math.max(faceP, bodyP * 0.95);
        const alphaEdge =
          smoothstep(0.38, 0.86, rawHair) * (1 - smoothstep(0.20, 0.62, skinMask));
        if (alphaEdge < 0.02) continue;

        const o = (y * w + x) * 4;
        const r = data[o];
        const g = data[o + 1];
        const b = data[o + 2];

        // YCbCr scalp/parting/forehead/ear skin protection!
        // Prevents bright skin parting lines from turning chalky grey or orange.
        let scalpProtect = 1.0;
        const py = 0.299 * r + 0.587 * g + 0.114 * b;
        if (skinSample && py > Math.max(92, skinSample.y * 0.62)) {
          const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
          const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
          const dChroma = Math.hypot(cb - skinSample.cb, cr - skinSample.cr);
          if (dChroma < 22 && rawHair < 0.92) {
            scalpProtect = smoothstep(8, 22, dChroma) * smoothstep(0.65, 0.96, rawHair);
            if (scalpProtect < 0.04) continue;
          }
        }

        const [, os, ol] = rgbToHsl(r, g, b);

        let streak = 1.0;
        if (isBalayage) {
          // Salon hand-painted balayage: organic flowing ribbons + face-framing money-piece
          const strandLuma = smoothstep(meanHairL - 0.05, meanHairL + 0.13, ol);
          const flowX = (nx - faceCenterX) * 46 + Math.sin(ny * 7.5) * 1.4;
          const ribbon =
            0.48 +
            0.24 * Math.sin(flowX * 0.92 + 0.4) +
            0.16 * Math.cos(flowX * 1.75 - ny * 4.2) +
            0.12 * Math.sin(flowX * 2.85 + ny * 6.0);
          const faceFrameDist = Math.abs(Math.abs(nx - faceCenterX) / faceHalfW - 0.98);
          const moneyPiece = (1 - smoothstep(0.05, 0.42, faceFrameDist)) *
            smoothstep(0.10, 0.38, relY) * 0.72;
          const organic = smoothstep(0.32, 0.76, ribbon * 0.60 + strandLuma * 0.45 + moneyPiece);
          const melt = 0.06 + 0.94 * smoothstep(0.14, 0.66, relY);
          streak = Math.min(1.0, organic * melt + moneyPiece * 0.25);
        }

        const grayBoost = isGrayCover
          ? ol > 0.42 && os < 0.26
            ? 1.0
            : 0.25
          : 1.0;
        const wBlend = Math.min(
          0.86,
          intensity * alphaEdge * scalpProtect * grad * rootMelt * streak * grayBoost
        );
        if (wBlend < 0.02) continue;

        // Preserve natural dark root shadows & silky specular sheen
        const relL = ol - meanHairL;
        const glossKeep = ol > 0.68 ? 0.55 : 1.0;
        let newL;
        if (tl > meanHairL) {
          // Ratio-style warm lift (avoids flat chalky grey wash!)
          const liftGain = isBalayage ? 0.74 : isCoolAsh ? 0.56 : 0.60;
          const lift = (tl - meanHairL) * liftGain * (0.55 + 0.45 * alphaEdge);
          newL = Math.max(0.06, Math.min(0.88, ol + lift * 0.72 + relL * 0.65));
        } else {
          // Rich darkening / toning while preserving hair highlights
          const targetMix = meanHairL * 0.22 + tl * 0.78;
          newL = Math.max(0.05, Math.min(0.86, targetMix + relL * 0.88));
        }

        const crownFactor =
          (1 - smoothstep(0.0, 0.58, relY)) *
          (1 - smoothstep(0.25, 1.35, Math.abs(nx - faceCenterX) / faceHalfW));
        newL = Math.max(
          0.05,
          Math.min(
            0.90,
            newL +
              volBoost *
                crownFactor *
                (0.45 + 0.55 * smoothstep(meanHairL - 0.06, meanHairL + 0.16, ol))
          )
        );

        // Natural salon toning: champagne-beige ash instead of chalky cold grey
        let effH = th;
        let satKeep = ts < 0.14 ? ts * 0.45 : Math.min(0.76, ts * 0.84);
        if (isCoolAsh) {
          if (lowC.includes("platin")) {
            satKeep = Math.min(0.11, ts * 0.55 + 0.05);
            effH = 0.105; // luminous pearl champagne
          } else {
            satKeep = Math.min(0.28, Math.max(0.19, ts * 1.15));
            effH = 0.098; // warm beige-ash blonde (never flat grey!)
          }
        }
        const [nr, ng, nb] = hslToRgb(effH, satKeep, newL);

        const effBlend = wBlend * glossKeep;
        let outR = r * (1 - effBlend) + nr * effBlend;
        let outG = g * (1 - effBlend) + ng * effBlend;
        let outB = b * (1 - effBlend) + nb * effBlend;

        // Subtle side-fade shading preview (silhouette geometry change requires GPU model)
        if (isFadeCue || isBuzzCue) {
          const sideDist = Math.abs(nx - faceCenterX) / faceHalfW;
          const sideZone = smoothstep(0.72, 1.14, sideDist);
          const lowZone = smoothstep(templeY - 0.08, templeY + 0.10, ny);
          const taperStrength = isBuzzCue
            ? 0.24 * alphaEdge * (0.45 + 0.55 * lowZone)
            : (lowS.includes("fade") ? 0.30 : 0.20) * sideZone * lowZone * alphaEdge;
          if (taperStrength > 0.01) {
            const blendT = Math.min(0.36, taperStrength * intensity * scalpProtect);
            const sr = skinSample ? skinSample.r * 0.82 : 162;
            const sg = skinSample ? skinSample.g * 0.80 : 136;
            const sb = skinSample ? skinSample.b * 0.78 : 118;
            outR = outR * (1 - blendT) + sr * blendT;
            outG = outG * (1 - blendT) + sg * blendT;
            outB = outB * (1 - blendT) + sb * blendT;
          }
        }

        data[o] = Math.max(0, Math.min(255, Math.round(outR)));
        data[o + 1] = Math.max(0, Math.min(255, Math.round(outG)));
        data[o + 2] = Math.max(0, Math.min(255, Math.round(outB)));
        affected++;
      }
    }
    outCtx.putImageData(imgData, 0, 0);
    return {
      applied: true,
      affectedRatio: +(affected / (w * h)).toFixed(4),
      hasFadeCue: isFadeCue || isBuzzCue,
    };
  }

  function applyBeardOverlay(outCtx, analysis, beardStyle, color, intensity) {
    const { w, h, landmarks } = analysis;
    if (!landmarks || !beardStyle || beardStyle === "Yok") return false;
    const low = beardStyle.toLowerCase();
    const [tr, tg, tb] = makeColorSpec(color);
    const br = Math.round(tr * 0.44 + 12);
    const bg = Math.round(tg * 0.40 + 10);
    const bb = Math.round(tb * 0.38 + 10);

    const isMustacheOnly = low.includes("bıyık") && !low.includes("sakal");
    const isGoatee = low.includes("top");
    const density = low.includes("kirli")
      ? 0.42
      : low.includes("kısa")
      ? 0.64
      : low.includes("uzun")
      ? 0.86
      : low.includes("klasik")
      ? 0.74
      : 0.68;

    // 1) Soft skin-hugging shadow bed (clipped cleanly away from lips!)
    const maskCanvas = document.createElement("canvas");
    maskCanvas.width = w;
    maskCanvas.height = h;
    const mctx = maskCanvas.getContext("2d");
    mctx.save();
    mctx.filter = `blur(${low.includes("kirli") ? 3.2 : 4.0}px)`;
    mctx.fillStyle = `rgba(${br},${bg},${bb},${(density * 0.48 * intensity).toFixed(3)})`;
    if (isMustacheOnly) {
      tracePoly(mctx, landmarks, MUSTACHE_POLY, w, h);
      mctx.fill();
    } else if (isGoatee) {
      tracePoly(mctx, landmarks, GOATEE_POLY, w, h);
      mctx.fill();
      tracePoly(mctx, landmarks, MUSTACHE_POLY, w, h);
      mctx.fill();
    } else {
      tracePoly(mctx, landmarks, BEARD_POLY, w, h);
      mctx.fill();
      tracePoly(mctx, landmarks, MUSTACHE_POLY, w, h);
      mctx.fill();
    }
    mctx.restore();

    // 2) Directional organic hair-strand micro-strokes inside the beard clip region!
    const clipCanvas = document.createElement("canvas");
    clipCanvas.width = w;
    clipCanvas.height = h;
    const cctx = clipCanvas.getContext("2d");
    cctx.save();
    cctx.beginPath();
    if (isMustacheOnly) {
      tracePoly(cctx, landmarks, MUSTACHE_POLY, w, h);
    } else if (isGoatee) {
      tracePoly(cctx, landmarks, GOATEE_POLY, w, h);
      tracePoly(cctx, landmarks, MUSTACHE_POLY, w, h);
    } else {
      tracePoly(cctx, landmarks, BEARD_POLY, w, h);
      tracePoly(cctx, landmarks, MUSTACHE_POLY, w, h);
    }
    cctx.clip();

    const leftX = landmarks[234].x * w;
    const rightX = landmarks[454].x * w;
    const topY = (isMustacheOnly ? landmarks[164].y : landmarks[234].y) * h;
    const botY = landmarks[152].y * h;
    const centerX = (leftX + rightX) * 0.5;
    const spanW = Math.max(24, rightX - leftX);
    const spanH = Math.max(16, botY - topY);

    const strokeCount = Math.round(
      (isMustacheOnly ? 380 : isGoatee ? 680 : 1450) * (0.65 + 0.35 * density)
    );
    const strokeLen = low.includes("kirli")
      ? Math.max(2.0, spanW * 0.015)
      : low.includes("uzun")
      ? Math.max(5.5, spanW * 0.048)
      : Math.max(3.2, spanW * 0.026);

    cctx.lineCap = "round";
    for (let i = 0; i < strokeCount; i++) {
      // Deterministic pseudo-random (zero flicker on slider scrub!)
      const h1 = ((Math.sin(i * 127.1 + 311.7) * 43758.5453) % 1 + 1) % 1;
      const h2 = ((Math.sin(i * 269.5 + 183.3) * 43758.5453) % 1 + 1) % 1;
      const h3 = ((Math.sin(i * 419.2 + 91.7) * 43758.5453) % 1 + 1) % 1;
      const sx = leftX + h1 * spanW;
      const sy = topY + h2 * spanH;
      const relX = (sx - centerX) / (spanW * 0.5);
      // Flow downward and gently outward along jaw curve
      const dx = relX * strokeLen * 0.32 + (h3 - 0.5) * strokeLen * 0.18;
      const dy = strokeLen * (0.72 + 0.45 * h3);
      const shade = h3 > 0.72 ? 26 : h3 < 0.25 ? -18 : 0;
      const sr = Math.max(0, Math.min(255, br + shade));
      const sg = Math.max(0, Math.min(255, bg + shade));
      const sb = Math.max(0, Math.min(255, bb + shade));
      const sa = (0.18 + 0.30 * h2) * density * intensity;
      cctx.strokeStyle = `rgba(${sr},${sg},${sb},${sa.toFixed(3)})`;
      cctx.lineWidth = Math.max(0.75, spanW * (low.includes("kirli") ? 0.0045 : 0.0062));
      cctx.beginPath();
      cctx.moveTo(sx, sy);
      cctx.quadraticCurveTo(sx + dx * 0.4, sy + dy * 0.55, sx + dx, sy + dy);
      cctx.stroke();
    }
    cctx.restore();

    // Combine base shadow + directional hair strokes, then cleanly cut out lips
    mctx.drawImage(clipCanvas, 0, 0);
    mctx.globalCompositeOperation = "destination-out";
    mctx.filter = "blur(2.2px)";
    mctx.fillStyle = "rgba(0,0,0,1)";
    tracePoly(mctx, landmarks, OUTER_LIPS, w, h);
    mctx.fill();

    outCtx.save();
    outCtx.globalCompositeOperation = "multiply";
    outCtx.drawImage(maskCanvas, 0, 0);
    outCtx.restore();
    return true;
  }

  function applyLandmarkMakeup(outCtx, analysis, style, intensity, lipFinish) {
    const { w, h, landmarks } = analysis;
    if (!landmarks) return false;
    const low = (style || "").toLowerCase();
    const finish = (lipFinish || "satin").toLowerCase();

    // Lip color selection
    const lipRgb = low.includes("kırmızı")
      ? [178, 28, 44]
      : low.includes("bordo") || low.includes("mürdüm")
      ? [118, 26, 48]
      : low.includes("nude")
      ? [188, 122, 108]
      : low.includes("gelin")
      ? [194, 96, 108]
      : low.includes("pembe")
      ? [198, 92, 122]
      : [184, 82, 98];

    // Exact lip mask with INNER_LIPS hole cutout so teeth stay bright & white!
    const lipCanvas = document.createElement("canvas");
    lipCanvas.width = w;
    lipCanvas.height = h;
    const lctx = lipCanvas.getContext("2d");
    lctx.filter = "blur(1.6px)";
    lctx.fillStyle = `rgb(${lipRgb[0]},${lipRgb[1]},${lipRgb[2]})`;
    tracePoly(lctx, landmarks, OUTER_LIPS, w, h);
    lctx.fill();
    lctx.globalCompositeOperation = "destination-out";
    tracePoly(lctx, landmarks, INNER_LIPS, w, h);
    lctx.fill();

    outCtx.save();
    const lipAlpha = finish.includes("mat")
      ? Math.min(0.72, intensity * 0.72)
      : Math.min(0.62, intensity * 0.62);
    outCtx.globalAlpha = lipAlpha;
    outCtx.globalCompositeOperation = "multiply";
    outCtx.drawImage(lipCanvas, 0, 0);

    if (finish.includes("parlak") || finish.includes("gloss")) {
      outCtx.globalAlpha = Math.min(0.32, intensity * 0.30);
      outCtx.globalCompositeOperation = "soft-light";
      outCtx.drawImage(lipCanvas, 0, 0);
      // Specular wet-gloss highlight on lower lip center
      const lipCenterX = (landmarks[13].x + landmarks[14].x) * 0.5 * w;
      const lowerLipY = (landmarks[14].y * 0.45 + landmarks[17].y * 0.55) * h;
      const lipW = Math.max(8, dist(landmarks[61], landmarks[291], w, h));
      outCtx.globalCompositeOperation = "screen";
      outCtx.globalAlpha = Math.min(0.38, intensity * 0.36);
      outCtx.fillStyle = "rgba(255,248,246,0.9)";
      outCtx.filter = "blur(1.8px)";
      outCtx.beginPath();
      outCtx.ellipse(lipCenterX, lowerLipY, lipW * 0.19, lipW * 0.045, 0, 0, Math.PI * 2);
      outCtx.fill();
      outCtx.filter = "none";
    } else if (!finish.includes("mat")) {
      // Satin soft glow
      outCtx.globalAlpha = Math.min(0.22, intensity * 0.22);
      outCtx.globalCompositeOperation = "soft-light";
      outCtx.drawImage(lipCanvas, 0, 0);
    }
    outCtx.restore();

    // Subtle cheekbone contour + champagne highlight + rosy blush
    const faceW = dist(landmarks[234], landmarks[454], w, h);
    const cheekR = faceW * 0.14;
    const contourPts = [landmarks[123], landmarks[352]];
    outCtx.save();
    outCtx.globalCompositeOperation = "multiply";
    for (const cp of contourPts) {
      const cx = cp.x * w;
      const cy = cp.y * h + cheekR * 0.38;
      const gC = outCtx.createRadialGradient(cx, cy, 0, cx, cy, cheekR * 1.15);
      const ca = Math.min(0.24, intensity * 0.22);
      gC.addColorStop(0, `rgba(122, 80, 58, ${ca.toFixed(3)})`);
      gC.addColorStop(1, "rgba(122, 80, 58, 0)");
      outCtx.fillStyle = gC;
      outCtx.beginPath();
      outCtx.arc(cx, cy, cheekR * 1.15, 0, Math.PI * 2);
      outCtx.fill();
    }
    outCtx.restore();

    const blushPts = [landmarks[116], landmarks[345]];
    outCtx.save();
    outCtx.globalCompositeOperation = "multiply";
    for (const bp of blushPts) {
      const cx = bp.x * w;
      const cy = bp.y * h + cheekR * 0.16;
      const grad = outCtx.createRadialGradient(cx, cy, 0, cx, cy, cheekR * 1.08);
      const a = Math.min(0.36, intensity * 0.34);
      grad.addColorStop(0, `rgba(216, 98, 110, ${a.toFixed(3)})`);
      grad.addColorStop(1, "rgba(216, 98, 110, 0)");
      outCtx.fillStyle = grad;
      outCtx.beginPath();
      outCtx.arc(cx, cy, cheekR * 1.08, 0, Math.PI * 2);
      outCtx.fill();
    }
    // Subtle champagne highlighter above cheekbone
    outCtx.globalCompositeOperation = "screen";
    for (const bp of blushPts) {
      const hx = bp.x * w;
      const hy = bp.y * h - cheekR * 0.18;
      const gH = outCtx.createRadialGradient(hx, hy, 0, hx, hy, cheekR * 0.68);
      const ha = Math.min(0.22, intensity * 0.20);
      gH.addColorStop(0, `rgba(255, 238, 210, ${ha.toFixed(3)})`);
      gH.addColorStop(1, "rgba(255, 238, 210, 0)");
      outCtx.fillStyle = gH;
      outCtx.beginPath();
      outCtx.arc(hx, hy, cheekR * 0.68, 0, Math.PI * 2);
      outCtx.fill();
    }
    outCtx.restore();

    // Soft feathered eyeshadow above upper eyelids
    const wantShadow =
      low.includes("smokey") ||
      low.includes("gelin") ||
      low.includes("far") ||
      low.includes("kirpik") ||
      low.includes("kırmızı");
    if (wantShadow) {
      const shadowColor = low.includes("smokey")
        ? [62, 46, 56]
        : low.includes("gelin")
        ? [168, 120, 100]
        : [140, 88, 76];
      const shadowAlpha = low.includes("smokey")
        ? Math.min(0.46, intensity * 0.44)
        : Math.min(0.32, intensity * 0.30);
      outCtx.save();
      outCtx.globalCompositeOperation = "multiply";
      outCtx.filter = `blur(${Math.max(2.5, faceW * 0.015).toFixed(1)}px)`;
      for (const lid of [LEFT_UPPER_LID, RIGHT_UPPER_LID]) {
        const lidH = Math.max(4, faceW * 0.036);
        outCtx.fillStyle = `rgba(${shadowColor[0]},${shadowColor[1]},${shadowColor[2]},${shadowAlpha.toFixed(3)})`;
        outCtx.beginPath();
        lid.forEach((idx, i) => {
          const p = landmarks[idx];
          if (i === 0) outCtx.moveTo(p.x * w, p.y * h - lidH * 0.15);
          else outCtx.lineTo(p.x * w, p.y * h - lidH * 0.15);
        });
        for (let i = lid.length - 1; i >= 0; i--) {
          const p = landmarks[lid[i]];
          const arch = Math.sin((i / (lid.length - 1)) * Math.PI);
          outCtx.lineTo(p.x * w, p.y * h - lidH * (0.35 + arch * 0.95));
        }
        outCtx.closePath();
        outCtx.fill();
      }
      outCtx.restore();
    }

    // Crisp eyeliner + delicate mascara eyelashes fanned along real upper eyelids
    const wantLashes =
      low.includes("smokey") ||
      low.includes("eyeliner") ||
      low.includes("gelin") ||
      low.includes("kirpik") ||
      low.includes("kırmızı");
    if (wantLashes) {
      outCtx.save();
      outCtx.strokeStyle = `rgba(20, 16, 20, ${Math.min(0.80, intensity * 0.78).toFixed(2)})`;
      outCtx.lineWidth = Math.max(1.5, faceW * 0.0085);
      outCtx.lineCap = "round";
      outCtx.lineJoin = "round";
      outCtx.filter = "blur(0.55px)";
      for (let side = 0; side < 2; side++) {
        const lid = side === 0 ? LEFT_UPPER_LID : RIGHT_UPPER_LID;
        outCtx.beginPath();
        lid.forEach((idx, i) => {
          const p = landmarks[idx];
          if (i === 0) outCtx.moveTo(p.x * w, p.y * h);
          else outCtx.lineTo(p.x * w, p.y * h);
        });
        outCtx.stroke();

        // Fanned eyelash strokes anchored precisely to lid landmarks
        const lashLenBase = Math.max(3.2, faceW * 0.024) * (low.includes("kirpik") ? 1.38 : 1.0);
        outCtx.lineWidth = Math.max(0.9, faceW * 0.0038);
        for (let i = 1; i < lid.length - 1; i++) {
          const p = landmarks[lid[i]];
          const px = p.x * w;
          const py = p.y * h;
          const t = i / (lid.length - 1);
          const dirX = side === 0 ? -(0.65 - t) * 0.95 : (0.65 - t) * 0.95;
          const len = lashLenBase * (0.65 + 0.55 * (1 - t));
          outCtx.beginPath();
          outCtx.moveTo(px, py);
          outCtx.quadraticCurveTo(
            px + dirX * len * 0.45,
            py - len * 0.65,
            px + dirX * len * 0.95,
            py - len
          );
          outCtx.stroke();
        }
        outCtx.lineWidth = Math.max(1.5, faceW * 0.0085);
      }
      outCtx.restore();
    }
    return true;
  }

  function applyLandmarkEyebrows(outCtx, analysis, color, intensity) {
    const { w, h, landmarks } = analysis;
    if (!landmarks) return false;
    const [tr, tg, tb] = makeColorSpec(color);
    const browCanvas = document.createElement("canvas");
    browCanvas.width = w;
    browCanvas.height = h;
    const bctx = browCanvas.getContext("2d");
    bctx.filter = "blur(1.8px)";
    bctx.fillStyle = `rgb(${Math.round(tr * 0.7)},${Math.round(tg * 0.7)},${Math.round(tb * 0.7)})`;
    tracePoly(bctx, landmarks, LEFT_EYEBROW, w, h);
    bctx.fill();
    tracePoly(bctx, landmarks, RIGHT_EYEBROW, w, h);
    bctx.fill();

    outCtx.save();
    outCtx.globalCompositeOperation = "multiply";
    outCtx.globalAlpha = Math.min(0.55, intensity * 0.55);
    outCtx.drawImage(browCanvas, 0, 0);
    outCtx.restore();
    return true;
  }

  function applyLandmarkSkin(outCtx, analysis, style, intensity) {
    const { w, h, landmarks, baseCanvas } = analysis;
    if (!landmarks) return false;
    const low = (style || "").toLowerCase();

    // Softly blurred copy masked ONLY to face oval MINUS eyes/eyebrows/lips
    const maskC = document.createElement("canvas");
    maskC.width = w;
    maskC.height = h;
    const mctx = maskC.getContext("2d");
    mctx.fillStyle = "#fff";
    mctx.filter = "blur(4px)";
    tracePoly(mctx, landmarks, FACE_OVAL, w, h);
    mctx.fill();
    mctx.globalCompositeOperation = "destination-out";
    mctx.filter = "blur(2px)";
    [LEFT_EYE, RIGHT_EYE, OUTER_LIPS, LEFT_EYEBROW, RIGHT_EYEBROW].forEach((p) => {
      tracePoly(mctx, landmarks, p, w, h);
      mctx.fill();
    });

    const smoothC = document.createElement("canvas");
    smoothC.width = w;
    smoothC.height = h;
    const sctx = smoothC.getContext("2d");
    sctx.filter = `blur(${Math.max(2, Math.round(w * 0.006))}px)`;
    sctx.drawImage(baseCanvas, 0, 0);
    sctx.filter = "none";
    sctx.globalCompositeOperation = "destination-in";
    sctx.drawImage(maskC, 0, 0);

    outCtx.save();
    outCtx.globalAlpha = Math.min(0.52, intensity * 0.52);
    outCtx.drawImage(smoothC, 0, 0);

    if (low.includes("ışıltı") || low.includes("nem")) {
      outCtx.globalCompositeOperation = "soft-light";
      outCtx.globalAlpha = Math.min(0.18, intensity * 0.18);
      outCtx.fillStyle = "#FFE7C4";
      outCtx.fillRect(0, 0, w, h);
    } else if (low.includes("mat")) {
      outCtx.globalCompositeOperation = "multiply";
      outCtx.globalAlpha = Math.min(0.08, intensity * 0.08);
      outCtx.fillStyle = "#EDE6DC";
      outCtx.fillRect(0, 0, w, h);
    }
    outCtx.restore();
    return true;
  }

  // Real 21-point Google MediaPipe HandLandmarker nail polish AR (Apache-2.0, 0 TL).
  // Honestly returns applied=false when no hand is detected in the image.
  async function applyHandNailPolish(outCtx, analysis, style, color, intensity) {
    const { w, h, baseCanvas } = analysis;
    const handModel = await ensureHandLandmarker();
    const res = handModel.detect(baseCanvas);
    const hands = res && res.landmarks ? res.landmarks : [];
    if (!hands || hands.length === 0) {
      return {
        applied: false,
        reason:
          "Fotoğrafta el / parmak tespit edilemedi. Gerçek oje denemesi için elinizin net göründüğü bir fotoğraf yükleyin.",
      };
    }

    const low = (style || "").toLowerCase();
    const [cr, cg, cb] = makeColorSpec(color);
    const isFrench = low.includes("french");
    const isGoldArt = low.includes("gold") || low.includes("minimal");
    const nailFill = isFrench ? [232, 200, 202] : [cr, cg, cb];
    const fingerPairs = [
      [3, 4],
      [7, 8],
      [11, 12],
      [15, 16],
      [19, 20],
    ];

    let painted = 0;
    for (const lm of hands) {
      if (!lm || lm.length < 21) continue;
      for (const [dipIdx, tipIdx] of fingerPairs) {
        const dip = lm[dipIdx];
        const tip = lm[tipIdx];
        const vx = (tip.x - dip.x) * w;
        const vy = (tip.y - dip.y) * h;
        const segLen = Math.hypot(vx, vy);
        if (segLen < 6) continue;
        const angle = Math.atan2(vy, vx);
        const cx = (dip.x * 0.25 + tip.x * 0.75) * w;
        const cy = (dip.y * 0.25 + tip.y * 0.75) * h;
        const rx = segLen * 0.34;
        const ry = segLen * (dipIdx === 3 ? 0.23 : 0.19);

        outCtx.save();
        outCtx.translate(cx, cy);
        outCtx.rotate(angle);

        // Base glossy gel nail shape
        outCtx.globalAlpha = Math.min(0.84, 0.48 + intensity * 0.36);
        outCtx.fillStyle = `rgb(${nailFill[0]},${nailFill[1]},${nailFill[2]})`;
        outCtx.beginPath();
        outCtx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
        outCtx.fill();

        // Clip inside nail ellipse for French tip / gold accent / specular sheen
        outCtx.clip();

        if (isFrench) {
          outCtx.fillStyle = "rgba(250, 248, 245, 0.92)";
          outCtx.beginPath();
          outCtx.ellipse(rx * 0.52, 0, rx * 0.62, ry * 1.15, 0, 0, Math.PI * 2);
          outCtx.fill();
        }
        if (isGoldArt) {
          outCtx.strokeStyle = "rgba(212, 175, 55, 0.92)";
          outCtx.lineWidth = Math.max(1, ry * 0.22);
          outCtx.beginPath();
          outCtx.moveTo(-rx * 0.2, -ry);
          outCtx.lineTo(rx * 0.35, ry);
          outCtx.stroke();
        }
        // Glossy gel specular reflection highlight
        outCtx.globalCompositeOperation = "screen";
        outCtx.fillStyle = "rgba(255, 255, 255, 0.46)";
        outCtx.beginPath();
        outCtx.ellipse(-rx * 0.08, -ry * 0.36, rx * 0.56, ry * 0.22, -0.06, 0, Math.PI * 2);
        outCtx.fill();

        outCtx.restore();
        painted++;
      }
    }

    return painted > 0
      ? {
          applied: true,
          paintedCount: painted,
        }
      : {
          applied: false,
          reason: "Parmak uçları yeterince net görünmüyor. Daha yakın bir el fotoğrafı deneyin.",
        };
  }

  window.oznaroVision = {
    isSupported() {
      return typeof WebAssembly !== "undefined" && typeof document !== "undefined";
    },
    async analyze(dataUrl) {
      try {
        const a = await analyzeDataUrl(dataUrl);
        return JSON.stringify({
          ok: true,
          engine: "MediaPipe Tasks Vision (478 Nokta + Saç Segmentasyonu + El Takibi)",
          hasFace: !!a.landmarks,
          hasHairMask: !!a.hairMask && a.hairRatio >= 0.005,
          hairRatio: a.hairRatio,
          undertone: a.undertone,
          meanLuma: a.meanLuma,
          faceMetrics: a.faceMetrics,
          processingMs: a.processingMs,
        });
      } catch (e) {
        return JSON.stringify({ ok: false, error: String(e && e.message ? e.message : e) });
      }
    },
    async renderTryOn(paramsJson) {
      const t0 = performance.now();
      try {
        const params = JSON.parse(paramsJson);
        const {
          dataUrl,
          module,
          style,
          color,
          beardStyle,
          intensity,
          hairLength,
          hairVolume,
          lipFinish,
        } = params;
        const key = dataUrl.slice(0, 64) + "_" + dataUrl.length;
        const analysis =
          lastAnalysis && lastKey === key
            ? lastAnalysis
            : await analyzeDataUrl(dataUrl);

        const outCanvas = document.createElement("canvas");
        outCanvas.width = analysis.w;
        outCanvas.height = analysis.h;
        const outCtx = outCanvas.getContext("2d");
        outCtx.drawImage(analysis.baseCanvas, 0, 0);

        const amt = Math.max(0.15, Math.min(1.0, Number(intensity) || 0.78));
        let effectNote = "";
        let appliedRealMask = false;

        if (module === "hairBeard") {
          const hairRes = applyHairMaskColor(
            outCtx,
            analysis,
            style,
            color,
            amt,
            hairLength,
            hairVolume
          );
          const beardOk = applyBeardOverlay(
            outCtx,
            analysis,
            beardStyle,
            color,
            amt
          );
          appliedRealMask = hairRes.applied || beardOk;
          effectNote = hairRes.applied
            ? "Gerçek saç maskesiyle doğal parlaklık ve hacim korunarak uygulandı."
            : hairRes.reason || "Saç bölgesi tespit edilemedi.";
          if (hairRes.hasFadeCue) {
            effectNote += " Şakak/yan fade tonlaması eklendi (tam kesim şekli değişikliği HD sunucu motorundadır).";
          }
          if (beardOk) {
            effectNote += " Yüz hatlarına oturan sakal/bıyık tonlaması eklendi.";
          }
        } else if (module === "makeup") {
          appliedRealMask = applyLandmarkMakeup(
            outCtx,
            analysis,
            style,
            amt,
            lipFinish
          );
          effectNote = appliedRealMask
            ? "Ruj, allık, kontür, far ve kirpik efektleri yüz noktalarına göre uygulandı."
            : "Yüz noktaları tespit edilemedi; düz açılı net bir fotoğraf deneyin.";
        } else if (module === "eyebrows") {
          appliedRealMask = applyLandmarkEyebrows(outCtx, analysis, color, amt);
          effectNote = appliedRealMask
            ? "Doğal kaş konturuna göre gözlere taşmadan uygulandı."
            : "Kaş noktaları tespit edilemedi.";
        } else if (module === "skin") {
          appliedRealMask = applyLandmarkSkin(outCtx, analysis, style, amt);
          effectNote = appliedRealMask
            ? "Göz, kaş ve dudaklar korunarak doğal cilt ton dengesi uygulandı."
            : "Yüz konturu tespit edilemedi.";
        } else if (module === "nails") {
          const nailRes = await applyHandNailPolish(
            outCtx,
            analysis,
            style,
            color,
            amt
          );
          appliedRealMask = nailRes.applied;
          effectNote = nailRes.applied
            ? `Gerçek el takibiyle ${nailRes.paintedCount} tırnak üzerinde parlak oje önizlemesi uygulandı.`
            : nailRes.reason;
        }

        const outDataUrl = outCanvas.toDataURL("image/png");
        return JSON.stringify({
          ok: true,
          engine: "MediaPipe Neural Engine",
          usedRealMask: appliedRealMask,
          hasFace: !!analysis.landmarks,
          hasHairMask: !!analysis.hairMask && analysis.hairRatio >= 0.005,
          faceMetrics: analysis.faceMetrics,
          undertone: analysis.undertone,
          effectNote,
          processingMs: Math.round(performance.now() - t0),
          pngDataUrl: outDataUrl,
        });
      } catch (e) {
        return JSON.stringify({ ok: false, error: String(e && e.message ? e.message : e) });
      }
    },
  };
})();
