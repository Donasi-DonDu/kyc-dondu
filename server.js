<<<<<<< HEAD
require("dotenv").config();
const path = require("path");
const express = require("express");
const multer = require("multer");
const sharp = require("sharp");
const { createWorker } = require("tesseract.js");
require("@tensorflow/tfjs-node");
const faceapi = require("@vladmandic/face-api");

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 }, // 10 MB
});

const PORT = Number(process.env.PORT || 3001);
const API_KEY = process.env.KYC_API_KEY || "";
const DISTANCE_THRESHOLD = Number(process.env.KYC_DISTANCE_THRESHOLD || 0.6);

let modelsReady = false;
let ocrWorker = null;

async function initEngines() {
  await faceapi.tf.setBackend("tensorflow");
  await faceapi.tf.ready();

  const modelPath = path.join(
    __dirname,
    "node_modules",
    "@vladmandic",
    "face-api",
    "model",
  );
  await faceapi.nets.ssdMobilenetv1.loadFromDisk(modelPath);
  await faceapi.nets.faceLandmark68Net.loadFromDisk(modelPath);
  await faceapi.nets.faceRecognitionNet.loadFromDisk(modelPath);

  ocrWorker = await createWorker("eng");
  modelsReady = true;
  console.log(
    `[KYC] Ready (backend: ${faceapi.tf.getBackend()}, threshold: ${DISTANCE_THRESHOLD})`,
  );
}

async function bufferToTensor(buffer) {
  const { data, info } = await sharp(buffer)
    .rotate() // auto-orient EXIF dari kamera HP
    .resize({
      width: 1024,
      height: 1024,
      fit: "inside",
      withoutEnlargement: true,
    })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  return faceapi.tf.tensor3d(
    new Uint8Array(data),
    [info.height, info.width, info.channels],
    "int32",
  );
}

async function detectFaceDescriptor(buffer) {
  const tensor = await bufferToTensor(buffer);
  try {
    const options = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.35 });
    const result = await faceapi
      .detectSingleFace(tensor, options)
      .withFaceLandmarks()
      .withFaceDescriptor();
    return result ? result.descriptor : null;
  } finally {
    tensor.dispose();
  }
}

function normalizeOcrDigits(input) {
  return input
    .replace(/[OoDdQ]/g, "0")
    .replace(/[Iil|!]/g, "1")
    .replace(/[Zz]/g, "2")
    .replace(/[Ss]/g, "5")
    .replace(/[Bb]/g, "8");
}

function parseNikFromText(rawText) {
  if (!rawText) return null;

  const lines = rawText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  // Prioritaskan baris yang mengandung kata NIK, lalu sisanya
  const orderedLines = [
    ...lines.filter((l) => /n\s*[i1l]\s*k/i.test(l)),
    ...lines.filter((l) => !/n\s*[i1l]\s*k/i.test(l)),
  ];

  for (const line of orderedLines) {
    // 1. Cek langsung setelah buang spasi/pemisah di dalam baris
    const compactRaw = line.replace(/[\s\-.:]+/g, "");
    const exact = compactRaw.match(/(?<!\d)\d{16}(?!\d)/);
    if (exact) return exact[0];

    // 2. Normalisasi karakter OCR hanya pada bagian setelah label NIK atau baris dominan angka
    const hasNikLabel = /n\s*[i1l]\s*k/i.test(line);
    const stripped = line.replace(/^.*?n\s*[i1l]\s*k\s*[:;.\-]?\s*/i, "");
    const digitCount = (stripped.match(/\d/g) || []).length;

    if (!hasNikLabel && digitCount < 10) {
      continue;
    }

    const normalized = normalizeOcrDigits(stripped).replace(/[\s\-.:]+/g, "");
    const match = normalized.match(/(?<!\d)\d{16}(?!\d)/);
    if (match) return match[0];
  }

  return null;
}

async function recognizeWithParams(imageBuffer, params) {
  try {
    await ocrWorker.setParameters(params);
    const { data } = await ocrWorker.recognize(imageBuffer);
    return data.text || "";
  } finally {
    await ocrWorker.setParameters({
      tessedit_char_whitelist: "",
      tessedit_pageseg_mode: "3",
    });
  }
}

function findNikLineBbox(blocks) {
  if (!Array.isArray(blocks)) return null;

  for (const block of blocks) {
    for (const paragraph of block.paragraphs || []) {
      for (const line of paragraph.lines || []) {
        if (/n\s*[i1l]\s*k/i.test(line.text || "") && line.bbox) {
          return line.bbox;
        }
      }
    }
  }

  return null;
}

async function extractNikFromKtp(buffer) {
  const debugOcr = process.env.KYC_DEBUG_OCR === "true";

  // Materialize hasil rotate() + buang alpha agar extractChannel('blue') aman untuk RGB/RGBA
  const rotatedBuffer = await sharp(buffer).rotate().removeAlpha().toBuffer();
  const baseMeta = await sharp(rotatedBuffer).metadata();
  const hasRgb = (baseMeta.channels || 0) >= 3;

  // Blue channel membuat background biru/cyan e-KTP menjadi putih terang, teks hitam NIK makin kontras
  const fullTargetWidth = 1800;
  const fullPipeline = sharp(rotatedBuffer).resize({ width: fullTargetWidth });
  const fullEnhanced = await (
    hasRgb ? fullPipeline.extractChannel("blue") : fullPipeline.grayscale()
  )
    .normalize()
    .sharpen()
    .png()
    .toBuffer();

  const fullMeta = await sharp(fullEnhanced).metadata();
  const fullWidth = fullMeta.width || fullTargetWidth;
  const fullHeight = fullMeta.height || 1100;

  // Pass 1: Full KTP (blue channel) + ambil koordinat baris (blocks: true)
  const resFull = await ocrWorker.recognize(fullEnhanced, {}, { blocks: true });
  if (debugOcr)
    console.log("[KYC OCR Pass 1 - Full Blue]:\n", resFull.data.text);

  const nik1 = parseNikFromText(resFull.data.text);
  if (nik1) return nik1;

  // Pass 2: Dynamic crop tepat di baris NIK menggunakan bbox dari Pass 1 + PSM 7 (single line)
  const nikBbox = findNikLineBbox(resFull.data.blocks);
  if (nikBbox) {
    const lineHeight = Math.max(20, nikBbox.y1 - nikBbox.y0);
    const padY = Math.floor(lineHeight * 0.45);
    const padX = Math.floor(lineHeight * 0.5);
    const left = Math.max(0, Math.floor(nikBbox.x0 - padX));
    const top = Math.max(0, Math.floor(nikBbox.y0 - padY));
    // Perluas ke kanan sampai 80% lebar KTP agar tidak terpotong jika hanya label NIK yang terdeteksi
    const right = Math.min(
      fullWidth,
      Math.max(Math.ceil(nikBbox.x1 + padX * 2), Math.floor(fullWidth * 0.8)),
    );
    const bottom = Math.min(fullHeight, Math.ceil(nikBbox.y1 + padY));
    const cropW = right - left;
    const cropH = bottom - top;

    if (cropW > 20 && cropH > 10) {
      const stripBase = await sharp(fullEnhanced)
        .extract({ left, top, width: cropW, height: cropH })
        .resize({ height: 140 })
        .normalize()
        .sharpen()
        .png()
        .toBuffer();

      const stripVariants = [
        { label: "BBox Blue", buf: stripBase },
        {
          label: "BBox Threshold 155",
          buf: await sharp(stripBase).threshold(155).png().toBuffer(),
        },
        {
          label: "BBox Threshold 125",
          buf: await sharp(stripBase).threshold(125).png().toBuffer(),
        },
      ];

      for (const variant of stripVariants) {
        const text = await recognizeWithParams(variant.buf, {
          tessedit_pageseg_mode: "7",
          tessedit_char_whitelist: "0123456789 ",
        });
        if (debugOcr)
          console.log(`[KYC OCR Pass 2 - ${variant.label}]:`, text.trim());
        const nik = parseNikFromText(text);
        if (nik) return nik;
      }
    }
  }

  // Pass 3: Fallback full KTP + binary threshold (blue channel)
  const fullThreshold = await sharp(fullEnhanced)
    .threshold(140)
    .png()
    .toBuffer();
  const resThreshold = await ocrWorker.recognize(fullThreshold);
  if (debugOcr)
    console.log(
      "[KYC OCR Pass 3 - Full Blue Threshold]:\n",
      resThreshold.data.text,
    );

  return parseNikFromText(resThreshold.data.text);
}

// Middleware cek X-API-Key
function verifyApiKey(req, res, next) {
  if (API_KEY && req.header("X-API-Key") !== API_KEY) {
    return res
      .status(401)
      .json({ success: false, message: "Unauthorized API Key" });
  }
  next();
}

app.get("/health", (_req, res) => {
  res.json({
    success: true,
    ready: modelsReady,
    backend: faceapi.tf.getBackend(),
  });
});

app.post(
  "/verify-kyc",
  verifyApiKey,
  upload.fields([
    { name: "ktp_image", maxCount: 1 },
    { name: "selfie_image", maxCount: 1 },
  ]),
  async (req, res) => {
    try {
      if (!modelsReady) {
        return res
          .status(503)
          .json({ success: false, message: "KYC models are still loading." });
      }

      const ktpFile = req.files?.ktp_image?.[0];
      const selfieFile = req.files?.selfie_image?.[0];

      if (!ktpFile || !selfieFile) {
        return res.status(422).json({
          success: false,
          message: "ktp_image and selfie_image are required.",
        });
      }

      const [ktpDescriptor, selfieDescriptor, extractedNik] = await Promise.all(
        [
          detectFaceDescriptor(ktpFile.buffer),
          detectFaceDescriptor(selfieFile.buffer),
          extractNikFromKtp(ktpFile.buffer),
        ],
      );

      const faceDetectedInKtp = Boolean(ktpDescriptor);
      const faceDetectedInSelfie = Boolean(selfieDescriptor);

      let similarityScore = 0;
      let isMatched = false;
      let kycNotes = "";

      if (!faceDetectedInKtp) {
        kycNotes = "Wajah tidak terdeteksi pada foto KTP.";
      } else if (!faceDetectedInSelfie) {
        kycNotes = "Wajah tidak terdeteksi pada foto selfie.";
      } else {
        const distance = faceapi.euclideanDistance(
          ktpDescriptor,
          selfieDescriptor,
        );
        similarityScore = Number(Math.max(0, 1 - distance).toFixed(2));
        isMatched = distance <= DISTANCE_THRESHOLD;
        kycNotes = isMatched
          ? `Wajah cocok (distance: ${distance.toFixed(3)}, similarity: ${similarityScore}).`
          : `Wajah tidak cocok (distance: ${distance.toFixed(3)}, similarity: ${similarityScore}).`;
      }
=======
const express = require('express');
const multer = require('multer');
const path = require('path');
const tf = require('@tensorflow/tfjs');
require('@tensorflow/tfjs-backend-wasm');
const faceapi = require('@vladmandic/face-api/dist/face-api.node-wasm.js');
const { Jimp } = require('jimp');
const { createWorker } = require('tesseract.js');

const app = express();
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 5 * 1024 * 1024 } });
const PORT = process.env.PORT || 3000;
const API_KEY = process.env.KYC_SERVICE_API_KEY;

let modelsLoaded = false;

async function initModels() {
  if (modelsLoaded) return;
  await tf.setBackend('wasm');
  await tf.ready();

  const modelPath = path.join(__dirname, 'models');
  await Promise.all([
    faceapi.nets.tinyFaceDetector.loadFromDisk(modelPath),
    faceapi.nets.faceLandmark68Net.loadFromDisk(modelPath),
    faceapi.nets.faceRecognitionNet.loadFromDisk(modelPath),
  ]);
  modelsLoaded = true;
}

async function bufferToTensor(buffer) {
  const image = await Jimp.read(buffer);
  if (image.bitmap.width > 800) {
    image.resize({ w: 800 });
  }
  const { width, height, data } = image.bitmap;
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    rgb[j] = data[i];
    rgb[j + 1] = data[i + 1];
    rgb[j + 2] = data[i + 2];
  }
  return tf.tensor3d(rgb, [height, width, 3], 'int32');
}

async function compareFaces(ktpBuffer, selfieBuffer) {
  await initModels();
  const ktpTensor = await bufferToTensor(ktpBuffer);
  const selfieTensor = await bufferToTensor(selfieBuffer);

  try {
    const options = new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.4 });
    const ktpFace = await faceapi.detectSingleFace(ktpTensor, options).withFaceLandmarks().withFaceDescriptor();
    const selfieFace = await faceapi.detectSingleFace(selfieTensor, options).withFaceLandmarks().withFaceDescriptor();

    if (!ktpFace || !selfieFace) {
      return {
        face_detected_in_ktp: Boolean(ktpFace),
        face_detected_in_selfie: Boolean(selfieFace),
        distance: null,
        similarity_score: 0,
        is_matched: false,
      };
    }

    const distance = faceapi.euclideanDistance(ktpFace.descriptor, selfieFace.descriptor);
    return {
      face_detected_in_ktp: true,
      face_detected_in_selfie: true,
      distance: Number(distance.toFixed(4)),
      similarity_score: Math.max(0, Number((1 - distance).toFixed(4))),
      is_matched: distance < 0.55,
    };
  } finally {
    ktpTensor.dispose();
    selfieTensor.dispose();
  }
}

async function extractNik(ktpBuffer) {
  const worker = await createWorker('eng');
  try {
    const { data: { text } } = await worker.recognize(ktpBuffer);
    for (const line of text.split('\n')) {
      if (/NIK/i.test(line) || /\d{14,16}/.test(line.replace(/\s+/g, ''))) {
        const cleaned = line
          .replace(/NIK/gi, '')
          .replace(/[:\s-]/g, '')
          .replace(/[OoQD]/g, '0')
          .replace(/[Il|]/g, '1')
          .replace(/Z/g, '2')
          .replace(/S/g, '5')
          .replace(/B/g, '8');
        const match = cleaned.match(/\d{16}/);
        if (match) return match[0];
      }
    }
    const fallback = text.replace(/\s+/g, '').match(/\d{16}/);
    return fallback ? fallback[0] : null;
  } finally {
    await worker.terminate();
  }
}

app.get('/health', (_req, res) => {
  res.json({ status: 'ok' });
});

app.post(
  '/verify-kyc',
  upload.fields([
    { name: 'ktp_image', maxCount: 1 },
    { name: 'selfie_image', maxCount: 1 },
  ]),
  async (req, res) => {
    const apiKey = req.headers['x-api-key'];
    if (!API_KEY || apiKey !== API_KEY) {
      return res.status(401).json({ message: 'Unauthorized' });
    }

    const ktpFile = req.files?.ktp_image?.[0];
    const selfieFile = req.files?.selfie_image?.[0];

    if (!ktpFile || !selfieFile) {
      return res.status(422).json({ message: 'ktp_image dan selfie_image wajib dikirim' });
    }

    try {
      const [faceResult, extractedNik] = await Promise.all([
        compareFaces(ktpFile.buffer, selfieFile.buffer),
        extractNik(ktpFile.buffer),
      ]);
>>>>>>> 91f6dcb09482f6356632b49ac8fcad9706105b71

      return res.json({
        success: true,
        data: {
          extracted_nik: extractedNik,
<<<<<<< HEAD
          face_detected_in_ktp: faceDetectedInKtp,
          face_detected_in_selfie: faceDetectedInSelfie,
          similarity_score: similarityScore,
          is_matched: isMatched,
          kyc_notes: kycNotes,
        },
      });
    } catch (err) {
      console.error("[KYC] Error:", err);
      return res.status(500).json({ success: false, message: err.message });
    }
  },
);

initEngines()
  .then(() => {
    app.listen(PORT, "127.0.0.1", () => {
      console.log(`[KYC] Listening on http://127.0.0.1:${PORT}`);
    });
  })
  .catch((err) => {
    console.error("[KYC] Failed to initialize:", err);
    process.exit(1);
  });
=======
          ...faceResult,
        },
      });
    } catch (error) {
      return res.status(500).json({ success: false, message: error.message });
    }
  }
);

app.listen(PORT, () => {
  console.log(`DonDu KYC API running on port ${PORT}`);
});
>>>>>>> 91f6dcb09482f6356632b49ac8fcad9706105b71
