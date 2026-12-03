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

      return res.json({
        success: true,
        data: {
          extracted_nik: extractedNik,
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
