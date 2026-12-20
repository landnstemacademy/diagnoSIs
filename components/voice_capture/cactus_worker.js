const CACHE_NAME = "team-1-cactus-wasm-v4";
const OUTPUT_CAPACITY = 65_536;
const MAX_TRANSCRIPT_LENGTH = 10_000;

const ASSETS = {
  runtimeScript: {
    name: "Cactus WebAssembly JavaScript runtime",
    url: "https://huggingface.co/Cactus-Compute/cactus/resolve/d5ad8824d2f5305114f9b2eceb1e7c682b4edfc1/releases/4.0.0/wasm/cactus.js",
    size: 63_150,
    sha256: "bb61bcf0c48712bfb9cd0ade8f0748889dfde9944ac308220f42afbc605f82bc",
  },
  runtimeWasm: {
    name: "Cactus WebAssembly engine",
    url: "https://huggingface.co/Cactus-Compute/cactus/resolve/d5ad8824d2f5305114f9b2eceb1e7c682b4edfc1/releases/4.0.0/wasm/cactus.wasm",
    size: 1_241_703,
    sha256: "4198b30795ded7739fe6c9e80bf26d5a844767c081574d40c8dc0487cde8b4b6",
  },
  needle: {
    name: "Needle 3 model",
    url: "https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/needle3.cact",
    size: 35_335_380,
    sha256: "c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38",
  },
  whistle: {
    name: "Whistle speech model",
    url: "https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact",
    size: 16_919_407,
    sha256: "b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb",
  },
};

let runtimePromise;
let enginePromise;
let loadedModels = 0;
let configuredExtraction;
let operationQueue = Promise.resolve();

function sendProgress(message, operation, requestId, percentage) {
  self.postMessage({ type: "progress", message, operation, requestId, percentage });
}

function digestHex(bytes) {
  return crypto.subtle.digest("SHA-256", bytes).then((digest) =>
    Array.from(new Uint8Array(digest), (byte) =>
      byte.toString(16).padStart(2, "0"),
    ).join(""),
  );
}

async function readVerifiedAsset(asset, operation, requestId) {
  let cache = null;
  try {
    if (self.caches) cache = await caches.open(CACHE_NAME);
  } catch {
    sendProgress(
      "Browser storage is unavailable; verified assets will not persist.",
      operation,
      requestId,
    );
  }
  const cacheKey = new Request(
    `${self.location.origin}/__cactus_assets__/${asset.sha256}`,
  );
  const cached = cache ? await cache.match(cacheKey) : null;
  if (cached) {
    const bytes = await cached.arrayBuffer();
    if (
      bytes.byteLength === asset.size &&
      (await digestHex(bytes)) === asset.sha256
    ) {
      sendProgress(`Using cached ${asset.name}`, operation, requestId, 100);
      return new Uint8Array(bytes);
    }
    await cache.delete(cacheKey);
  }

  sendProgress(`Downloading ${asset.name}…`, operation, requestId, 0);
  const response = await fetch(asset.url, { mode: "cors", cache: "no-cache" });
  if (!response.ok) {
    throw new Error(`${asset.name} download failed (HTTP ${response.status}).`);
  }

  const chunks = [];
  let received = 0;
  if (response.body) {
    const reader = response.body.getReader();
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      sendProgress(
        `Downloading ${asset.name}…`,
        operation,
        requestId,
        Math.min(99, Math.floor((received / asset.size) * 100)),
      );
    }
  } else {
    const bytes = new Uint8Array(await response.arrayBuffer());
    chunks.push(bytes);
    received = bytes.byteLength;
  }

  if (received !== asset.size) {
    throw new Error(
      `${asset.name} had an unexpected size (${received} bytes; expected ${asset.size}).`,
    );
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  if ((await digestHex(bytes)) !== asset.sha256) {
    throw new Error(`${asset.name} failed its SHA-256 integrity check.`);
  }
  let persistent = Boolean(cache);
  if (cache) {
    try {
      await cache.put(cacheKey, new Response(bytes));
    } catch {
      persistent = false;
    }
  }
  sendProgress(
    persistent
      ? `Downloaded and verified ${asset.name}`
      : `Verified ${asset.name}; browser storage is unavailable, so it will need to be downloaded again next time.`,
    operation,
    requestId,
    100,
  );
  return bytes;
}

async function getRuntime(operation, requestId) {
  if (!runtimePromise) {
    runtimePromise = (async () => {
      const scriptBytes = await readVerifiedAsset(
        ASSETS.runtimeScript,
        operation,
        requestId,
      );
      const wasmBytes = await readVerifiedAsset(
        ASSETS.runtimeWasm,
        operation,
        requestId,
      );
      const scriptUrl = URL.createObjectURL(
        new Blob([scriptBytes], { type: "text/javascript" }),
      );
      try {
        importScripts(scriptUrl);
      } finally {
        URL.revokeObjectURL(scriptUrl);
      }
      if (typeof self.createCactus !== "function") {
        throw new Error("The verified Cactus runtime did not expose its loader.");
      }
      return self.createCactus({ wasmBinary: wasmBytes });
    })().catch((error) => {
      runtimePromise = null;
      throw error;
    });
  }
  return runtimePromise;
}

async function getEngine(operation, requestId) {
  if (!enginePromise) {
    enginePromise = getRuntime(operation, requestId).catch((error) => {
      enginePromise = null;
      throw error;
    });
  }
  return enginePromise;
}

function engineError(module, operation, code) {
  const message = module.cwrap("cactus_last_error", "string", [])();
  return new Error(
    message || `Cactus ${operation} failed (code ${code}).`,
  );
}

async function loadModel(module, name, operation, requestId) {
  const flag = name === "needle" ? 1 : 2;
  if (loadedModels & flag) return;
  const asset = ASSETS[name];
  const bytes = await readVerifiedAsset(asset, operation, requestId);
  const pointer = module._malloc(bytes.byteLength);
  if (!pointer) throw new Error(`Not enough memory to load ${asset.name}.`);
  try {
    module.HEAPU8.set(bytes, pointer);
    const code = module.cwrap("cactus_load", "number", ["number", "number"])(
      pointer,
      BigInt(bytes.byteLength),
    );
    if (code < 0) throw engineError(module, "model load", code);
    loadedModels |= flag;
  } finally {
    module._free(pointer);
  }
}

async function transcribe(message) {
  const { eventId, samplesBuffer } = message;
  const samples = new Float32Array(samplesBuffer);
  if (!samples.length || samples.length > 16_000 * 60) {
    throw new Error("Recording must contain up to 60 seconds of audio.");
  }
  const module = await getEngine("transcribe", eventId);
  await loadModel(module, "whistle", "transcribe", eventId);

  const pcmPointer = module._malloc(samples.byteLength);
  const outputPointer = module._malloc(OUTPUT_CAPACITY);
  if (!pcmPointer || !outputPointer) {
    if (pcmPointer) module._free(pcmPointer);
    if (outputPointer) module._free(outputPointer);
    throw new Error("Not enough memory to transcribe this recording.");
  }
  try {
    new Float32Array(module.HEAPU8.buffer, pcmPointer, samples.length).set(samples);
    module.HEAPU8.fill(0, outputPointer, outputPointer + OUTPUT_CAPACITY);
    const code = module.cwrap(
      "cactus_transcribe",
      "number",
      ["number", "number", "string", "string", "number", "number", "number"],
    )(
      pcmPointer,
      samples.length,
      null,
      null,
      0,
      outputPointer,
      OUTPUT_CAPACITY,
    );
    if (code < 0) throw engineError(module, "transcription", code);
    const result = JSON.parse(module.UTF8ToString(outputPointer));
    const transcript = result?.text;
    if (typeof transcript !== "string" || !transcript.trim()) {
      throw new Error("Whistle could not detect speech. Try recording again.");
    }
    self.postMessage({
      type: "transcription_complete",
      eventId,
      transcript: transcript.trim(),
    });
  } finally {
    module._free(pcmPointer);
    module._free(outputPointer);
  }
}

async function extract(message) {
  const { requestId, transcript, tool, system } = message;
  if (typeof transcript !== "string" || !transcript.trim()) {
    throw new Error("Enter or record a transcript before extracting fields.");
  }
  if (transcript.length > MAX_TRANSCRIPT_LENGTH) {
    throw new Error("Transcript is too long to extract case details.");
  }
  if (
    !tool ||
    typeof tool.name !== "string" ||
    !tool.parameters ||
    typeof system !== "string"
  ) {
    throw new Error("The case-extraction configuration is invalid.");
  }

  const module = await getEngine("extract", requestId);
  await loadModel(module, "needle", "extract", requestId);
  const toolJson = JSON.stringify([tool]);
  const configKey = JSON.stringify([system, toolJson]);
  if (configuredExtraction !== configKey) {
    const code = module.cwrap(
      "cactus_init",
      "number",
      ["string", "string", "string"],
    )(system, toolJson, null);
    if (code < 0) throw engineError(module, "initialization", code);
    configuredExtraction = configKey;
  }

  const outputPointer = module._malloc(OUTPUT_CAPACITY);
  if (!outputPointer) throw new Error("Not enough memory to extract case details.");
  try {
    module.HEAPU8.fill(0, outputPointer, outputPointer + OUTPUT_CAPACITY);
    const code = module.cwrap(
      "cactus_complete",
      "number",
      ["string", "number", "number", "number", "number", "number"],
    )(transcript.trim(), 0, 0, 512, outputPointer, OUTPUT_CAPACITY);
    if (code < 0) throw engineError(module, "extraction", code);
    const result = JSON.parse(module.UTF8ToString(outputPointer));
    const calls = result?.function_calls || result?.suppressed_calls || [];
    const call = calls.find((candidate) => candidate?.name === tool.name);
    const extraction =
      call?.arguments &&
      typeof call.arguments === "object" &&
      !Array.isArray(call.arguments)
        ? call.arguments
        : {};
    self.postMessage({
      type: "extraction_complete",
      requestId,
      transcript,
      extraction,
    });
  } finally {
    module._cactus_reset();
    module._free(outputPointer);
  }
}

async function handleMessage(message) {
  try {
    if (message.type === "transcribe") {
      await transcribe(message);
    } else if (message.type === "extract") {
      await extract(message);
    }
  } catch (error) {
    self.postMessage({
      type: "inference_error",
      operation: message.type,
      eventId: message.eventId,
      requestId: message.requestId,
      message: error instanceof Error ? error.message : String(error),
    });
  }
}

self.onmessage = (event) => {
  const message = event.data || {};
  operationQueue = operationQueue.then(() => handleMessage(message));
};
