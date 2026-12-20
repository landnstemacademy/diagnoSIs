(function (root) {
  "use strict";

  const IMAGE_SIZE = 224;

  function roundToEven(value) {
    const lower = Math.floor(value);
    const fraction = value - lower;
    if (fraction < 0.5) return lower;
    if (fraction > 0.5) return lower + 1;
    return lower % 2 === 0 ? lower : lower + 1;
  }

  function axisWeights(inputSize, outputSize, firstOutput, outputLength) {
    const scale = inputSize / outputSize;
    const filterScale = Math.max(scale, 1);
    const weights = [];

    for (let output = firstOutput; output < firstOutput + outputLength; output += 1) {
      const center = (output + 0.5) * scale;
      const firstInput = Math.max(
        0,
        Math.floor(center - filterScale + 0.5),
      );
      const endInput = Math.min(
        inputSize,
        Math.floor(center + filterScale + 0.5),
      );
      const taps = [];
      let total = 0;
      for (let input = firstInput; input < endInput; input += 1) {
        const weight = Math.max(
          0,
          1 - Math.abs((input + 0.5 - center) / filterScale),
        );
        if (weight > 0) {
          taps.push([input, weight]);
          total += weight;
        }
      }
      weights.push(taps.map(([input, weight]) => [input, weight / total]));
    }

    return weights;
  }

  function createImageTensorData(rgba, width, height) {
    if (
      !(rgba instanceof Uint8Array || rgba instanceof Uint8ClampedArray) ||
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width < 1 ||
      height < 1 ||
      rgba.length !== width * height * 4
    ) {
      throw new TypeError("Invalid RGBA image data.");
    }

    const shortEdge = Math.min(width, height);
    const resizedWidth = Math.max(
      IMAGE_SIZE,
      Math.floor((IMAGE_SIZE * width) / shortEdge),
    );
    const resizedHeight = Math.max(
      IMAGE_SIZE,
      Math.floor((IMAGE_SIZE * height) / shortEdge),
    );
    const left = roundToEven((resizedWidth - IMAGE_SIZE) / 2);
    const top = roundToEven((resizedHeight - IMAGE_SIZE) / 2);
    const horizontalWeights =
      resizedWidth === width
        ? Array.from({ length: IMAGE_SIZE }, (_, x) => [[left + x, 1]])
        : axisWeights(width, resizedWidth, left, IMAGE_SIZE);
    const verticalWeights =
      resizedHeight === height
        ? Array.from({ length: IMAGE_SIZE }, (_, y) => [[top + y, 1]])
        : axisWeights(height, resizedHeight, top, IMAGE_SIZE);
    const horizontal = new Uint8Array(height * IMAGE_SIZE * 3);

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        const outputPixel = (y * IMAGE_SIZE + x) * 3;
        for (let channel = 0; channel < 3; channel += 1) {
          let value = 0;
          for (const [sourceX, weight] of horizontalWeights[x]) {
            const sourceIndex = (y * width + sourceX) * 4 + channel;
            value += rgba[sourceIndex] * weight;
          }
          horizontal[outputPixel + channel] = Math.floor(value + 0.5);
        }
      }
    }

    const plane = IMAGE_SIZE * IMAGE_SIZE;
    const tensor = new Float32Array(3 * plane);
    for (let y = 0; y < IMAGE_SIZE; y += 1) {
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        const outputPixel = y * IMAGE_SIZE + x;
        for (let channel = 0; channel < 3; channel += 1) {
          let value = 0;
          for (const [sourceY, weight] of verticalWeights[y]) {
            const sourceIndex = (sourceY * IMAGE_SIZE + x) * 3 + channel;
            value += horizontal[sourceIndex] * weight;
          }
          tensor[channel * plane + outputPixel] =
            Math.floor(value + 0.5) / 255;
        }
      }
    }

    return tensor;
  }

  root.createInfectionImageTensorData = createImageTensorData;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { createImageTensorData };
  }
})(globalThis);
