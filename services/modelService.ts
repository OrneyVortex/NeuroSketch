
import * as tf from '@tensorflow/tfjs';
import { MnistData } from './mnistService';
import { TrainingLog, PredictionResult, CustomExample, ModelArchitecture } from '../types';
import { IMAGE_SIZE, NUM_CLASSES } from '../constants';

// RNN parameters
const RNN_UNITS = 64;

export const createModel = (architecture: ModelArchitecture = ModelArchitecture.LSTM): tf.Sequential => {
  const model = tf.sequential();

  // Input shape: [28, 28] -> 28 timesteps, 28 features per step
  const config = {
    units: RNN_UNITS,
    recurrentInitializer: 'glorotNormal' as any,
    inputShape: [IMAGE_SIZE, IMAGE_SIZE],
    returnSequences: false, // We only want the final output after reading the whole image
    name: 'rnn_layer'
  };

  let layer;
  switch (architecture) {
    case ModelArchitecture.SimpleRNN:
      layer = tf.layers.simpleRNN(config);
      break;
    case ModelArchitecture.GRU:
      layer = tf.layers.gru(config);
      break;
    case ModelArchitecture.LSTM:
    default:
      layer = tf.layers.lstm(config);
      break;
  }

  model.add(layer);
  model.add(tf.layers.dense({ units: NUM_CLASSES, activation: 'softmax', name: 'output_layer' }));

  const optimizer = tf.train.rmsprop(0.005);
  
  model.compile({
    optimizer: optimizer,
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });

  return model;
};

export const trainModelStep = async (
  model: tf.Sequential,
  data: MnistData,
  onLog: (log: TrainingLog) => void,
  totalBatches: number = 50,
  slowMode: boolean = false
) => {
  const batchSize = 64;
  
  for (let i = 0; i < totalBatches; i++) {
    const batch = data.nextTrainBatch(batchSize);
    
    const history = await model.fit(batch.xs, batch.labels, {
      batchSize: batchSize,
      validationSplit: 0.15,
      epochs: 1,
    });

    const loss = history.history.loss[0] as number;
    const accuracy = history.history.acc[0] as number;

    onLog({
      batch: i + 1,
      loss: parseFloat(loss.toFixed(4)),
      accuracy: parseFloat(accuracy.toFixed(4))
    });
    
    // Clean up tensors
    batch.xs.dispose();
    batch.labels.dispose();

    // Wait if slow mode
    if (slowMode) {
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    
    // Let UI render
    await tf.nextFrame();
  }
};

export const trainOnCustomData = async (
  model: tf.Sequential,
  examples: CustomExample[],
  onLog: (log: TrainingLog) => void
) => {
  if (examples.length === 0) return;

  // Convert custom examples to tensors
  const { xs, labels } = tf.tidy(() => {
    const batchImages: number[] = [];
    const batchLabels: number[] = [];

    examples.forEach(ex => {
       // Convert ImageData to tensor array logic
       const tensor = tf.browser.fromPixels(ex.imageData, 1);
       const resized = tf.image.resizeBilinear(tensor, [28, 28]);
       const normalized = resized.toFloat().div(255.0);
       const data = normalized.dataSync(); // Float32Array
       
       batchImages.push(...Array.from(data) as number[]);

       // One-hot encode label
       const labelOneHot = new Array(10).fill(0);
       labelOneHot[ex.label] = 1;
       batchLabels.push(...labelOneHot);
    });

    const xsTensor = tf.tensor3d(batchImages, [examples.length, 28, 28]);
    const labelsTensor = tf.tensor2d(batchLabels, [examples.length, 10]);

    return { xs: xsTensor, labels: labelsTensor };
  });

  // Train for multiple epochs since dataset is likely small
  const epochs = 10;
  
  for (let i = 0; i < epochs; i++) {
     const history = await model.fit(xs, labels, {
       batchSize: examples.length,
       epochs: 1,
       shuffle: true
     });

     const loss = history.history.loss[0] as number;
     const accuracy = history.history.acc[0] as number;

     onLog({
       batch: i + 1,
       loss: parseFloat(loss.toFixed(4)),
       accuracy: parseFloat(accuracy.toFixed(4))
     });
     
     await tf.nextFrame();
  }

  xs.dispose();
  labels.dispose();
};

// Helper to detect if canvas is empty (black)
const isCanvasBlank = (imageData: ImageData): boolean => {
  const data = imageData.data;
  // Check for any pixel with significant brightness (R, G, or B > 20)
  // We assume white drawing on black background
  for (let i = 0; i < data.length; i += 4) {
    if (data[i] > 20 || data[i+1] > 20 || data[i+2] > 20) {
      return false; // Found a drawn pixel
    }
  }
  return true; // All pixels are effectively black
};

export const predictDigit = (model: tf.Sequential, imageData: ImageData): PredictionResult | null => {
  // 0. Check if canvas is blank to avoid unnecessary computation and noise
  if (isCanvasBlank(imageData)) {
    return null;
  }

  return tf.tidy(() => {
    // Convert ImageData to Tensor
    let tensor = tf.browser.fromPixels(imageData, 1); // 1 channel (grayscale)
    tensor = tf.image.resizeBilinear(tensor, [28, 28]);
    tensor = tensor.toFloat().div(255.0);
    const input = tensor.expandDims(0).reshape([1, 28, 28]);
    
    // 1. Get Final Prediction
    const prediction = model.predict(input) as tf.Tensor;
    const data = prediction.dataSync(); 
    
    // 2. Get Intermediate RNN Activations
    // We construct a temporary model or apply the layer directly
    // Accessing the RNN layer (index 0)
    const rnnLayer = model.layers[0];
    const rnnOutput = rnnLayer.apply(input) as tf.Tensor;
    const activationData = rnnOutput.dataSync();

    const maxScore = Math.max(...data);
    const digit = data.indexOf(maxScore);
    
    return {
      digit,
      confidence: maxScore,
      distribution: Array.from(data),
      activations: Array.from(activationData)
    };
  });
};
