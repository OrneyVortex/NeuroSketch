
import * as tf from '@tensorflow/tfjs';
import { MNIST_IMAGES_SPRITE_PATH, MNIST_LABELS_PATH, IMAGE_SIZE, NUM_CLASSES, TRAIN_DATA_SIZE, TEST_DATA_SIZE } from '../constants';

const CHUNK_SIZE = 5000;

/**
 * A class that fetches the sprited MNIST dataset and returns tf.Tensors.
 * Adapted from TensorFlow.js examples.
 */
export class MnistData {
  datasetImages: Float32Array | null = null;
  datasetLabels: Uint8Array | null = null;
  trainImages: Float32Array | null = null;
  testImages: Float32Array | null = null;
  trainLabels: Uint8Array | null = null;
  testLabels: Uint8Array | null = null;

  async load() {
    // Make a request for the MNIST sprited image.
    const img = new Image();
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    
    const imgRequest = new Promise<void>((resolve) => {
      img.crossOrigin = '';
      img.onload = () => {
        img.width = img.naturalWidth;
        img.height = img.naturalHeight;

        const totalDataSize = TRAIN_DATA_SIZE + TEST_DATA_SIZE;
        const datasetBytesBuffer = new ArrayBuffer(totalDataSize * IMAGE_SIZE * IMAGE_SIZE * 4);

        canvas.width = img.width;
        
        const totalChunks = Math.ceil(totalDataSize / CHUNK_SIZE);

        for (let i = 0; i < totalChunks; i++) {
          const start = i * CHUNK_SIZE;
          const end = Math.min(start + CHUNK_SIZE, totalDataSize);
          const currentChunkSize = end - start;
          
          if (currentChunkSize <= 0) break;

          canvas.height = currentChunkSize;
          
          const datasetBytesView = new Float32Array(
            datasetBytesBuffer, 
            start * IMAGE_SIZE * IMAGE_SIZE * 4,
            currentChunkSize * IMAGE_SIZE * IMAGE_SIZE
          );
          
          if (ctx) {
             ctx.drawImage(
                img, 0, start, img.width, currentChunkSize, 0, 0, img.width,
                currentChunkSize);
             const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    
             for (let j = 0; j < imageData.data.length / 4; j++) {
                // All channels hold an equal value since the image is grayscale, so
                // just read the red channel.
                datasetBytesView[j] = imageData.data[j * 4] / 255;
             }
          }
        }
        this.datasetImages = new Float32Array(datasetBytesBuffer);
        resolve();
      };
      img.src = MNIST_IMAGES_SPRITE_PATH;
    });

    const labelsRequest = fetch(MNIST_LABELS_PATH);
    const [_, labelsResponse] = await Promise.all([imgRequest, labelsRequest]);

    this.datasetLabels = new Uint8Array(await labelsResponse.arrayBuffer());

    // Slice the the images and labels into train and test sets.
    if (this.datasetImages && this.datasetLabels) {
         this.trainImages = this.datasetImages.slice(0, IMAGE_SIZE * IMAGE_SIZE * TRAIN_DATA_SIZE);
         this.testImages = this.datasetImages.slice(IMAGE_SIZE * IMAGE_SIZE * TRAIN_DATA_SIZE, IMAGE_SIZE * IMAGE_SIZE * (TRAIN_DATA_SIZE + TEST_DATA_SIZE));
         
         this.trainLabels = this.datasetLabels.slice(0, NUM_CLASSES * TRAIN_DATA_SIZE);
         this.testLabels = this.datasetLabels.slice(NUM_CLASSES * TRAIN_DATA_SIZE, NUM_CLASSES * (TRAIN_DATA_SIZE + TEST_DATA_SIZE));
    }
  }

  nextTrainBatch(batchSize: number) {
    return this.nextBatch(
        batchSize, [this.trainImages, this.trainLabels], () => {
          return Math.random() * (TRAIN_DATA_SIZE - batchSize) | 0;
        });
  }

  nextBatch(batchSize: number, data: [Float32Array | null, Uint8Array | null], index: () => number) {
    const batchImagesArray = new Float32Array(batchSize * IMAGE_SIZE * IMAGE_SIZE);
    const batchLabelsArray = new Uint8Array(batchSize * NUM_CLASSES);

    const start = index();

    if (data[0] && data[1]) {
        for (let i = 0; i < batchSize; i++) {
            const idx = start + i;
            batchImagesArray.set(
                data[0].slice(idx * IMAGE_SIZE * IMAGE_SIZE, (idx + 1) * IMAGE_SIZE * IMAGE_SIZE),
                i * IMAGE_SIZE * IMAGE_SIZE);
            batchLabelsArray.set(
                data[1].slice(idx * NUM_CLASSES, (idx + 1) * NUM_CLASSES),
                i * NUM_CLASSES);
        }
    }

    const xs = tf.tensor3d(batchImagesArray, [batchSize, IMAGE_SIZE, IMAGE_SIZE]);
    const labels = tf.tensor2d(batchLabelsArray, [batchSize, NUM_CLASSES]);

    return {xs, labels};
  }
}
