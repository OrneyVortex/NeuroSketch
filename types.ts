
export enum TrainingStatus {
  IDLE = 'IDLE',
  LOADING_DATA = 'LOADING_DATA',
  INITIALIZING = 'INITIALIZING',
  TRAINING = 'TRAINING',
  PAUSED = 'PAUSED',
  COMPLETED = 'COMPLETED'
}

export enum ModelArchitecture {
  SimpleRNN = 'SimpleRNN',
  LSTM = 'LSTM',
  GRU = 'GRU'
}

export interface TrainingLog {
  batch: number;
  loss: number;
  accuracy: number;
}

export interface PredictionResult {
  digit: number;
  confidence: number;
  distribution: number[]; // Array of 10 probabilities
  activations: number[]; // Array of RNN unit activations
}

export interface MnistData {
  nextTrainBatch(batchSize: number): { xs: any; labels: any };
  nextTestBatch(batchSize: number): { xs: any; labels: any };
}

export interface CustomExample {
  id: string;
  imageData: ImageData;
  label: number;
  timestamp: number;
}
