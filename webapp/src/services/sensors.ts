//
// sensors.ts — FINAL WORKING VERSION
//

// --- Helper: Convert WebM Blob → WAV Blob ---
async function convertWebmToWav(webmBlob: Blob): Promise<Blob> {
  const arrayBuffer = await webmBlob.arrayBuffer();

  const audioCtx = new AudioContext();
  const decoded = await audioCtx.decodeAudioData(arrayBuffer);

  const numChannels = decoded.numberOfChannels;
  const sampleRate = decoded.sampleRate;
  const format = 1; // PCM
  const bitDepth = 16;

  // PCM buffer
  const numSamples = decoded.length;
  const wavBuffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(wavBuffer);

  // WAV Header
  function writeString(view: DataView, offset: number, str: string) {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  }

  writeString(view, 0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeString(view, 8, "WAVE");
  writeString(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, format, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * 2, true);
  view.setUint16(32, numChannels * 2, true);
  view.setUint16(34, bitDepth, true);
  writeString(view, 36, "data");
  view.setUint32(40, numSamples * 2, true);

  // PCM samples
  const channelData = decoded.getChannelData(0); // mono
  let offset = 44;
  for (let i = 0; i < channelData.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, channelData[i]));
    view.setInt16(offset, s * 0x7fff, true);
  }

  return new Blob([view], { type: "audio/wav" });
}

// ------------------------------------------------------------------------------

export class MicrophoneService {
  private mediaRecorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private isRecording = false;
  private onChunkCallback: ((blob: Blob) => void) | null = null;

  async startRecording(onChunk: (blob: Blob) => void, chunkDurationMs: number = 1000) {
    if (this.isRecording) {
      console.warn("Already recording");
      return;
    }

    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      this.onChunkCallback = onChunk;

      this.mediaRecorder = new MediaRecorder(this.stream, {
        mimeType: "audio/webm;codecs=opus",
      });

      this.mediaRecorder.ondataavailable = async (event) => {
        if (event.data.size > 0 && this.onChunkCallback) {
          const wavBlob = await convertWebmToWav(event.data); // 🔥 convert to WAV
          this.onChunkCallback(wavBlob);
        }
      };

      this.mediaRecorder.start(chunkDurationMs);
      this.isRecording = true;

      console.log("Microphone recording started");
    } catch (error) {
      console.error("Error starting microphone:", error);
      throw new Error("Failed to access microphone. Please grant permission.");
    }
  }

  stopRecording() {
    if (!this.isRecording) return;

    if (this.mediaRecorder) {
      this.mediaRecorder.stop();
      this.mediaRecorder = null;
    }

    if (this.stream) {
      this.stream.getTracks().forEach((track) => track.stop());
      this.stream = null;
    }

    this.isRecording = false;
    this.onChunkCallback = null;

    console.log("Microphone recording stopped");
  }

  isActive(): boolean {
    return this.isRecording;
  }
}

// ------------------------------------------------------------------------------
// FORM DATA BUILDER
// ------------------------------------------------------------------------------

export const convertBlobToFormData = (
  blob: Blob,
  location: { lat: number; lon: number }
): FormData => {
  const formData = new FormData();

  // WAV file now
  formData.append("audio", blob, "mic-audio.wav");

  formData.append("location", `${location.lat},${location.lon}`);
  formData.append("source", "microphone");

  return formData;
};
