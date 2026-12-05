import type { WordLatticeNode } from '../types/conformer';

type WhisperPipeline = (
  audio: Float32Array,
  options?: { return_timestamps?: 'word' | boolean; chunk_length_s?: number },
) => Promise<{
  text?: string;
  chunks?: Array<{ text: string; timestamp: [number | null, number | null] }>;
}>;

let cachedPipelinePromise: Promise<WhisperPipeline> | null = null;

/**
 * Lazy-load real Whisper Tiny English ONNX via @huggingface/transformers CDN
 * so WAVs & presets get genuine word-level timestamps with zero bundle bloat.
 */
async function getWhisperPipeline(onProgress?: (msg: string) => void): Promise<WhisperPipeline> {
  if (!cachedPipelinePromise) {
    cachedPipelinePromise = (async () => {
      onProgress?.('Loading Whisper Tiny ONNX (~40MB first run)...');
      const cdnUrl = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.0';
      const mod = (await import(/* @vite-ignore */ cdnUrl)) as {
        pipeline: (
          task: string,
          model: string,
          opts?: {
            progress_callback?: (ev: { status?: string; progress?: number }) => void;
          },
        ) => Promise<WhisperPipeline>;
      };
      return mod.pipeline('automatic-speech-recognition', 'Xenova/whisper-tiny.en', {
        progress_callback: (ev) => {
          if (typeof ev.progress === 'number') {
            onProgress?.(`Downloading Whisper ONNX: ${Math.round(ev.progress)}%`);
          }
        },
      });
    })();
  }
  return cachedPipelinePromise;
}

/** Run real in-browser Whisper ASR on 16kHz mono PCM and return timestamped WordLatticeNodes */
export async function transcribePcmWithWhisper(
  pcm16k: Float32Array,
  durationSec: number,
  onProgress?: (msg: string) => void,
): Promise<WordLatticeNode[]> {
  if (pcm16k.length === 0) return [];
  const asr = await getWhisperPipeline(onProgress);
  onProgress?.('Transcribing audio with Whisper ONNX...');
  const result = await asr(pcm16k, { return_timestamps: 'word' });

  const chunks = result.chunks ?? [];
  if (chunks.length > 0) {
    return chunks
      .map((ch, idx) => {
        const word = ch.text.trim();
        const startSec = typeof ch.timestamp?.[0] === 'number' ? ch.timestamp[0] : (idx / chunks.length) * durationSec;
        const endSec =
          typeof ch.timestamp?.[1] === 'number'
            ? ch.timestamp[1]
            : Math.min(durationSec, startSec + 0.35);
        return {
          id: `wh-${idx}`,
          word,
          startSec,
          endSec: Math.max(startSec + 0.05, endSec),
          confidence: 0.95,
          alternatives: [],
          source: 'whisper-onnx' as const,
        };
      })
      .filter((n) => n.word.length > 0);
  }

  const words = (result.text ?? '').trim().split(/\s+/).filter(Boolean);
  const step = durationSec / Math.max(1, words.length);
  return words.map((word, idx) => ({
    id: `wh-${idx}`,
    word,
    startSec: idx * step,
    endSec: (idx + 1) * step,
    confidence: 0.92,
    alternatives: [],
    source: 'whisper-onnx' as const,
  }));
}
