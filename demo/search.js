// Search with a sentence: the query is turned into a vector and compared with the photos of the listings.
// The model is the multilingual text encoder of CLIP, the same as in listing_search.ipynb, in a lighter 8 bit version.

const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1";
let encoder;

async function readLastLayer() {
  // the last layer of the model is not in the ONNX file
  const bytes = await (await fetch(`https://huggingface.co/${MODEL}/resolve/main/2_Dense/model.safetensors`)).arrayBuffer();
  const size = Number(new DataView(bytes).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 8, size)));
  const [start, end] = header["linear.weight"].data_offsets;
  return { weight: new Float32Array(bytes.slice(8 + size + start, 8 + size + end)), shape: header["linear.weight"].shape };
}

export function loadEncoder(onProgress) {
  encoder ??= (async () => {
    const { AutoModel, AutoTokenizer } = await import(LIBRARY);
    const progress_callback = (p) => {
      if (p.status === "progress" && p.file.endsWith(".onnx") && p.total) onProgress(p.loaded, p.total);
    };
    const [tokenizer, model, last] = await Promise.all([
      AutoTokenizer.from_pretrained(MODEL),
      AutoModel.from_pretrained(MODEL, { model_file_name: "model_quint8_avx2", dtype: "fp32", device: "wasm", progress_callback }),
      readLastLayer(),
    ]);
    return async (sentence) => {
      const out = await model(await tokenizer(sentence, { truncation: true, max_length: 128 }));
      const tokens = out.last_hidden_state ?? out.token_embeddings;
      const [, count, width] = tokens.dims;
      const mean = new Float64Array(width);
      for (let t = 0; t < count; t++) for (let i = 0; i < width; i++) mean[i] += tokens.data[t * width + i] / count;
      const [rows, columns] = last.shape;
      const v = Float64Array.from({ length: rows }, (_, r) => {
        let sum = 0;
        for (let c = 0; c < columns; c++) sum += last.weight[r * columns + c] * mean[c];
        return sum;
      });
      const norm = Math.hypot(...v);
      return v.map((x) => x / norm);
    };
  })().catch((error) => {
    encoder = undefined;
    throw error;
  });
  return encoder;
}

export function comparePhotos(query, photos, scale) {
  const size = scale.length;
  const weights = scale.map((s, i) => s * query[i]);
  return Float64Array.from({ length: photos.length / size }, (_, row) => {
    let sum = 0;
    for (let i = 0, at = row * size; i < size; i++) sum += photos[at + i] * weights[i];
    return sum;
  });
}
